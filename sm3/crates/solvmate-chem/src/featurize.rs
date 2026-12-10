//! OOV-safe molecular graph featurizer shared identically by training and WASM inference.

use crate::element::Element;
use crate::mol::{BondOrder, BondStereo, Chirality, Hybridization, Molecule};
use crate::smiles::{IMPLICIT_H_SENTINEL, canonical_atom_ranks, flip_chirality, is_odd_permutation};

/// Element vocabulary for one-hot node encoding (last bucket is dedicated `Other`/OOV).
const ATOM_VOCAB: [Element; 20] = [
    Element::C,
    Element::N,
    Element::O,
    Element::F,
    Element::P,
    Element::S,
    Element::CL,
    Element::BR,
    Element::I,
    Element::B,
    Element::SI,
    Element::SE,
    Element::H,
    Element::LI,
    Element::NA,
    Element::K,
    Element::MG,
    Element::CA,
    Element::ZN,
    Element::FE,
];

/// Fixed node feature vector dimension.
///
/// Breakdown:
/// - Element one-hot + OOV: 21
/// - Formal charge `[-2, -1, 0, +1, +2, other]`: 6
/// - Degree `[0..=5, other]`: 7
/// - Total Hs `[0..=4, other]`: 6
/// - Total valence `[0..=6, other]`: 8
/// - Hybridization `[S, Sp, Sp2, Sp3, Sp3d, Sp3d2, Other]`: 7
/// - Aromatic, in-ring, H-bond donor, H-bond acceptor: 4
/// - Chirality `[Cw, Ccw]`: 2
/// - Ring size membership `3..=8`: 6
///
/// Total = 67 floats per node.
pub const NODE_FEAT_DIM: usize = 21 + 6 + 7 + 6 + 8 + 7 + 4 + 2 + 6;

/// Fixed directed edge feature vector dimension.
///
/// Breakdown:
/// - Bond order `[Single, Double, Triple, Aromatic, Other]`: 5
/// - Stereo `[Cis, Trans, Wedge, Hash]`: 4
/// - `is_in_ring`, `is_conjugated`: 2
///
/// Total = 11 floats per directed edge.
pub const EDGE_FEAT_DIM: usize = 5 + 4 + 2;

/// Dense featurized graph representation ready for `solvmate-nn` GNN layers.
#[derive(Debug, Clone, PartialEq)]
pub struct MolGraph {
    pub num_nodes: usize,
    pub node_dim: usize,
    pub edge_dim: usize,
    /// Flattened `[num_nodes, node_dim]` row-major feature matrix.
    pub node_features: Vec<f32>,
    /// Directed edge source atom indices (each undirected bond emits `u -> v` and `v -> u`).
    pub edge_src: Vec<usize>,
    /// Directed edge destination atom indices.
    pub edge_dst: Vec<usize>,
    /// Flattened `[num_directed_edges, edge_dim]` row-major feature matrix.
    pub edge_features: Vec<f32>,
}

impl MolGraph {
    /// Number of directed edges (`2 * num_bonds`).
    #[must_use]
    pub const fn num_edges(&self) -> usize {
        self.edge_src.len()
    }
}

/// Converts a perceived [`Molecule`] into an OOV-safe [`MolGraph`].
///
/// Never panics on rare elements, unusual charges/valences, or single-atom molecules
/// (such as water `O` or ions `[Na+]`, which simply have 0 edges).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn featurize_molecule(mol: &Molecule) -> MolGraph {
    let num_nodes = mol.num_atoms();
    let num_directed_edges = mol.num_bonds() * 2;
    let has_chiral = mol.atoms.iter().any(|a| a.chirality != Chirality::None);
    let ranks = if has_chiral {
        canonical_atom_ranks(mol)
    } else {
        Vec::new()
    };

    let mut node_features = vec![0.0_f32; num_nodes * NODE_FEAT_DIM];
    for (idx, atom) in mol.atoms.iter().enumerate() {
        let row = &mut node_features[idx * NODE_FEAT_DIM..(idx + 1) * NODE_FEAT_DIM];
        let mut off = 0_usize;

        // 1. Element (21)
        let elem_idx = ATOM_VOCAB
            .iter()
            .position(|&el| el == atom.element)
            .unwrap_or(ATOM_VOCAB.len());
        row[off + elem_idx] = 1.0;
        off += ATOM_VOCAB.len() + 1;

        // 2. Formal charge (6)
        let chg_idx = match atom.formal_charge {
            -2 => 0,
            -1 => 1,
            0 => 2,
            1 => 3,
            2 => 4,
            _ => 5,
        };
        row[off + chg_idx] = 1.0;
        off += 6;

        // 3. Degree (7)
        let deg_idx = mol.degree(idx).min(6);
        row[off + deg_idx] = 1.0;
        off += 7;

        // 4. Total Hs (6)
        let h_idx = usize::from(mol.total_hydrogens(idx)).min(5);
        row[off + h_idx] = 1.0;
        off += 6;

        // 5. Total valence (8)
        let val_idx = usize::from(mol.total_valence(idx)).min(7);
        row[off + val_idx] = 1.0;
        off += 8;

        // 6. Hybridization (7)
        let hyb_idx = match atom.hybridization {
            Hybridization::S => 0,
            Hybridization::Sp => 1,
            Hybridization::Sp2 => 2,
            Hybridization::Sp3 => 3,
            Hybridization::Sp3d => 4,
            Hybridization::Sp3d2 => 5,
            Hybridization::Other => 6,
        };
        row[off + hyb_idx] = 1.0;
        off += 7;

        // 7. Aromatic, in-ring, donor, acceptor (4)
        row[off] = f32::from(u8::from(atom.is_aromatic));
        row[off + 1] = f32::from(u8::from(atom.is_in_ring));
        row[off + 2] = f32::from(u8::from(atom.is_hbond_donor));
        row[off + 3] = f32::from(u8::from(atom.is_hbond_acceptor));
        off += 4;

        // 8. Chirality (2) — normalized into permutation-invariant canonical-rank order!
        let canon_chiral = if atom.chirality == Chirality::None {
            Chirality::None
        } else {
            canonical_chirality_for_node(mol, &ranks, idx)
        };
        row[off] = f32::from(u8::from(matches!(canon_chiral, Chirality::Cw)));
        row[off + 1] = f32::from(u8::from(matches!(canon_chiral, Chirality::Ccw)));
        off += 2;

        // 9. Ring sizes 3..=8 (6)
        for size in 3_u8..=8 {
            row[off + usize::from(size - 3)] = f32::from(u8::from(atom.is_in_ring_size(size)));
        }
    }

    let mut edge_src = Vec::with_capacity(num_directed_edges);
    let mut edge_dst = Vec::with_capacity(num_directed_edges);
    let mut edge_features = vec![0.0_f32; num_directed_edges * EDGE_FEAT_DIM];

    for (b_idx, bond) in mol.bonds.iter().enumerate() {
        let mut feat = [0.0_f32; EDGE_FEAT_DIM];
        let order_idx = match bond.order {
            BondOrder::Single => 0,
            BondOrder::Double => 1,
            BondOrder::Triple => 2,
            BondOrder::Aromatic => 3,
            BondOrder::Quadruple => 4,
        };
        feat[order_idx] = 1.0;

        match bond.stereo {
            BondStereo::Cis => feat[5] = 1.0,
            BondStereo::Trans => feat[6] = 1.0,
            BondStereo::Wedge => feat[7] = 1.0,
            BondStereo::Hash => feat[8] = 1.0,
            _ => {}
        }
        feat[9] = f32::from(u8::from(bond.is_in_ring));
        feat[10] = f32::from(u8::from(bond.is_conjugated));

        let e_fwd = b_idx * 2;
        let e_rev = e_fwd + 1;
        edge_src.push(bond.u);
        edge_dst.push(bond.v);
        edge_features[e_fwd * EDGE_FEAT_DIM..(e_fwd + 1) * EDGE_FEAT_DIM].copy_from_slice(&feat);

        edge_src.push(bond.v);
        edge_dst.push(bond.u);
        edge_features[e_rev * EDGE_FEAT_DIM..(e_rev + 1) * EDGE_FEAT_DIM].copy_from_slice(&feat);
    }

    MolGraph {
        num_nodes,
        node_dim: NODE_FEAT_DIM,
        edge_dim: EDGE_FEAT_DIM,
        node_features,
        edge_src,
        edge_dst,
        edge_features,
    }
}

/// Converts atom `idx`'s sorted-ID chirality into a permutation-invariant canonical-rank frame.
/// Returns `Chirality::None` if two neighbors share identical canonical rank (achiral).
fn canonical_chirality_for_node(mol: &Molecule, ranks: &[usize], idx: usize) -> Chirality {
    let raw = mol.atoms[idx].chirality;
    if raw == Chirality::None {
        return Chirality::None;
    }
    let mut nbr_ids: Vec<usize> = mol.adj[idx].iter().map(|&(nbr, _)| nbr).collect();
    if mol.atoms[idx].implicit_hs == 1 {
        nbr_ids.push(IMPLICIT_H_SENTINEL);
    }
    if nbr_ids.len() != 4 {
        return raw;
    }
    nbr_ids.sort_unstable();
    let nbr_ranks: Vec<usize> = nbr_ids
        .iter()
        .map(|&id| {
            if id == IMPLICIT_H_SENTINEL {
                usize::MAX
            } else {
                ranks[id]
            }
        })
        .collect();
    for i in 0..4 {
        for j in (i + 1)..4 {
            if nbr_ranks[i] == nbr_ranks[j] {
                return Chirality::None;
            }
        }
    }
    if is_odd_permutation(&nbr_ranks) {
        flip_chirality(raw)
    } else {
        raw
    }
}
