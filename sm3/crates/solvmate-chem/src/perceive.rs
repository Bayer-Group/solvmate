//! Chemical perception: rings, Hückel aromaticity, implicit hydrogens, conjugation,
//! hybridization, E/Z stereochemistry, and H-bond donors/acceptors.

use crate::element::Element;
use crate::mol::{BondOrder, BondStereo, Hybridization, Molecule};
use crate::smiles::canonical_atom_ranks;

/// Runs full chemical perception on a [`Molecule`] in-place.
pub fn perceive(mol: &mut Molecule) {
    perceive_rings(mol);
    sanitize_non_ring_aromatic_bonds(mol);
    perceive_implicit_hydrogens(mol);
    perceive_aromaticity(mol);
    perceive_conjugation(mol);
    perceive_hybridization(mol);
    perceive_double_bond_stereo(mol);
    perceive_hbond_features(mol);
}

/// Downgrades aromatic flags on non-ring atoms and non-ring bridge bonds (e.g. unhyphenated
/// biaryls like `c1ccccc1c2ccccc2` or acyclic lowercase strings like `cccc`).
fn sanitize_non_ring_aromatic_bonds(mol: &mut Molecule) {
    for bond in &mut mol.bonds {
        if !bond.is_in_ring && (bond.is_aromatic || bond.order == BondOrder::Aromatic) {
            bond.is_aromatic = false;
            if bond.order == BondOrder::Aromatic {
                bond.order = BondOrder::Single;
            }
        }
    }
    for atom in &mut mol.atoms {
        if !atom.is_in_ring && atom.is_aromatic {
            atom.is_aromatic = false;
        }
    }
}

fn dfs_bridges(
    mol: &Molecule,
    u: usize,
    parent_bond: Option<usize>,
    timer: &mut usize,
    disc: &mut [usize],
    low: &mut [usize],
    is_bridge: &mut [bool],
) {
    *timer += 1;
    disc[u] = *timer;
    low[u] = *timer;
    for &(v, b_idx) in &mol.adj[u] {
        if Some(b_idx) == parent_bond {
            continue;
        }
        if disc[v] == 0 {
            dfs_bridges(mol, v, Some(b_idx), timer, disc, low, is_bridge);
            low[u] = low[u].min(low[v]);
            if low[v] > disc[u] {
                is_bridge[b_idx] = true;
            }
        } else {
            low[u] = low[u].min(disc[v]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn find_ring_cycles(
    mol: &Molecule,
    curr: usize,
    target: usize,
    skip_bond: usize,
    visited: &mut [bool],
    path: &mut Vec<usize>,
    masks: &mut [u8],
) {
    let depth = path.len();
    if depth >= 8 {
        return;
    }
    for &(next, nb_idx) in &mol.adj[curr] {
        if nb_idx == skip_bond || !mol.bonds[nb_idx].is_in_ring {
            continue;
        }
        if next == target && depth >= 2 {
            let ring_size = u8::try_from(depth + 1).unwrap_or(0);
            if (3..=8).contains(&ring_size) {
                let bit = 1_u8 << (ring_size - 3);
                for &node in path.iter() {
                    masks[node] |= bit;
                }
                masks[target] |= bit;
            }
        } else if !visited[next] && depth + 1 < 8 {
            visited[next] = true;
            path.push(next);
            find_ring_cycles(mol, next, target, skip_bond, visited, path, masks);
            path.pop();
            visited[next] = false;
        }
    }
}

/// Marks ring atoms/bonds using Tarjan's bridge algorithm (`O(V + E)`), then computes
/// exact simple-ring size membership for sizes `3..=8`.
fn perceive_rings(mol: &mut Molecule) {
    let n = mol.num_atoms();
    let m = mol.num_bonds();
    for atom in &mut mol.atoms {
        atom.is_in_ring = false;
        atom.ring_sizes_mask = 0;
    }
    for bond in &mut mol.bonds {
        bond.is_in_ring = false;
    }
    if n < 3 || m < 3 {
        return;
    }

    let mut disc = vec![0_usize; n];
    let mut low = vec![0_usize; n];
    let mut is_bridge = vec![false; m];
    let mut timer = 0_usize;

    for start in 0..n {
        if disc[start] == 0 {
            dfs_bridges(mol, start, None, &mut timer, &mut disc, &mut low, &mut is_bridge);
        }
    }

    for (b_idx, &bridge) in is_bridge.iter().enumerate() {
        if !bridge {
            mol.bonds[b_idx].is_in_ring = true;
            let u = mol.bonds[b_idx].u;
            let v = mol.bonds[b_idx].v;
            mol.atoms[u].is_in_ring = true;
            mol.atoms[v].is_in_ring = true;
        }
    }

    let mut visited = vec![false; n];
    let mut path = Vec::with_capacity(8);

    for b_idx in 0..m {
        if !mol.bonds[b_idx].is_in_ring {
            continue;
        }
        let start = mol.bonds[b_idx].u;
        let target = mol.bonds[b_idx].v;
        visited[start] = true;
        path.clear();
        path.push(start);

        let mut masks = vec![0_u8; n];
        find_ring_cycles(mol, start, target, b_idx, &mut visited, &mut path, &mut masks);
        visited[start] = false;

        for (i, mask) in masks.into_iter().enumerate() {
            if mask != 0 {
                mol.atoms[i].ring_sizes_mask |= mask;
            }
        }
    }
}

/// Perceives Hückel aromaticity on 5- and 6-membered Kekulé rings (handling fused rings cleanly).
fn perceive_aromaticity(mol: &mut Molecule) {
    // Preserve any existing aromatic flags from lowercase SMILES, ensuring aromatic bonds between
    // aromatic ring atoms are consistent.
    let n = mol.num_atoms();
    let m = mol.num_bonds();
    if n < 5 || m < 5 {
        return;
    }

    // Collect all unique 5- and 6-membered simple rings (stored as atom index sequences).
    let rings = find_small_rings(mol, 5, 6);
    if rings.is_empty() {
        return;
    }

    // Iterate until fixed point so fused Kekulé rings (e.g., naphthalene, anthracene, indole)
    // propagate shared aromatic bonds cleanly into adjacent 5/6-membered rings.
    loop {
        let mut aromatic_atoms = vec![false; n];
        let mut aromatic_bonds = vec![false; m];
        let mut changed = false;

        for ring in &rings {
            let already_all_aromatic = ring.iter().all(|&a| mol.atoms[a].is_aromatic)
                && (0..ring.len()).all(|w| {
                    mol.find_bond(ring[w], ring[(w + 1) % ring.len()])
                        .is_some_and(|b| mol.bonds[b].is_aromatic)
                });
            if already_all_aromatic {
                continue;
            }
            if is_huckel_aromatic_ring(mol, ring) {
                for &atom_idx in ring {
                    aromatic_atoms[atom_idx] = true;
                }
                for w in 0..ring.len() {
                    let u = ring[w];
                    let v = ring[(w + 1) % ring.len()];
                    if let Some(b_idx) = mol.find_bond(u, v) {
                        aromatic_bonds[b_idx] = true;
                    }
                }
            }
        }

        for (i, &aro) in aromatic_atoms.iter().enumerate() {
            if aro && !mol.atoms[i].is_aromatic {
                mol.atoms[i].is_aromatic = true;
                changed = true;
            }
        }
        for (b_idx, &aro) in aromatic_bonds.iter().enumerate() {
            if aro && !mol.bonds[b_idx].is_aromatic {
                mol.bonds[b_idx].is_aromatic = true;
                mol.bonds[b_idx].order = BondOrder::Aromatic;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dfs_small_rings(
    mol: &Molecule,
    start: usize,
    curr: usize,
    min_size: usize,
    max_size: usize,
    visited: &mut [bool],
    path: &mut Vec<usize>,
    rings: &mut Vec<Vec<usize>>,
) {
    let depth = path.len();
    for &(next, b_idx) in &mol.adj[curr] {
        if !mol.bonds[b_idx].is_in_ring {
            continue;
        }
        if next == start && depth >= min_size && depth <= max_size {
            if path.len() >= 2 && path[1] < *path.last().unwrap_or(&0) {
                rings.push(path.clone());
            }
        } else if next > start && !visited[next] && depth < max_size {
            visited[next] = true;
            path.push(next);
            dfs_small_rings(mol, start, next, min_size, max_size, visited, path, rings);
            path.pop();
            visited[next] = false;
        }
    }
}

/// Enumerates unique simple rings with sizes in `min_size..=max_size`.
fn find_small_rings(mol: &Molecule, min_size: usize, max_size: usize) -> Vec<Vec<usize>> {
    let n = mol.num_atoms();
    let mut rings = Vec::new();
    let mut visited = vec![false; n];
    let mut path = Vec::with_capacity(max_size);

    for start in 0..n {
        if !mol.atoms[start].is_in_ring {
            continue;
        }
        visited[start] = true;
        path.clear();
        path.push(start);

        dfs_small_rings(
            mol,
            start,
            start,
            min_size,
            max_size,
            &mut visited,
            &mut path,
            &mut rings,
        );
        visited[start] = false;
    }

    rings
}

/// Evaluates whether a 5- or 6-membered ring satisfies Hückel's `4n + 2` (6 π-electron) rule.
fn is_huckel_aromatic_ring(mol: &Molecule, ring: &[usize]) -> bool {
    let mut pi_electrons = 0_u8;

    for (pos, &u) in ring.iter().enumerate() {
        let atom = &mol.atoms[u];
        let prev = ring[(pos + ring.len() - 1) % ring.len()];
        let next = ring[(pos + 1) % ring.len()];

        // Reject atoms with triple bonds or unsupported elements.
        let mut has_endo_double_or_aro = false;
        let mut has_exo_electroneg_double = false;
        let mut has_exo_double = false;

        for &(nbr, b_idx) in &mol.adj[u] {
            let order = mol.bonds[b_idx].order;
            if matches!(order, BondOrder::Triple | BondOrder::Quadruple) {
                return false;
            }
            let is_endo = nbr == prev || nbr == next;
            if is_endo {
                if matches!(order, BondOrder::Double | BondOrder::Aromatic) {
                    has_endo_double_or_aro = true;
                }
            } else if matches!(order, BondOrder::Double) {
                has_exo_double = true;
                if matches!(
                    mol.atoms[nbr].element,
                    Element::O | Element::N | Element::S
                ) {
                    has_exo_electroneg_double = true;
                }
            }
        }

        let contrib = match atom.element {
            Element::C => {
                if has_endo_double_or_aro {
                    1
                } else if has_exo_electroneg_double {
                    0
                } else if atom.formal_charge == -1 && !has_exo_double {
                    2
                } else if atom.formal_charge == 1 && !has_exo_double {
                    0
                } else {
                    return false;
                }
            }
            Element::N => {
                if atom.formal_charge == 0
                    && !has_exo_double
                    && (atom.implicit_hs > 0 || mol.degree(u) == 3)
                {
                    // Pyrrole-like `[nH]` or N-substituted `n(R)` contributes a lone pair (2 pi e-).
                    2
                } else if has_endo_double_or_aro {
                    1
                } else if atom.formal_charge == 0 && !has_exo_double && mol.degree(u) <= 3 {
                    2
                } else if atom.formal_charge == 1 && has_exo_electroneg_double {
                    0
                } else {
                    return false;
                }
            }
            Element::O | Element::S | Element::SE => {
                let has_endo_double = mol.adj[u].iter().any(|&(nbr, b_idx)| {
                    (nbr == prev || nbr == next) && mol.bonds[b_idx].order == BondOrder::Double
                });
                if atom.formal_charge == 0 && !has_endo_double && !has_exo_double && mol.degree(u) == 2 {
                    2
                } else if atom.formal_charge == 1 && has_endo_double_or_aro {
                    1
                } else {
                    return false;
                }
            }
            Element::P => {
                if has_endo_double_or_aro {
                    1
                } else if atom.formal_charge == 0 && !has_exo_double && mol.degree(u) <= 3 {
                    2
                } else {
                    return false;
                }
            }
            Element::B if atom.formal_charge == 0 && !has_exo_double && mol.degree(u) <= 3 => 0,
            _ => return false,
        };

        pi_electrons = pi_electrons.saturating_add(contrib);
    }

    pi_electrons == 6
}

/// Computes `implicit_hs` for unbracketed organic atoms using `OpenSMILES` valence rules.
fn perceive_implicit_hydrogens(mol: &mut Molecule) {
    let n = mol.num_atoms();
    for i in 0..n {
        if let Some(exp) = mol.atoms[i].explicit_hs {
            mol.atoms[i].implicit_hs = exp;
            continue;
        }
        let atom = &mol.atoms[i];
        let valences = atom.element.organic_valences();
        if valences.is_empty() {
            mol.atoms[i].implicit_hs = 0;
            continue;
        }

        // Aromatic chalcogens (furan `o`, thiophene `s`) contribute a lone pair and carry 0 implicit Hs.
        if atom.is_aromatic
            && matches!(atom.element, Element::O | Element::S | Element::SE)
            && mol.adj[i].len() == 2
        {
            mol.atoms[i].implicit_hs = 0;
            continue;
        }

        // Aromatic pyridine-like unbracketed `n` with 2 aromatic bonds carries 0 implicit Hs
        // (pyrrole-like aromatic NH is always written `[nH]` in OpenSMILES).
        if atom.is_aromatic && atom.element == Element::N {
            let aro_bonds = mol.adj[i]
                .iter()
                .filter(|&&(_, b)| matches!(mol.bonds[b].order, BondOrder::Aromatic))
                .count();
            if aro_bonds >= 2 {
                mol.atoms[i].implicit_hs = 0;
                continue;
            }
        }

        let bond_sum_x2: u16 = mol.adj[i]
            .iter()
            .map(|&(_, b)| u16::from(mol.bonds[b].order.order_times_two()))
            .sum();

        // Standard OpenSMILES valence rounding: aromatic sum of 3.0 -> 3; 4.5 -> 5 (ceil).
        let explicit_valence = u8::try_from(bond_sum_x2.div_ceil(2)).unwrap_or(u8::MAX);
        let charge = atom.formal_charge;

        let implicit = if charge == 0 {
            valences
                .iter()
                .copied()
                .find(|&v| v >= explicit_valence)
                .map_or(0, |target| target - explicit_valence)
        } else {
            let target = charged_target_valence(atom.element, charge);
            target.saturating_sub(explicit_valence)
        };
        mol.atoms[i].implicit_hs = implicit;
    }
}

/// Returns the standard valence for common charged main-group atoms (used when explicit H count
/// is absent, e.g., when parsing Molfile V2000 or 2D sketcher graphs).
const fn charged_target_valence(element: Element, charge: i8) -> u8 {
    match (element, charge) {
        (Element::C, -1 | 1) | (Element::O | Element::S, 1) => 3,
        (Element::N | Element::P, 1) | (Element::B, -1) => 4,
        (Element::N | Element::P, -1) | (Element::F | Element::CL | Element::BR | Element::I, 1) => 2,
        (Element::O | Element::S, -1) => 1,
        _ => 0,
    }
}

/// Marks conjugated bonds (aromatic, multiple bonds, and single bonds bridging π-systems/lone pairs).
fn perceive_conjugation(mol: &mut Molecule) {
    let n = mol.num_atoms();
    let mut has_pi = vec![false; n];
    let mut has_delocalizable_lp = vec![false; n];

    for bond in &mol.bonds {
        if matches!(
            bond.order,
            BondOrder::Double | BondOrder::Triple | BondOrder::Aromatic
        ) {
            has_pi[bond.u] = true;
            has_pi[bond.v] = true;
        }
    }

    for i in 0..n {
        let a = &mol.atoms[i];
        if a.is_aromatic {
            has_pi[i] = true;
        }
        if matches!(a.element, Element::N | Element::O | Element::S)
            && a.formal_charge <= 0
            && mol.degree(i) <= 3
        {
            has_delocalizable_lp[i] = true;
        }
    }

    for bond in &mut mol.bonds {
        bond.is_conjugated = matches!(
            bond.order,
            BondOrder::Double | BondOrder::Triple | BondOrder::Aromatic
        ) || (has_pi[bond.u] && has_pi[bond.v])
            || (has_pi[bond.u] && has_delocalizable_lp[bond.v])
            || (has_pi[bond.v] && has_delocalizable_lp[bond.u]);
    }
}

/// Perceives atomic hybridization (`SP`, `SP2`, `SP3`, `SP3D`, `SP3D2`, `S`, `Other`).
fn perceive_hybridization(mol: &mut Molecule) {
    let n = mol.num_atoms();
    for i in 0..n {
        let atom = &mol.atoms[i];
        if atom.element == Element::H {
            mol.atoms[i].hybridization = Hybridization::S;
            continue;
        }
        if atom.is_aromatic {
            mol.atoms[i].hybridization = Hybridization::Sp2;
            continue;
        }

        let mut n_double = 0_u8;
        let mut n_triple = 0_u8;
        let mut has_conjugated_single = false;
        for &(_, b_idx) in &mol.adj[i] {
            let b = &mol.bonds[b_idx];
            match b.order {
                BondOrder::Double => n_double = n_double.saturating_add(1),
                BondOrder::Triple => n_triple = n_triple.saturating_add(1),
                BondOrder::Single if b.is_conjugated => has_conjugated_single = true,
                _ => {}
            }
        }

        let sigma = mol.degree(i) + usize::from(atom.implicit_hs);

        // Hypervalent main-group centers (e.g., sulfone `S(=O)(=O)`, phosphate `P(=O)(O)3`,
        // perchlorate `Cl(=O)3O-`) have steric number >= 4 -> Sp3/Sp3d/Sp3d2, NOT Sp!
        if matches!(
            atom.element,
            Element::S | Element::P | Element::SE | Element::AS | Element::CL | Element::BR | Element::I
        ) && (sigma >= 4
            || (atom.element == Element::S
                && atom.formal_charge == 0
                && n_double == 1
                && sigma == 3))
        {
            let steric = if atom.element == Element::S
                && atom.formal_charge == 0
                && n_double == 1
                && sigma == 3
            {
                4 // Sulfoxide (e.g., DMSO) has 3 sigma bonds + 1 lone pair -> Sp3
            } else {
                sigma
            };
            mol.atoms[i].hybridization = match steric {
                4 => Hybridization::Sp3,
                5 => Hybridization::Sp3d,
                6 => Hybridization::Sp3d2,
                _ => Hybridization::Other,
            };
            continue;
        }

        if n_triple > 0 || n_double >= 2 {
            mol.atoms[i].hybridization = Hybridization::Sp;
            continue;
        }
        if n_double == 1 {
            mol.atoms[i].hybridization = match sigma {
                0..=3 => Hybridization::Sp2,
                4 => Hybridization::Sp3,
                5 => Hybridization::Sp3d,
                6 => Hybridization::Sp3d2,
                _ => Hybridization::Other,
            };
            continue;
        }

        // Delocalized amide/ester/aniline N/O/S adjacent to a π-system is effectively Sp2.
        if has_conjugated_single
            && matches!(atom.element, Element::N | Element::O | Element::S)
            && atom.formal_charge <= 0
            && mol.degree(i) + usize::from(atom.implicit_hs) <= 3
        {
            mol.atoms[i].hybridization = Hybridization::Sp2;
            continue;
        }

        let sigma = u8::try_from(mol.degree(i)).unwrap_or(0).saturating_add(atom.implicit_hs);
        let valence_e = atom.element.valence_electrons().map(|ve| {
            let adjusted = i16::from(ve) - i16::from(atom.formal_charge);
            u8::try_from(adjusted.max(0)).unwrap_or(0)
        });
        let lone_pairs = valence_e.map_or(0, |ve| ve.saturating_sub(sigma) / 2);
        let steric = sigma.saturating_add(lone_pairs);

        mol.atoms[i].hybridization = match steric {
            1 => Hybridization::S,
            2 => Hybridization::Sp,
            3 => Hybridization::Sp2,
            4 => Hybridization::Sp3,
            5 => Hybridization::Sp3d,
            6 => Hybridization::Sp3d2,
            _ => Hybridization::Other,
        };
    }
}

/// Resolves SMILES `/` and `\` directional bonds adjacent to double bonds into
/// permutation-invariant `Cis` / `Trans` using canonical Morgan ranks.
fn perceive_double_bond_stereo(mol: &mut Molecule) {
    let has_any_dir = mol
        .bonds
        .iter()
        .any(|b| matches!(b.stereo, BondStereo::Up | BondStereo::Down));
    if !has_any_dir {
        return;
    }
    let ranks = canonical_atom_ranks(mol);

    for b_idx in 0..mol.bonds.len() {
        if mol.bonds[b_idx].order != BondOrder::Double || mol.bonds[b_idx].is_in_ring {
            continue;
        }
        let u = mol.bonds[b_idx].u;
        let v = mol.bonds[b_idx].v;

        let dir_u = canonical_directional_out(mol, &ranks, u, v);
        let dir_v = canonical_directional_out(mol, &ranks, v, u);
        if let (Some(du), Some(dv)) = (dir_u, dir_v) {
            mol.bonds[b_idx].stereo = if du == dv {
                BondStereo::Cis
            } else {
                BondStereo::Trans
            };
        }
    }
}

/// Returns the outgoing directional sign (`true` = Up `/`, `false` = Down `\`) of the
/// highest canonical-rank substituent attached to `center` (excluding `other`).
/// Returns `None` if `center` has no directional bonds or has two symmetry-equivalent substituents.
fn canonical_directional_out(
    mol: &Molecule,
    ranks: &[usize],
    center: usize,
    other: usize,
) -> Option<bool> {
    let mut subs: Vec<(usize, Option<bool>)> = Vec::new();
    for &(nbr, b_idx) in &mol.adj[center] {
        if nbr == other {
            continue;
        }
        let bond = &mol.bonds[b_idx];
        let out_up = match bond.stereo {
            BondStereo::Up => Some(bond.u == center),
            BondStereo::Down => Some(bond.u != center),
            _ => None,
        };
        subs.push((nbr, out_up));
    }
    if subs.is_empty() || subs.len() > 2 {
        return None;
    }
    if subs.len() == 1 {
        return subs[0].1;
    }
    // Two explicit substituents: non-stereogenic if symmetry-equivalent.
    let r0 = ranks[subs[0].0];
    let r1 = ranks[subs[1].0];
    if r0 == r1 {
        return None;
    }
    // Pick highest canonical-rank substituent as reference; infer its direction from the
    // sibling substituent (inverted) if only the sibling carries `/` or `\`.
    let (ref_dir, sib_dir) = if r0 > r1 {
        (subs[0].1, subs[1].1)
    } else {
        (subs[1].1, subs[0].1)
    };
    ref_dir.or_else(|| sib_dir.map(|d| !d))
}

/// Perceives medicinal-chemistry H-bond donors and acceptors.
fn perceive_hbond_features(mol: &mut Molecule) {
    let n = mol.num_atoms();
    for i in 0..n {
        let atom = &mol.atoms[i];
        let total_h = mol.total_hydrogens(i);

        // H-Bond Donor: N, O, or S bearing at least one hydrogen (neutral or cationic).
        let is_donor = matches!(atom.element, Element::N | Element::O | Element::S)
            && total_h >= 1
            && atom.formal_charge >= 0;

        // H-Bond Acceptor: electronegative N, O, F, or S with an accessible lone pair.
        let is_acceptor = if atom.formal_charge > 0 {
            false
        } else {
            match atom.element {
                Element::O => {
                    // Exclude positively charged / aromatic furan O whose lone pair is in the sextet.
                    !(atom.is_aromatic && mol.degree(i) == 2)
                }
                Element::N => {
                    if atom.is_aromatic {
                        // Pyridine-like `n` (degree 2, 0 Hs) accepts; pyrrole `[nH]` / `n(R)` does not.
                        mol.degree(i) == 2 && total_h == 0
                    } else {
                        // Exclude pentavalent nitro N (0 lone pairs) and amide/sulfonamide delocalized N.
                        mol.total_valence(i) <= 3 && !is_amide_or_sulfonamide_n(mol, i)
                    }
                }
                Element::F => mol.degree(i) <= 1,
                Element::S => !atom.is_aromatic && mol.degree(i) <= 2,
                _ => false,
            }
        };

        mol.atoms[i].is_hbond_donor = is_donor;
        mol.atoms[i].is_hbond_acceptor = is_acceptor;
    }
}

fn is_amide_or_sulfonamide_n(mol: &Molecule, n_idx: usize) -> bool {
    for &(nbr, b_idx) in &mol.adj[n_idx] {
        if mol.bonds[b_idx].order != BondOrder::Single {
            continue;
        }
        if matches!(mol.atoms[nbr].element, Element::C | Element::S | Element::P) {
            let has_oxo = mol.adj[nbr].iter().any(|&(o_nbr, ob_idx)| {
                mol.bonds[ob_idx].order == BondOrder::Double
                    && matches!(mol.atoms[o_nbr].element, Element::O | Element::S)
            });
            if has_oxo {
                return true;
            }
        }
    }
    false
}

/// Computes a valid Kekulé assignment (`BondOrder::Single` / `BondOrder::Double`) for all
/// `BondOrder::Aromatic` bonds in `mol` via exact backtracking perfect matching.
///
/// Properly handles 5- and 6-membered heteroaromatics (pyrrole `[nH]`, indole, caffeine `n(R)`,
/// furan `o`, thiophene `s`, pyridine `n`, pyridinium `[nH+]`, 2-pyridone `c=O`, etc.) as well
/// as fused polycyclic aromatic systems. Returns `None` if an aromatic component has no valid
/// Kekulé matching.
#[must_use]
pub fn kekulize(mol: &Molecule) -> Option<Vec<BondOrder>> {
    let mut orders: Vec<BondOrder> = mol.bonds.iter().map(|b| b.order).collect();
    let n = mol.num_atoms();

    let mut aro_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut has_any_aro = false;
    for (b_idx, bond) in mol.bonds.iter().enumerate() {
        if bond.order == BondOrder::Aromatic {
            has_any_aro = true;
            orders[b_idx] = BondOrder::Single;
            aro_adj[bond.u].push((bond.v, b_idx));
            aro_adj[bond.v].push((bond.u, b_idx));
        }
    }
    if !has_any_aro {
        return Some(orders);
    }

    let needs_double: Vec<bool> = (0..n)
        .map(|u| !aro_adj[u].is_empty() && atom_needs_kekule_double(mol, u))
        .collect();

    // Filter adjacency strictly to aromatic edges between two `needs_double` atoms.
    let mut match_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for (b_idx, bond) in mol.bonds.iter().enumerate() {
        if bond.order == BondOrder::Aromatic && needs_double[bond.u] && needs_double[bond.v] {
            match_adj[bond.u].push((bond.v, b_idx));
            match_adj[bond.v].push((bond.u, b_idx));
        }
    }

    let mut visited = vec![false; n];
    let mut matched = vec![false; n];
    let mut chosen_bonds: Vec<usize> = Vec::new();

    for start in 0..n {
        if !needs_double[start] || visited[start] {
            continue;
        }
        // Collect connected component of `needs_double` atoms.
        let mut comp = Vec::new();
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(u) = stack.pop() {
            comp.push(u);
            for &(v, _) in &match_adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        if comp.len() % 2 != 0 {
            return None;
        }
        let mut budget = 10_000_usize;
        if !kekulize_component(&comp, &match_adj, &mut matched, &mut chosen_bonds, &mut budget) {
            return None;
        }
    }

    for b_idx in chosen_bonds {
        orders[b_idx] = BondOrder::Double;
    }
    Some(orders)
}

fn atom_needs_kekule_double(mol: &Molecule, u: usize) -> bool {
    let atom = &mol.atoms[u];
    // Any exocyclic double/triple bond already uses this atom's p-orbital (e.g. c=O in caffeine).
    let has_exo_multiple = mol.adj[u].iter().any(|&(_, b_idx)| {
        matches!(
            mol.bonds[b_idx].order,
            BondOrder::Double | BondOrder::Triple | BondOrder::Quadruple
        )
    });
    if has_exo_multiple {
        return false;
    }
    let total_sigma = mol.degree(u) + usize::from(atom.implicit_hs);
    match atom.element {
        Element::C => atom.formal_charge == 0 && total_sigma <= 3,
        Element::N | Element::P | Element::AS => match atom.formal_charge {
            0 => total_sigma == 2,  // pyridine-like `n` vs pyrrole `[nH]` / `n(R)` (sigma == 3)
            1 => total_sigma == 3,  // pyridinium `[nH+]`, N-oxide `[n+]([O-])`
            _ => false,
        },
        Element::O | Element::S | Element::SE | Element::TE => {
            atom.formal_charge == 1 && total_sigma == 2 // pyrylium `[o+]`
        }
        _ => false,
    }
}

fn kekulize_component(
    comp: &[usize],
    adj: &[Vec<(usize, usize)>],
    matched: &mut [bool],
    chosen: &mut Vec<usize>,
    budget: &mut usize,
) -> bool {
    // Pick the unmatched vertex with fewest available unmatched neighbors (MRV heuristic).
    let mut best_u: Option<usize> = None;
    let mut best_deg = usize::MAX;
    for &u in comp {
        if matched[u] {
            continue;
        }
        let deg = adj[u].iter().filter(|&&(v, _)| !matched[v]).count();
        if deg == 0 {
            return false;
        }
        if deg < best_deg {
            best_deg = deg;
            best_u = Some(u);
            if deg == 1 {
                break;
            }
        }
    }
    let Some(u) = best_u else {
        return true;
    };
    if *budget == 0 {
        return false;
    }
    *budget -= 1;

    matched[u] = true;
    for &(v, b_idx) in &adj[u] {
        if matched[v] {
            continue;
        }
        matched[v] = true;
        chosen.push(b_idx);
        if kekulize_component(comp, adj, matched, chosen, budget) {
            return true;
        }
        chosen.pop();
        matched[v] = false;
    }
    matched[u] = false;
    false
}
