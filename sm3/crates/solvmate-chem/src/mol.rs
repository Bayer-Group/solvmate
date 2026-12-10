//! Core molecular graph data structures shared across parsing, perception, featurization, and sketching.

use crate::element::Element;

/// Chemical bond order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BondOrder {
    Single,
    Double,
    Triple,
    Quadruple,
    Aromatic,
}

impl BondOrder {
    /// Returns the bond order multiplied by 2 (avoids floating-point inaccuracy for 1.5 aromatic bonds).
    #[must_use]
    pub const fn order_times_two(self) -> u8 {
        match self {
            Self::Single => 2,
            Self::Aromatic => 3,
            Self::Double => 4,
            Self::Triple => 6,
            Self::Quadruple => 8,
        }
    }
}

/// Tetrahedral chirality annotation on an atom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Chirality {
    #[default]
    None,
    /// `OpenSMILES` `@` (counter-clockwise in SMILES neighbor order).
    Ccw,
    /// `OpenSMILES` `@@` (clockwise in SMILES neighbor order).
    Cw,
}

/// Bond directional / stereochemical annotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BondStereo {
    #[default]
    None,
    /// Directional `/` in SMILES (relative to `u -> v` bond direction).
    Up,
    /// Directional `\` in SMILES (relative to `u -> v` bond direction).
    Down,
    /// Perceived E/Z cis double bond.
    Cis,
    /// Perceived E/Z trans double bond.
    Trans,
    /// 2D Molfile / sketcher wedged bond (from `u` to `v`).
    Wedge,
    /// 2D Molfile / sketcher hashed bond (from `u` to `v`).
    Hash,
}

/// Perceived atomic orbital hybridization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Hybridization {
    S,
    Sp,
    Sp2,
    Sp3,
    Sp3d,
    Sp3d2,
    #[default]
    Other,
}

/// An atom vertex in a [`Molecule`].
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq)]
pub struct Atom {
    pub element: Element,
    pub formal_charge: i8,
    pub isotope: Option<u16>,
    /// Explicit hydrogen count specified inside SMILES brackets (e.g. `[nH]` -> `Some(1)`).
    pub explicit_hs: Option<u8>,
    /// Computed implicit hydrogen count after perception.
    pub implicit_hs: u8,
    pub is_aromatic: bool,
    pub chirality: Chirality,
    pub atom_class: Option<u16>,
    /// Optional 2D coordinates (populated by Molfile V2000 or 2D sketcher).
    pub coords_2d: Option<[f64; 2]>,
    // --- Perceived chemical properties (populated by `perceive::perceive`) ---
    pub hybridization: Hybridization,
    pub is_in_ring: bool,
    /// Bitmask for membership in rings of size 3..=8: bit `(size - 3)` set iff atom is in a ring of `size`.
    pub ring_sizes_mask: u8,
    pub is_hbond_donor: bool,
    pub is_hbond_acceptor: bool,
}

impl Atom {
    /// Creates a neutral atom with default properties.
    #[must_use]
    pub const fn new(element: Element) -> Self {
        Self {
            element,
            formal_charge: 0,
            isotope: None,
            explicit_hs: None,
            implicit_hs: 0,
            is_aromatic: false,
            chirality: Chirality::None,
            atom_class: None,
            coords_2d: None,
            hybridization: Hybridization::Other,
            is_in_ring: false,
            ring_sizes_mask: 0,
            is_hbond_donor: false,
            is_hbond_acceptor: false,
        }
    }

    /// Returns true if this atom belongs to at least one simple ring of `size` (`3..=8`).
    #[must_use]
    pub const fn is_in_ring_size(&self, size: u8) -> bool {
        if size < 3 || size > 8 {
            return false;
        }
        (self.ring_sizes_mask & (1_u8 << (size - 3))) != 0
    }

    /// Marks this atom as belonging to a ring of `size` (`3..=8`).
    pub const fn set_ring_size(&mut self, size: u8) {
        if size >= 3 && size <= 8 {
            self.ring_sizes_mask |= 1_u8 << (size - 3);
            self.is_in_ring = true;
        }
    }
}

/// An undirected bond edge between atoms `u` and `v`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bond {
    pub u: usize,
    pub v: usize,
    pub order: BondOrder,
    pub stereo: BondStereo,
    pub is_aromatic: bool,
    pub is_in_ring: bool,
    pub is_conjugated: bool,
}

impl Bond {
    /// Creates a bond between atom indices `u` and `v`.
    #[must_use]
    pub const fn new(u: usize, v: usize, order: BondOrder) -> Self {
        Self {
            u,
            v,
            order,
            stereo: BondStereo::None,
            is_aromatic: matches!(order, BondOrder::Aromatic),
            is_in_ring: false,
            is_conjugated: matches!(
                order,
                BondOrder::Double | BondOrder::Triple | BondOrder::Aromatic
            ),
        }
    }

    /// Returns the other endpoint of this bond given one endpoint `atom`.
    #[must_use]
    pub const fn other(&self, atom: usize) -> usize {
        if self.u == atom { self.v } else { self.u }
    }
}

/// Molecular graph storing atoms, bonds, and adjacency lists.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Molecule {
    pub atoms: Vec<Atom>,
    pub bonds: Vec<Bond>,
    /// For each atom index `i`, stores `(neighbor_atom_idx, bond_idx)` pairs.
    pub adj: Vec<Vec<(usize, usize)>>,
}

impl Molecule {
    /// Creates an empty molecule.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            atoms: Vec::new(),
            bonds: Vec::new(),
            adj: Vec::new(),
        }
    }

    /// Adds an atom and returns its index.
    pub fn add_atom(&mut self, atom: Atom) -> usize {
        let idx = self.atoms.len();
        self.atoms.push(atom);
        self.adj.push(Vec::new());
        idx
    }

    /// Adds a bond between `u` and `v` and returns its index (or `None` if indices are invalid or equal).
    pub fn add_bond(&mut self, mut bond: Bond) -> Option<usize> {
        if bond.u == bond.v || bond.u >= self.atoms.len() || bond.v >= self.atoms.len() {
            return None;
        }
        // Prevent duplicate parallel bonds between the same pair of atoms.
        if self.find_bond(bond.u, bond.v).is_some() {
            return None;
        }
        if matches!(bond.order, BondOrder::Aromatic) {
            bond.is_aromatic = true;
        }
        let idx = self.bonds.len();
        self.adj[bond.u].push((bond.v, idx));
        self.adj[bond.v].push((bond.u, idx));
        self.bonds.push(bond);
        Some(idx)
    }

    /// Finds the bond index connecting `u` and `v`, if any.
    #[must_use]
    pub fn find_bond(&self, u: usize, v: usize) -> Option<usize> {
        self.adj
            .get(u)?
            .iter()
            .find(|&&(nbr, _)| nbr == v)
            .map(|&(_, b_idx)| b_idx)
    }

    /// Number of explicit atoms in the molecular graph.
    #[must_use]
    pub const fn num_atoms(&self) -> usize {
        self.atoms.len()
    }

    /// Number of bonds in the molecular graph.
    #[must_use]
    pub const fn num_bonds(&self) -> usize {
        self.bonds.len()
    }

    /// Explicit graph degree (number of explicit neighbors) of atom `idx`.
    #[must_use]
    pub fn degree(&self, idx: usize) -> usize {
        self.adj.get(idx).map_or(0, Vec::len)
    }

    /// Total attached hydrogens (implicit + explicit bonded H neighbors) for atom `idx`.
    #[must_use]
    pub fn total_hydrogens(&self, idx: usize) -> u8 {
        let Some(atom) = self.atoms.get(idx) else {
            return 0;
        };
        let explicit_bonded_h = self.adj[idx]
            .iter()
            .filter(|&&(nbr, _)| self.atoms[nbr].element == Element::H)
            .count();
        atom.implicit_hs
            .saturating_add(u8::try_from(explicit_bonded_h).unwrap_or(u8::MAX))
    }

    /// Total valence (sum of explicit bond orders rounded up + implicit Hs) for atom `idx`.
    #[must_use]
    pub fn total_valence(&self, idx: usize) -> u8 {
        let Some(atom) = self.atoms.get(idx) else {
            return 0;
        };
        let bond_sum_x2: u16 = self.adj[idx]
            .iter()
            .map(|&(_, b_idx)| u16::from(self.bonds[b_idx].order.order_times_two()))
            .sum();
        // Round half-integer aromatic totals up (e.g., 3 -> 2, 4 -> 2, 5 -> 3).
        let explicit_valence = u8::try_from(bond_sum_x2.div_ceil(2)).unwrap_or(u8::MAX);
        explicit_valence.saturating_add(atom.implicit_hs)
    }

    /// Molecular weight in g/mol (including implicit hydrogens).
    #[must_use]
    pub fn molecular_weight(&self) -> f64 {
        let mut mw = 0.0_f64;
        for atom in &self.atoms {
            mw += atom.element.atomic_weight();
            mw += f64::from(atom.implicit_hs) * Element::H.atomic_weight();
        }
        mw
    }

    /// Total net formal charge of the molecule.
    #[must_use]
    pub fn total_charge(&self) -> i32 {
        self.atoms
            .iter()
            .map(|a| i32::from(a.formal_charge))
            .sum()
    }

    /// Returns a new molecule with explicit hydrogen atoms folded into `implicit_hs`
    /// (preserving isolated H atoms/ions and isotopes like `[2H]`, while maintaining
    /// tetrahedral chirality parity and E/Z directional bond stereo).
    #[must_use]
    pub fn remove_explicit_hydrogens(&self) -> Self {
        let mut keep = vec![true; self.atoms.len()];
        let mut extra_h = vec![0_u8; self.atoms.len()];
        let mut removed_h_ids: Vec<Vec<usize>> = vec![Vec::new(); self.atoms.len()];
        // Track directional stereo on removed H bonds: `(heavy_atom, stereo_out_from_heavy)`
        let mut removed_h_stereo: Vec<Option<BondStereo>> = vec![None; self.atoms.len()];

        for (idx, atom) in self.atoms.iter().enumerate() {
            if atom.element == Element::H
                && atom.formal_charge == 0
                && atom.isotope.is_none()
                && self.adj[idx].len() == 1
            {
                let (nbr, b_idx) = self.adj[idx][0];
                if self.atoms[nbr].element != Element::H
                    && self.bonds[b_idx].order == BondOrder::Single
                {
                    keep[idx] = false;
                    extra_h[nbr] = extra_h[nbr].saturating_add(1);
                    removed_h_ids[nbr].push(idx);
                    let b = &self.bonds[b_idx];
                    if matches!(b.stereo, BondStereo::Up | BondStereo::Down) {
                        let out_stereo = if b.u == nbr {
                            b.stereo
                        } else {
                            flip_directional(b.stereo)
                        };
                        removed_h_stereo[nbr] = Some(out_stereo);
                    }
                }
            }
        }

        let mut old_to_new = vec![None; self.atoms.len()];
        let mut out = Self::new();
        for (old_idx, atom) in self.atoms.iter().enumerate() {
            if keep[old_idx] {
                let mut cloned = atom.clone();
                cloned.implicit_hs = cloned.implicit_hs.saturating_add(extra_h[old_idx]);
                if let Some(exp) = cloned.explicit_hs {
                    cloned.explicit_hs = Some(exp.saturating_add(extra_h[old_idx]));
                } else if cloned.is_aromatic && extra_h[old_idx] > 0 {
                    // Explicit `[H]` on an aromatic atom (e.g. `c1ccn([H])c1`) specifies its H count.
                    cloned.explicit_hs = Some(extra_h[old_idx]);
                }

                // If a single explicit H was folded from a chiral center, update canonical
                // sorted-ID chirality parity for moving `h_id` to sentinel `usize::MAX`.
                if cloned.chirality != Chirality::None && removed_h_ids[old_idx].len() == 1 {
                    let h_id = removed_h_ids[old_idx][0];
                    let greater_kept = self.adj[old_idx]
                        .iter()
                        .filter(|&&(nbr, _)| keep[nbr] && nbr > h_id)
                        .count();
                    if greater_kept % 2 == 1 {
                        cloned.chirality = match cloned.chirality {
                            Chirality::Cw => Chirality::Ccw,
                            Chirality::Ccw => Chirality::Cw,
                            Chirality::None => Chirality::None,
                        };
                    }
                }

                let new_idx = out.add_atom(cloned);
                old_to_new[old_idx] = Some(new_idx);
            }
        }
        for bond in &self.bonds {
            if let (Some(nu), Some(nv)) = (old_to_new[bond.u], old_to_new[bond.v]) {
                let mut nb = *bond;
                nb.u = nu;
                nb.v = nv;
                let _ = out.add_bond(nb);
            }
        }

        // Transfer E/Z directional stereo from removed `[H]` bonds to the remaining single-bond
        // substituent on the same double-bond endpoint (with opposite direction).
        for (old_idx, maybe_dir) in removed_h_stereo.iter().enumerate() {
            let Some(h_dir_out) = *maybe_dir else {
                continue;
            };
            let Some(new_u) = old_to_new[old_idx] else {
                continue;
            };
            let has_double = out.adj[new_u]
                .iter()
                .any(|&(_, b_idx)| out.bonds[b_idx].order == BondOrder::Double);
            if !has_double {
                continue;
            }
            let single_bonds: Vec<usize> = out.adj[new_u]
                .iter()
                .filter(|&(_, b_idx)| out.bonds[*b_idx].order == BondOrder::Single)
                .map(|&(_, b_idx)| b_idx)
                .collect();
            if single_bonds.len() == 1 {
                let b_idx = single_bonds[0];
                if out.bonds[b_idx].stereo == BondStereo::None {
                    let opp_out = flip_directional(h_dir_out);
                    out.bonds[b_idx].stereo = if out.bonds[b_idx].u == new_u {
                        opp_out
                    } else {
                        flip_directional(opp_out)
                    };
                }
            }
        }
        out
    }

    /// Splits a disconnected molecule (e.g., salt or solvent mixture) into connected components.
    #[must_use]
    pub fn connected_components(&self) -> Vec<Vec<usize>> {
        let mut visited = vec![false; self.atoms.len()];
        let mut comps = Vec::new();
        let mut stack = Vec::new();

        for start in 0..self.atoms.len() {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            stack.push(start);
            let mut comp = Vec::new();
            while let Some(u) = stack.pop() {
                comp.push(u);
                for &(v, _) in &self.adj[u] {
                    if !visited[v] {
                        visited[v] = true;
                        stack.push(v);
                    }
                }
            }
            comp.sort_unstable();
            comps.push(comp);
        }
        comps
    }
}

const fn flip_directional(s: BondStereo) -> BondStereo {
    match s {
        BondStereo::Up => BondStereo::Down,
        BondStereo::Down => BondStereo::Up,
        other => other,
    }
}
