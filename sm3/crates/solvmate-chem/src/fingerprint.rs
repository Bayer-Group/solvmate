//! Pure-Rust Morgan / ECFP circular molecular fingerprints and Tanimoto similarity.
//!
//! Implements the circular substructure fingerprinting algorithm of Rogers & Hahn
//! (*J. Chem. Inf. Model.* 2010, 50, 742–754):
//!
//! - Heavy-atom projection with order-independent Daylight/ECFP radius-0 atomic invariants
//!   (atomic number, heavy degree, total attached hydrogens, formal charge, heavy bond-order
//!   sum, ring membership, and Hückel aromaticity).
//! - Iterative circular neighborhood hashing up to `radius` (`radius = 2` corresponds to
//!   **ECFP4**, diameter 4) with bond-set structural deduplication so identical circular
//!   substructures are folded once regardless of input atom ordering.
//! - Deterministic 64-bit `SplitMix64` mixing folded into a 2048-bit (`[u64; 32]`) bitset,
//!   ensuring identical bit patterns across platforms and Rust versions.

use std::collections::HashSet;

use crate::element::Element;
use crate::mol::Molecule;

/// Number of bits in a standard folded ECFP/Morgan bit-vector fingerprint.
pub const FP_NUM_BITS: usize = 2048;

/// Number of 64-bit words backing [`Fingerprint`] (`2048 / 64 = 32`).
pub const FP_WORDS: usize = FP_NUM_BITS / 64;

/// Fixed-size 2048-bit molecular fingerprint (`[u64; 32]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Fingerprint {
    bits: [u64; FP_WORDS],
}

impl Default for Fingerprint {
    fn default() -> Self {
        Self::empty()
    }
}

impl Fingerprint {
    /// Creates an all-zero fingerprint.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            bits: [0_u64; FP_WORDS],
        }
    }

    /// Sets bit `bit % FP_NUM_BITS`.
    pub fn set_bit(&mut self, bit: usize) {
        let idx = bit % FP_NUM_BITS;
        self.bits[idx / 64] |= 1_u64 << (idx % 64);
    }

    /// Returns `true` if bit `bit % FP_NUM_BITS` is set.
    #[must_use]
    pub const fn get_bit(&self, bit: usize) -> bool {
        let idx = bit % FP_NUM_BITS;
        (self.bits[idx / 64] & (1_u64 << (idx % 64))) != 0
    }

    /// Returns the number of set (`1`) bits.
    #[must_use]
    pub const fn popcount(&self) -> u32 {
        let mut total = 0_u32;
        let mut i = 0_usize;
        while i < FP_WORDS {
            total += self.bits[i].count_ones();
            i += 1;
        }
        total
    }

    /// Borrows the underlying 32 `u64` words.
    #[must_use]
    pub const fn bits(&self) -> &[u64; FP_WORDS] {
        &self.bits
    }

    /// Computes the Tanimoto (Jaccard) similarity `|A ∩ B| / |A ∪ B|` in `[0.0, 1.0]`.
    ///
    /// Returns `0.0` if both fingerprints are empty (`|A ∪ B| == 0`), matching `RDKit`'s convention.
    #[must_use]
    pub fn tanimoto(&self, other: &Self) -> f64 {
        tanimoto_similarity(self, other)
    }
}

/// Computes the Tanimoto (Jaccard) similarity `|A ∩ B| / |A ∪ B|` between two fingerprints.
///
/// Returns `0.0` when both fingerprints have zero set bits.
#[must_use]
pub fn tanimoto_similarity(a: &Fingerprint, b: &Fingerprint) -> f64 {
    let mut inter = 0_u32;
    let mut uni = 0_u32;
    for i in 0..FP_WORDS {
        inter += (a.bits[i] & b.bits[i]).count_ones();
        uni += (a.bits[i] | b.bits[i]).count_ones();
    }
    if uni == 0 {
        0.0
    } else {
        f64::from(inter) / f64::from(uni)
    }
}

/// Computes an **ECFP4** (Morgan circular, radius `2`, 2048-bit) fingerprint for `mol`.
#[must_use]
pub fn ecfp4_fingerprint(mol: &Molecule) -> Fingerprint {
    morgan_fingerprint(mol, 2)
}

/// Computes a folded 2048-bit Morgan / ECFP circular fingerprint of the given `radius`.
///
/// `radius = 0` hashes only atomic invariants (ECFP0), `radius = 1` gives ECFP2,
/// `radius = 2` gives ECFP4, and `radius = 3` gives ECFP6.
#[must_use]
pub fn morgan_fingerprint(mol: &Molecule, radius: usize) -> Fingerprint {
    let n = mol.num_atoms();
    let mut fp = Fingerprint::empty();
    if n == 0 {
        return fp;
    }

    // Identify heavy atoms; explicit H neighbors contribute to total H count on their parent.
    let is_heavy: Vec<bool> = (0..n)
        .map(|i| mol.atoms[i].element != Element::H)
        .collect();
    let heavy_atoms: Vec<usize> = (0..n).filter(|&i| is_heavy[i]).collect();
    if heavy_atoms.is_empty() {
        // Pure-hydrogen edge case (e.g. [H][H]): fall back to hashing all atoms at r = 0.
        for i in 0..n {
            let id = hash_atom_invariant(mol, i, 0, u32::from(mol.atoms[i].implicit_hs), 0);
            fp.set_bit(fold_bit(id));
        }
        return fp;
    }

    let mut cur_ids = vec![0_u64; n];
    let mut env_bonds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut seen_bond_sets: HashSet<Vec<usize>> = HashSet::new();

    // Radius 0: atomic invariants for every heavy atom.
    for &u in &heavy_atoms {
        let mut heavy_deg = 0_u32;
        let mut explicit_h_nbrs = 0_u32;
        let mut heavy_bo_x2 = 0_u32;
        for &(v, b_idx) in &mol.adj[u] {
            if is_heavy[v] {
                heavy_deg += 1;
                heavy_bo_x2 += u32::from(mol.bonds[b_idx].order.order_times_two());
            } else {
                explicit_h_nbrs += 1;
            }
        }
        let total_hs = u32::from(mol.atoms[u].implicit_hs) + explicit_h_nbrs;
        let id = hash_atom_invariant(mol, u, heavy_deg, total_hs, heavy_bo_x2);
        cur_ids[u] = id;
        fp.set_bit(fold_bit(id));
    }

    // Track single-atom (empty bond-set) features separately; bond-set deduplication
    // applies to multi-atom circular environments (r >= 1).
    let mut next_ids = vec![0_u64; n];
    let mut next_env_bonds: Vec<Vec<usize>> = vec![Vec::new(); n];

    for r in 1..=radius {
        let mut candidates: Vec<(Vec<usize>, u64, usize)> = Vec::with_capacity(heavy_atoms.len());

        for &u in &heavy_atoms {
            let mut nbr_pairs: Vec<(u8, u64)> = Vec::new();
            let mut bset = env_bonds[u].clone();
            for &(v, b_idx) in &mol.adj[u] {
                if !is_heavy[v] {
                    continue;
                }
                let bo = mol.bonds[b_idx].order.order_times_two();
                nbr_pairs.push((bo, cur_ids[v]));
                bset.push(b_idx);
                bset.extend_from_slice(&env_bonds[v]);
            }
            if nbr_pairs.is_empty() {
                next_ids[u] = cur_ids[u];
                next_env_bonds[u].clear();
                continue;
            }
            nbr_pairs.sort_unstable();
            bset.sort_unstable();
            bset.dedup();

            let new_id = hash_radius_step(r, cur_ids[u], &nbr_pairs);
            next_ids[u] = new_id;
            next_env_bonds[u].clone_from(&bset);
            candidates.push((bset, new_id, u));
        }

        // Rogers & Hahn deterministic deduplication: sort by (bond_set, new_id) so the
        // smallest identifier wins whenever multiple centers span the exact same bond set.
        candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (bset, new_id, _u) in candidates {
            if seen_bond_sets.insert(bset) {
                fp.set_bit(fold_bit(new_id));
            }
        }

        std::mem::swap(&mut cur_ids, &mut next_ids);
        std::mem::swap(&mut env_bonds, &mut next_env_bonds);
    }

    fp
}

#[inline]
fn fold_bit(hash: u64) -> usize {
    #[allow(clippy::cast_possible_truncation)]
    let idx = (hash as usize) % FP_NUM_BITS;
    idx
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
const fn combine_hash(acc: u64, val: u64) -> u64 {
    splitmix64(acc ^ val.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

fn hash_atom_invariant(
    mol: &Molecule,
    idx: usize,
    heavy_deg: u32,
    total_hs: u32,
    heavy_bo_x2: u32,
) -> u64 {
    let a = &mol.atoms[idx];
    let charge_u8 = a.formal_charge.to_ne_bytes()[0];
    let mut h = 0x517C_C1B7_2722_0A95_u64;
    h = combine_hash(h, u64::from(a.element.atomic_number()));
    h = combine_hash(h, u64::from(heavy_deg));
    h = combine_hash(h, u64::from(total_hs));
    h = combine_hash(h, u64::from(charge_u8));
    h = combine_hash(h, u64::from(heavy_bo_x2));
    h = combine_hash(h, u64::from(a.is_in_ring));
    h = combine_hash(h, u64::from(a.is_aromatic));
    h
}

fn hash_radius_step(radius: usize, center_id: u64, sorted_nbrs: &[(u8, u64)]) -> u64 {
    let mut h = combine_hash(0xA076_1D64_78BD_642F_u64, radius as u64);
    h = combine_hash(h, center_id);
    for &(bo_x2, nbr_id) in sorted_nbrs {
        h = combine_hash(h, u64::from(bo_x2));
        h = combine_hash(h, nbr_id);
    }
    h
}
