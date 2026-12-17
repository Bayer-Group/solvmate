//! Pure-Rust `OpenSMILES` parser and canonical SMILES writer.

use std::collections::HashMap;
use std::fmt;

use crate::element::Element;
use crate::mol::{Atom, Bond, BondOrder, BondStereo, Chirality, Molecule};
use crate::perceive::perceive;

/// Error returned when parsing a SMILES string fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmilesError {
    pub pos: usize,
    pub message: String,
}

impl SmilesError {
    fn new(pos: usize, msg: impl Into<String>) -> Self {
        Self {
            pos,
            message: msg.into(),
        }
    }
}

impl fmt::Display for SmilesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SMILES parse error at byte {}: {}", self.pos, self.message)
    }
}

impl std::error::Error for SmilesError {}

#[derive(Debug, Clone, Copy)]
struct PendingBond {
    order: Option<BondOrder>,
    stereo: BondStereo,
}

impl PendingBond {
    const fn empty() -> Self {
        Self {
            order: None,
            stereo: BondStereo::None,
        }
    }

    const fn is_specified(self) -> bool {
        self.order.is_some() || !matches!(self.stereo, BondStereo::None)
    }
}

/// Sentinel neighbor ID representing a bracketed implicit hydrogen in tetrahedral chirality.
pub(crate) const IMPLICIT_H_SENTINEL: usize = usize::MAX;

#[derive(Debug, Clone, Copy)]
struct RingOpen {
    atom: usize,
    bond: PendingBond,
    nbr_slot: usize,
}

/// Parses an `OpenSMILES` string into a perceived [`Molecule`].
///
/// # Errors
///
/// Returns [`SmilesError`] on invalid syntax, unknown elements, unmatched parentheses,
/// or unclosed ring digits.
pub fn parse_smiles(input: &str) -> Result<Molecule, SmilesError> {
    let raw = parse_smiles_raw(input)?;
    let mut mol = raw.remove_explicit_hydrogens();
    perceive(&mut mol);
    Ok(mol)
}

/// Parses an `OpenSMILES` string without running perception or hydrogen removal.
///
/// # Errors
///
/// Returns [`SmilesError`] on syntax errors.
#[allow(clippy::too_many_lines)]
pub fn parse_smiles_raw(input: &str) -> Result<Molecule, SmilesError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(SmilesError::new(0, "empty SMILES string"));
    }

    let bytes = trimmed.as_bytes();
    let mut pos = 0_usize;
    let mut mol = Molecule::new();
    let mut parse_nbrs: Vec<Vec<usize>> = Vec::new();
    let mut branch_stack: Vec<Option<usize>> = Vec::new();
    let mut current: Option<usize> = None;
    let mut pending = PendingBond::empty();
    let mut rings: HashMap<u16, RingOpen> = HashMap::new();

    while pos < bytes.len() {
        let ch = bytes[pos];
        match ch {
            b'(' => {
                if current.is_none() {
                    return Err(SmilesError::new(pos, "branch '(' without preceding atom"));
                }
                if pending.is_specified() {
                    return Err(SmilesError::new(pos, "dangling bond before '('"));
                }
                branch_stack.push(current);
                pos += 1;
            }
            b')' => {
                if pending.is_specified() {
                    return Err(SmilesError::new(pos, "dangling bond before ')'"));
                }
                let Some(saved) = branch_stack.pop() else {
                    return Err(SmilesError::new(pos, "unmatched ')'"));
                };
                current = saved;
                pos += 1;
            }
            b'.' => {
                if pending.is_specified() {
                    return Err(SmilesError::new(pos, "dangling bond before '.'"));
                }
                current = None;
                pos += 1;
            }
            b'-' | b'=' | b'#' | b'$' | b':' | b'/' | b'\\' => {
                if pending.is_specified() {
                    return Err(SmilesError::new(pos, "duplicate bond symbol"));
                }
                pending = match ch {
                    b'-' => PendingBond {
                        order: Some(BondOrder::Single),
                        stereo: BondStereo::None,
                    },
                    b'=' => PendingBond {
                        order: Some(BondOrder::Double),
                        stereo: BondStereo::None,
                    },
                    b'#' => PendingBond {
                        order: Some(BondOrder::Triple),
                        stereo: BondStereo::None,
                    },
                    b'$' => PendingBond {
                        order: Some(BondOrder::Quadruple),
                        stereo: BondStereo::None,
                    },
                    b':' => PendingBond {
                        order: Some(BondOrder::Aromatic),
                        stereo: BondStereo::None,
                    },
                    b'/' => PendingBond {
                        order: Some(BondOrder::Single),
                        stereo: BondStereo::Up,
                    },
                    b'\\' => PendingBond {
                        order: Some(BondOrder::Single),
                        stereo: BondStereo::Down,
                    },
                    _ => PendingBond::empty(),
                };
                pos += 1;
            }
            b'0'..=b'9' | b'%' => {
                let Some(atom_idx) = current else {
                    return Err(SmilesError::new(pos, "ring closure without preceding atom"));
                };
                let ring_num = parse_ring_number(bytes, &mut pos)?;
                let bond_spec = pending;
                pending = PendingBond::empty();

                if let Some(open) = rings.remove(&ring_num) {
                    if open.atom == atom_idx {
                        return Err(SmilesError::new(pos, "self-loop ring closure on single atom"));
                    }
                    let merged = merge_ring_bonds(open.bond, bond_spec, pos)?;
                    add_smiles_bond(&mut mol, open.atom, atom_idx, merged, pos)?;
                    parse_nbrs[open.atom][open.nbr_slot] = atom_idx;
                    parse_nbrs[atom_idx].push(open.atom);
                } else {
                    let nbr_slot = parse_nbrs[atom_idx].len();
                    parse_nbrs[atom_idx].push(0);
                    rings.insert(
                        ring_num,
                        RingOpen {
                            atom: atom_idx,
                            bond: bond_spec,
                            nbr_slot,
                        },
                    );
                }
            }
            b'[' => {
                let atom = parse_bracket_atom(bytes, &mut pos)?;
                let has_chiral_h =
                    atom.chirality != Chirality::None && atom.explicit_hs == Some(1);
                let new_idx = mol.add_atom(atom);
                parse_nbrs.push(Vec::new());
                if let Some(prev) = current {
                    add_smiles_bond(&mut mol, prev, new_idx, pending, pos)?;
                    parse_nbrs[prev].push(new_idx);
                    parse_nbrs[new_idx].push(prev);
                } else if pending.is_specified() {
                    return Err(SmilesError::new(pos, "leading bond before first atom"));
                }
                if has_chiral_h {
                    // OpenSMILES §3.9: bracket H sits immediately after parent (or first if root).
                    parse_nbrs[new_idx].push(IMPLICIT_H_SENTINEL);
                }
                pending = PendingBond::empty();
                current = Some(new_idx);
            }
            _ => {
                let atom = parse_organic_atom(bytes, &mut pos)?;
                let new_idx = mol.add_atom(atom);
                parse_nbrs.push(Vec::new());
                if let Some(prev) = current {
                    add_smiles_bond(&mut mol, prev, new_idx, pending, pos)?;
                    parse_nbrs[prev].push(new_idx);
                    parse_nbrs[new_idx].push(prev);
                } else if pending.is_specified() {
                    return Err(SmilesError::new(pos, "leading bond before first atom"));
                }
                pending = PendingBond::empty();
                current = Some(new_idx);
            }
        }
    }

    if !branch_stack.is_empty() {
        return Err(SmilesError::new(pos, "unclosed '(' branch"));
    }
    if pending.is_specified() {
        return Err(SmilesError::new(pos, "trailing bond at end of SMILES"));
    }
    if !rings.is_empty() {
        return Err(SmilesError::new(pos, "unclosed ring closure digit"));
    }
    if mol.num_atoms() == 0 {
        return Err(SmilesError::new(0, "SMILES contains no atoms"));
    }

    // Canonicalize every parsed tetrahedral chirality flag from input OpenSMILES neighbor order
    // into ascending neighbor atom-ID order (with `IMPLICIT_H_SENTINEL` = `usize::MAX`).
    for (u, nbrs) in parse_nbrs.iter().enumerate() {
        if mol.atoms[u].chirality != Chirality::None && nbrs.len() == 4 && is_odd_permutation(nbrs)
        {
            mol.atoms[u].chirality = flip_chirality(mol.atoms[u].chirality);
        }
    }

    Ok(mol)
}

/// Returns `true` if sorting `seq` into strictly ascending order requires an odd number of swaps.
pub(crate) fn is_odd_permutation(seq: &[usize]) -> bool {
    let mut inversions = 0_usize;
    for i in 0..seq.len() {
        for j in (i + 1)..seq.len() {
            if seq[i] > seq[j] {
                inversions += 1;
            }
        }
    }
    inversions % 2 == 1
}

pub(crate) const fn flip_chirality(c: Chirality) -> Chirality {
    match c {
        Chirality::Cw => Chirality::Ccw,
        Chirality::Ccw => Chirality::Cw,
        Chirality::None => Chirality::None,
    }
}

fn parse_ring_number(bytes: &[u8], pos: &mut usize) -> Result<u16, SmilesError> {
    if bytes[*pos] == b'%' {
        let start = *pos;
        *pos += 1;
        if *pos + 1 >= bytes.len()
            || !bytes[*pos].is_ascii_digit()
            || !bytes[*pos + 1].is_ascii_digit()
        {
            return Err(SmilesError::new(start, "expected two digits after '%'"));
        }
        let tens = u16::from(bytes[*pos] - b'0');
        let ones = u16::from(bytes[*pos + 1] - b'0');
        *pos += 2;
        Ok(tens * 10 + ones)
    } else {
        let digit = u16::from(bytes[*pos] - b'0');
        *pos += 1;
        Ok(digit)
    }
}

fn merge_ring_bonds(
    open: PendingBond,
    close: PendingBond,
    pos: usize,
) -> Result<PendingBond, SmilesError> {
    let order = match (open.order, close.order) {
        (None, None) => None,
        (Some(o), None) | (None, Some(o)) => Some(o),
        (Some(a), Some(b)) if a == b => Some(a),
        (Some(_), Some(_)) => {
            return Err(SmilesError::new(pos, "conflicting bond orders on ring closure"));
        }
    };
    let stereo = match (open.stereo, close.stereo) {
        (BondStereo::None, s) => flip_directional(s),
        (s, _) => s,
    };
    Ok(PendingBond { order, stereo })
}

const fn flip_directional(s: BondStereo) -> BondStereo {
    match s {
        BondStereo::Up => BondStereo::Down,
        BondStereo::Down => BondStereo::Up,
        other => other,
    }
}

fn add_smiles_bond(
    mol: &mut Molecule,
    u: usize,
    v: usize,
    pending: PendingBond,
    pos: usize,
) -> Result<(), SmilesError> {
    let order = pending.order.unwrap_or_else(|| {
        if mol.atoms[u].is_aromatic && mol.atoms[v].is_aromatic {
            BondOrder::Aromatic
        } else {
            BondOrder::Single
        }
    });
    let mut bond = Bond::new(u, v, order);
    bond.stereo = pending.stereo;
    if matches!(order, BondOrder::Aromatic) {
        bond.is_aromatic = true;
    }
    if mol.add_bond(bond).is_none() {
        return Err(SmilesError::new(pos, "duplicate or invalid bond"));
    }
    Ok(())
}

fn parse_organic_atom(bytes: &[u8], pos: &mut usize) -> Result<Atom, SmilesError> {
    let start = *pos;
    let ch = bytes[start];
    if ch == b'*' {
        *pos += 1;
        return Ok(Atom::new(Element::WILDCARD));
    }

    // Two-letter organic halogens: Cl, Br
    if start + 1 < bytes.len() {
        match (ch, bytes[start + 1]) {
            (b'C', b'l') => {
                *pos += 2;
                return Ok(Atom::new(Element::CL));
            }
            (b'B', b'r') => {
                *pos += 2;
                return Ok(Atom::new(Element::BR));
            }
            _ => {}
        }
    }

    // Single-letter organic or aromatic subset
    let (elem, aromatic) = match ch {
        b'B' => (Element::B, false),
        b'C' => (Element::C, false),
        b'N' => (Element::N, false),
        b'O' => (Element::O, false),
        b'P' => (Element::P, false),
        b'S' => (Element::S, false),
        b'F' => (Element::F, false),
        b'I' => (Element::I, false),
        b'b' => (Element::B, true),
        b'c' => (Element::C, true),
        b'n' => (Element::N, true),
        b'o' => (Element::O, true),
        b'p' => (Element::P, true),
        b's' => (Element::S, true),
        _ => {
            return Err(SmilesError::new(
                start,
                format!("unexpected character '{}'", char::from(ch)),
            ));
        }
    };
    *pos += 1;
    let mut atom = Atom::new(elem);
    atom.is_aromatic = aromatic;
    Ok(atom)
}

fn parse_bracket_atom(bytes: &[u8], pos: &mut usize) -> Result<Atom, SmilesError> {
    let start = *pos;
    *pos += 1; // skip '['

    // 1. Optional isotope digits
    let mut isotope: Option<u16> = None;
    let iso_start = *pos;
    while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
        *pos += 1;
    }
    if *pos > iso_start {
        let iso_str = std::str::from_utf8(&bytes[iso_start..*pos])
            .map_err(|_| SmilesError::new(iso_start, "invalid UTF-8 in isotope"))?;
        let val = iso_str
            .parse::<u16>()
            .map_err(|_| SmilesError::new(iso_start, "isotope out of range"))?;
        isotope = Some(val);
    }

    // 2. Element symbol (uppercase + optional lowercase, OR lowercase aromatic, OR '*')
    if *pos >= bytes.len() {
        return Err(SmilesError::new(start, "unclosed '[' bracket atom"));
    }
    let (element, is_aromatic) = parse_bracket_symbol(bytes, pos)?;

    // 3. Optional chirality (@ or @@)
    let mut chirality = Chirality::None;
    if *pos < bytes.len() && bytes[*pos] == b'@' {
        *pos += 1;
        if *pos < bytes.len() && bytes[*pos] == b'@' {
            *pos += 1;
            chirality = Chirality::Cw;
        } else {
            chirality = Chirality::Ccw;
        }
    }

    // 4. Optional explicit hydrogen count (H, H0..H9)
    let mut explicit_hs = 0_u8;
    if *pos < bytes.len() && bytes[*pos] == b'H' {
        *pos += 1;
        if *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
            explicit_hs = bytes[*pos] - b'0';
            *pos += 1;
        } else {
            explicit_hs = 1;
        }
    }

    // 5. Optional formal charge (+, -, ++, --, +2, -2, ...)
    let mut formal_charge = 0_i8;
    if *pos < bytes.len() && (bytes[*pos] == b'+' || bytes[*pos] == b'-') {
        let sign: i8 = if bytes[*pos] == b'+' { 1 } else { -1 };
        let ch = bytes[*pos];
        *pos += 1;
        if *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
            let dig_start = *pos;
            while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
                *pos += 1;
            }
            let mag = std::str::from_utf8(&bytes[dig_start..*pos])
                .ok()
                .and_then(|s| s.parse::<i8>().ok())
                .ok_or_else(|| SmilesError::new(dig_start, "invalid formal charge magnitude"))?;
            formal_charge = sign.saturating_mul(mag);
        } else {
            let mut count = 1_i8;
            while *pos < bytes.len() && bytes[*pos] == ch {
                count = count.saturating_add(1);
                *pos += 1;
            }
            formal_charge = sign.saturating_mul(count);
        }
    }

    // 6. Optional atom class (:digits)
    let mut atom_class = None;
    if *pos < bytes.len() && bytes[*pos] == b':' {
        *pos += 1;
        let cls_start = *pos;
        while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
            *pos += 1;
        }
        if *pos == cls_start {
            return Err(SmilesError::new(cls_start, "expected atom class digits after ':'"));
        }
        let val = std::str::from_utf8(&bytes[cls_start..*pos])
            .ok()
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| SmilesError::new(cls_start, "invalid atom class"))?;
        atom_class = Some(val);
    }

    if *pos >= bytes.len() || bytes[*pos] != b']' {
        return Err(SmilesError::new(*pos, "expected closing ']' for bracket atom"));
    }
    *pos += 1; // skip ']'

    let mut atom = Atom::new(element);
    atom.isotope = isotope;
    atom.is_aromatic = is_aromatic;
    atom.chirality = chirality;
    atom.explicit_hs = Some(explicit_hs);
    atom.implicit_hs = explicit_hs;
    atom.formal_charge = formal_charge;
    atom.atom_class = atom_class;
    Ok(atom)
}

fn parse_bracket_symbol(bytes: &[u8], pos: &mut usize) -> Result<(Element, bool), SmilesError> {
    let start = *pos;
    let first = bytes[start];
    if first == b'*' {
        *pos += 1;
        return Ok((Element::WILDCARD, false));
    }
    if first.is_ascii_uppercase() {
        // Try 2-letter symbol first (e.g., Cl, Na, Fe, Se), then 1-letter.
        if start + 1 < bytes.len()
            && bytes[start + 1].is_ascii_lowercase()
            && let Ok(sym2) = std::str::from_utf8(&bytes[start..start + 2])
            && let Some(el) = Element::from_symbol(sym2)
        {
            *pos += 2;
            return Ok((el, false));
        }
        let sym1 = std::str::from_utf8(&bytes[start..=start])
            .map_err(|_| SmilesError::new(start, "invalid UTF-8 symbol"))?;
        let el = Element::from_symbol(sym1)
            .ok_or_else(|| SmilesError::new(start, format!("unknown element '{sym1}'")))?;
        *pos += 1;
        return Ok((el, false));
    }
    if first.is_ascii_lowercase() {
        // Try 2-letter aromatic symbol (se, as, te), then 1-letter (b, c, n, o, p, s).
        if start + 1 < bytes.len()
            && bytes[start + 1].is_ascii_lowercase()
            && let Ok(sym2) = std::str::from_utf8(&bytes[start..start + 2])
            && let Some(el) = Element::from_aromatic_symbol(sym2)
        {
            *pos += 2;
            return Ok((el, true));
        }
        let sym1 = std::str::from_utf8(&bytes[start..=start])
            .map_err(|_| SmilesError::new(start, "invalid UTF-8 aromatic symbol"))?;
        let el = Element::from_aromatic_symbol(sym1)
            .ok_or_else(|| SmilesError::new(start, format!("unknown aromatic element '{sym1}'")))?;
        *pos += 1;
        return Ok((el, true));
    }

    Err(SmilesError::new(
        start,
        format!("expected element symbol, got '{}'", char::from(first)),
    ))
}

/// Generates a deterministic canonical SMILES string for a perceived [`Molecule`].
///
/// Uses iterative Morgan/Weininger invariant refinement to order disconnected components
/// and DFS traversal, so equivalent inputs (e.g., `OCC` and `CCO`, or `C1=CC=CC=C1` and
/// `c1ccccc1`) produce identical SMILES strings.
#[must_use]
pub fn to_canonical_smiles(mol: &Molecule) -> String {
    if mol.num_atoms() == 0 {
        return String::new();
    }
    let ranks = canonical_atom_ranks(mol);
    let comps = mol.connected_components();
    let mut comp_smiles: Vec<String> = comps
        .into_iter()
        .map(|comp| component_to_smiles(mol, &comp, &ranks))
        .collect();
    comp_smiles.sort();
    comp_smiles.join(".")
}

/// Initial Morgan atom invariant key (element, degree, Hs, charge, rings, aromaticity, isotope, atom class).
type AtomInvariant = (u8, usize, u8, i8, u8, bool, u16, u16);

/// Computes deterministic symmetry-refined atom ranks (Weininger-style partition refinement).
pub(crate) fn canonical_atom_ranks(mol: &Molecule) -> Vec<usize> {
    let n = mol.num_atoms();
    let invs: Vec<AtomInvariant> = (0..n)
        .map(|i| {
            let a = &mol.atoms[i];
            (
                a.element.atomic_number(),
                mol.degree(i),
                a.implicit_hs,
                a.formal_charge,
                a.ring_sizes_mask,
                a.is_aromatic,
                a.isotope.unwrap_or(0),
                a.atom_class.unwrap_or(0),
            )
        })
        .collect();

    let mut ranks = compress_ranks(&invs);
    for _ in 0..n.min(64) {
        let prev_classes = ranks.iter().copied().max().unwrap_or(0);
        let keys: Vec<(usize, Vec<(u8, usize)>)> = (0..n)
            .map(|i| {
                let mut nbr_keys: Vec<(u8, usize)> = mol.adj[i]
                    .iter()
                    .map(|&(nbr, b_idx)| (mol.bonds[b_idx].order.order_times_two(), ranks[nbr]))
                    .collect();
                nbr_keys.sort_unstable();
                (ranks[i], nbr_keys)
            })
            .collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| keys[a].cmp(&keys[b]));

        let mut next_ranks = vec![0_usize; n];
        let mut cur = 0_usize;
        for idx in 0..n {
            if idx > 0 && keys[order[idx]] != keys[order[idx - 1]] {
                cur += 1;
            }
            next_ranks[order[idx]] = cur;
        }
        let new_classes = cur;
        ranks = next_ranks;
        if new_classes == prev_classes || new_classes + 1 == n {
            break;
        }
    }
    ranks
}

fn compress_ranks<T: Ord>(invs: &[T]) -> Vec<usize> {
    let n = invs.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| invs[a].cmp(&invs[b]));
    let mut ranks = vec![0_usize; n];
    let mut cur = 0_usize;
    for idx in 0..n {
        if idx > 0 && invs[order[idx]] != invs[order[idx - 1]] {
            cur += 1;
        }
        ranks[order[idx]] = cur;
    }
    ranks
}

#[allow(clippy::too_many_arguments)]
fn dfs_spanning_tree(
    mol: &Molecule,
    ranks: &[usize],
    u: usize,
    visited: &mut [bool],
    parent: &mut [Option<usize>],
    tree_children: &mut [Vec<(usize, usize)>],
    back_edges: &mut Vec<(usize, usize, usize)>,
    in_stack: &mut [bool],
) {
    visited[u] = true;
    in_stack[u] = true;
    let mut nbrs = mol.adj[u].clone();
    nbrs.sort_by_key(|&(v, b_idx)| (ranks[v], mol.bonds[b_idx].order.order_times_two()));

    for (v, b_idx) in nbrs {
        if Some(v) == parent[u] {
            continue;
        }
        if !visited[v] {
            parent[v] = Some(u);
            tree_children[u].push((v, b_idx));
            dfs_spanning_tree(
                mol,
                ranks,
                v,
                visited,
                parent,
                tree_children,
                back_edges,
                in_stack,
            );
        } else if in_stack[v] {
            back_edges.push((v, u, b_idx));
        }
    }
    in_stack[u] = false;
}

fn component_to_smiles(mol: &Molecule, comp: &[usize], ranks: &[usize]) -> String {
    let start = comp
        .iter()
        .copied()
        .min_by_key(|&a| (ranks[a], mol.degree(a)))
        .unwrap_or(comp[0]);

    // Step 1: Build deterministic DFS spanning tree and discover back-edges (ring closures).
    let n = mol.num_atoms();
    let mut visited = vec![false; n];
    let mut parent = vec![None; n];
    let mut tree_children: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let mut back_edges: Vec<(usize, usize, usize)> = Vec::new(); // (ancestor, descendant, bond_idx)

    let mut in_stack = vec![false; n];
    dfs_spanning_tree(
        mol,
        ranks,
        start,
        &mut visited,
        &mut parent,
        &mut tree_children,
        &mut back_edges,
        &mut in_stack,
    );

    // Step 2: Assign back-edges to ancestor/descendant with ring-digit recycling during emit.
    // Store `(partner_atom, bond_idx, edge_id)` on each endpoint.
    let mut ring_opens: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); n];
    let mut ring_closes: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for (edge_id, &(anc, desc, b_idx)) in back_edges.iter().enumerate() {
        ring_opens[anc].push((desc, b_idx, edge_id));
        ring_closes[desc].push((anc, edge_id));
    }

    // Step 3: Assign canonical `/` and `\` directional bonds for perceived Cis/Trans double bonds.
    let dir_bonds = assign_canonical_ez_directions(mol, comp, ranks, &parent);

    // Step 4: Emit SMILES string along the spanning tree with recycled ring digits `1..=99`.
    let mut active_ring_nums: Vec<Option<u16>> = vec![None; back_edges.len()];
    let mut used_digits = [false; 100];
    let mut out = String::new();
    emit_smiles_node(
        mol,
        start,
        &parent,
        &tree_children,
        &ring_opens,
        &ring_closes,
        &dir_bonds,
        &mut active_ring_nums,
        &mut used_digits,
        &mut out,
    );
    out
}

/// Assigns canonical `/` (`Up`) and `\` (`Down`) stereo onto single bonds flanking every
/// perceived `Cis`/`Trans` double bond in `comp`, oriented along `bond.u -> bond.v`.
fn assign_canonical_ez_directions(
    mol: &Molecule,
    comp: &[usize],
    ranks: &[usize],
    parent: &[Option<usize>],
) -> HashMap<usize, BondStereo> {
    let mut dir_map: HashMap<usize, BondStereo> = HashMap::new();
    let in_comp = |a: usize| comp.binary_search(&a).is_ok();

    let mut stereo_doubles: Vec<usize> = mol
        .bonds
        .iter()
        .enumerate()
        .filter(|(_, b)| {
            b.order == BondOrder::Double
                && !b.is_in_ring
                && matches!(b.stereo, BondStereo::Cis | BondStereo::Trans)
                && in_comp(b.u)
        })
        .map(|(idx, _)| idx)
        .collect();
    // Deterministic processing order by canonical endpoint ranks
    stereo_doubles.sort_by_key(|&b_idx| {
        let b = &mol.bonds[b_idx];
        (ranks[b.u].min(ranks[b.v]), ranks[b.u].max(ranks[b.v]))
    });

    for b_idx in stereo_doubles {
        let bond = &mol.bonds[b_idx];
        let is_cis = bond.stereo == BondStereo::Cis;
        // Order endpoints deterministically so `u` is the earlier/lower-rank side
        let (u, v) = if parent[bond.v] == Some(bond.u) {
            (bond.u, bond.v)
        } else if parent[bond.u] == Some(bond.v) {
            (bond.v, bond.u)
        } else if ranks[bond.u] <= ranks[bond.v] {
            (bond.u, bond.v)
        } else {
            (bond.v, bond.u)
        };

        let Some((ref_u, bu)) = highest_rank_single_nbr(mol, ranks, u, v) else {
            continue;
        };
        let Some((_ref_v, bv)) = highest_rank_single_nbr(mol, ranks, v, u) else {
            continue;
        };

        let existing_u = dir_map.get(&bu).map(|&s| {
            let raw_up = s == BondStereo::Up;
            if mol.bonds[bu].u == u { raw_up } else { !raw_up }
        });
        let existing_v = dir_map.get(&bv).map(|&s| {
            let raw_up = s == BondStereo::Up;
            if mol.bonds[bv].u == v { raw_up } else { !raw_up }
        });

        let (du, dv) = match (existing_u, existing_v) {
            (Some(du), _) => (du, if is_cis { du } else { !du }),
            (None, Some(dv)) => (if is_cis { dv } else { !dv }, dv),
            (None, None) => {
                // Choose outgoing `u -> ref_u` so the emitted symbol along DFS (`parent -> child`) is `/`.
                let du = parent[u] != Some(ref_u);
                let dv = if is_cis { du } else { !du };
                (du, dv)
            }
        };

        dir_map.entry(bu).or_insert_with(|| {
            let b = &mol.bonds[bu];
            let up_uv = if b.u == u { du } else { !du };
            if up_uv { BondStereo::Up } else { BondStereo::Down }
        });
        dir_map.entry(bv).or_insert_with(|| {
            let b = &mol.bonds[bv];
            let up_uv = if b.u == v { dv } else { !dv };
            if up_uv { BondStereo::Up } else { BondStereo::Down }
        });
    }

    dir_map
}

fn highest_rank_single_nbr(
    mol: &Molecule,
    ranks: &[usize],
    center: usize,
    other: usize,
) -> Option<(usize, usize)> {
    let subs: Vec<(usize, usize)> = mol.adj[center]
        .iter()
        .copied()
        .filter(|&(nbr, _)| nbr != other)
        .collect();
    match subs.len() {
        1 => Some(subs[0]),
        2 => match ranks[subs[0].0].cmp(&ranks[subs[1].0]) {
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Greater => Some(subs[0]),
            std::cmp::Ordering::Less => Some(subs[1]),
        },
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_smiles_node(
    mol: &Molecule,
    u: usize,
    parent: &[Option<usize>],
    tree_children: &[Vec<(usize, usize)>],
    ring_opens: &[Vec<(usize, usize, usize)>],
    ring_closes: &[Vec<(usize, usize)>],
    dir_bonds: &HashMap<usize, BondStereo>,
    active_ring_nums: &mut [Option<u16>],
    used_digits: &mut [bool; 100],
    out: &mut String,
) {
    // Sort ring closures by ascending active ring digit so symmetric fused rings
    // (e.g., pyrene `c34` vs `c43`) emit deterministically regardless of input atom order.
    let mut sorted_closes = ring_closes[u].clone();
    sorted_closes.sort_by_key(|&(_, edge_id)| active_ring_nums[edge_id].unwrap_or(u16::MAX));

    // Compute exact emitted OpenSMILES neighbor order for tetrahedral chirality parity:
    //   [parent?, IMPLICIT_H (if implicit_hs == 1)?, ring_closes..., ring_opens..., children...]
    let emitted_chirality = if mol.atoms[u].chirality == Chirality::None {
        Chirality::None
    } else {
        let mut emitted_nbrs = Vec::with_capacity(4);
        if let Some(p) = parent[u] {
            emitted_nbrs.push(p);
        }
        if mol.atoms[u].implicit_hs == 1 {
            emitted_nbrs.push(IMPLICIT_H_SENTINEL);
        }
        for &(partner, _) in &sorted_closes {
            emitted_nbrs.push(partner);
        }
        for &(partner, _, _) in &ring_opens[u] {
            emitted_nbrs.push(partner);
        }
        for &(child, _) in &tree_children[u] {
            emitted_nbrs.push(child);
        }
        if emitted_nbrs.len() == 4 && is_odd_permutation(&emitted_nbrs) {
            flip_chirality(mol.atoms[u].chirality)
        } else {
            mol.atoms[u].chirality
        }
    };

    format_atom(mol, u, emitted_chirality, out);

    // Close rings first (freeing their ring digits for reuse!)
    for &(_, edge_id) in &sorted_closes {
        if let Some(num) = active_ring_nums[edge_id].take() {
            format_ring_num(num, out);
            if usize::from(num) < used_digits.len() {
                used_digits[usize::from(num)] = false;
            }
        }
    }
    // Open rings next (allocating lowest free digit 1..=99)
    for &(_, b_idx, edge_id) in &ring_opens[u] {
        let num = (1_u16..=99)
            .find(|&d| !used_digits[usize::from(d)])
            .unwrap_or(99);
        used_digits[usize::from(num)] = true;
        active_ring_nums[edge_id] = Some(num);
        format_bond(&mol.bonds[b_idx], u, b_idx, &mol.atoms, dir_bonds, out);
        format_ring_num(num, out);
    }

    let children = &tree_children[u];
    for (idx, &(v, b_idx)) in children.iter().enumerate() {
        let is_last = idx + 1 == children.len();
        if !is_last {
            out.push('(');
        }
        format_bond(&mol.bonds[b_idx], u, b_idx, &mol.atoms, dir_bonds, out);
        emit_smiles_node(
            mol,
            v,
            parent,
            tree_children,
            ring_opens,
            ring_closes,
            dir_bonds,
            active_ring_nums,
            used_digits,
            out,
        );
        if !is_last {
            out.push(')');
        }
    }
}

fn format_ring_num(num: u16, out: &mut String) {
    if num >= 10 {
        out.push('%');
    }
    out.push_str(&num.to_string());
}

fn format_bond(
    bond: &Bond,
    from_atom: usize,
    b_idx: usize,
    atoms: &[Atom],
    dir_bonds: &HashMap<usize, BondStereo>,
    out: &mut String,
) {
    if let Some(&dir) = dir_bonds.get(&b_idx)
        && bond.order == BondOrder::Single
    {
        let emit_up = if bond.u == from_atom {
            dir == BondStereo::Up
        } else {
            dir == BondStereo::Down
        };
        out.push(if emit_up { '/' } else { '\\' });
        return;
    }
    match bond.order {
        BondOrder::Single => {
            if atoms[bond.u].is_aromatic && atoms[bond.v].is_aromatic {
                out.push('-');
            }
        }
        BondOrder::Double => out.push('='),
        BondOrder::Triple => out.push('#'),
        BondOrder::Quadruple => out.push('$'),
        BondOrder::Aromatic => {
            if !(atoms[bond.u].is_aromatic && atoms[bond.v].is_aromatic) {
                out.push(':');
            }
        }
    }
}

/// Computes the default implicit hydrogen count an unbracketed organic-subset atom would receive
/// if re-parsed from SMILES (used to preserve neutral radicals like `[CH3]`, `[OH]`, `[pH]`).
fn default_unbracketed_implicit_hs(mol: &Molecule, idx: usize) -> u8 {
    let atom = &mol.atoms[idx];
    if atom.is_aromatic
        && matches!(atom.element, Element::O | Element::S | Element::SE)
        && mol.adj[idx].len() == 2
    {
        return 0;
    }
    if atom.is_aromatic && atom.element == Element::N {
        let aro_bonds = mol.adj[idx]
            .iter()
            .filter(|&&(_, b)| matches!(mol.bonds[b].order, BondOrder::Aromatic))
            .count();
        if aro_bonds >= 2 {
            return 0;
        }
    }
    let valences = atom.element.organic_valences();
    if valences.is_empty() {
        return 0;
    }
    let bond_sum_x2: u16 = mol.adj[idx]
        .iter()
        .map(|&(_, b)| u16::from(mol.bonds[b].order.order_times_two()))
        .sum();
    let explicit_valence = u8::try_from(bond_sum_x2.div_ceil(2)).unwrap_or(u8::MAX);
    valences
        .iter()
        .copied()
        .find(|&v| v >= explicit_valence)
        .map_or(0, |target| target - explicit_valence)
}

fn format_atom(mol: &Molecule, idx: usize, emitted_chirality: Chirality, out: &mut String) {
    let atom = &mol.atoms[idx];
    let can_omit_brackets = atom.element.is_organic_subset()
        && atom.formal_charge == 0
        && atom.isotope.is_none()
        && atom.atom_class.is_none()
        && matches!(emitted_chirality, Chirality::None)
        && atom.implicit_hs == default_unbracketed_implicit_hs(mol, idx);

    if can_omit_brackets {
        if atom.is_aromatic {
            out.push_str(&atom.element.symbol().to_ascii_lowercase());
        } else {
            out.push_str(atom.element.symbol());
        }
        return;
    }

    out.push('[');
    if let Some(iso) = atom.isotope {
        out.push_str(&iso.to_string());
    }
    if atom.is_aromatic {
        out.push_str(&atom.element.symbol().to_ascii_lowercase());
    } else {
        out.push_str(atom.element.symbol());
    }
    match emitted_chirality {
        Chirality::None => {}
        Chirality::Ccw => out.push('@'),
        Chirality::Cw => out.push_str("@@"),
    }
    if atom.implicit_hs == 1 {
        out.push('H');
    } else if atom.implicit_hs > 1 {
        out.push('H');
        out.push_str(&atom.implicit_hs.to_string());
    }
    if atom.formal_charge > 0 {
        out.push('+');
        if atom.formal_charge > 1 {
            out.push_str(&atom.formal_charge.to_string());
        }
    } else if atom.formal_charge < 0 {
        out.push('-');
        if atom.formal_charge < -1 {
            out.push_str(&atom.formal_charge.unsigned_abs().to_string());
        }
    }
    if let Some(cls) = atom.atom_class {
        out.push(':');
        out.push_str(&cls.to_string());
    }
    out.push(']');
}
