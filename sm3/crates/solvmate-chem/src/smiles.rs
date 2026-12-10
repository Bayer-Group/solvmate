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

#[derive(Debug, Clone, Copy)]
struct RingOpen {
    atom: usize,
    bond: PendingBond,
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
                } else {
                    rings.insert(
                        ring_num,
                        RingOpen {
                            atom: atom_idx,
                            bond: bond_spec,
                        },
                    );
                }
            }
            b'[' => {
                let atom = parse_bracket_atom(bytes, &mut pos)?;
                let new_idx = mol.add_atom(atom);
                if let Some(prev) = current {
                    add_smiles_bond(&mut mol, prev, new_idx, pending, pos)?;
                } else if pending.is_specified() {
                    return Err(SmilesError::new(pos, "leading bond before first atom"));
                }
                pending = PendingBond::empty();
                current = Some(new_idx);
            }
            _ => {
                let atom = parse_organic_atom(bytes, &mut pos)?;
                let new_idx = mol.add_atom(atom);
                if let Some(prev) = current {
                    add_smiles_bond(&mut mol, prev, new_idx, pending, pos)?;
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

    Ok(mol)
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

/// Computes deterministic symmetry-refined atom ranks (Weininger-style partition refinement).
fn canonical_atom_ranks(mol: &Molecule) -> Vec<usize> {
    let n = mol.num_atoms();
    let mut invs: Vec<u64> = (0..n)
        .map(|i| {
            let a = &mol.atoms[i];
            let deg = u64::try_from(mol.degree(i)).unwrap_or(0);
            let z = u64::from(a.element.atomic_number());
            let chg = u64::from(a.formal_charge.wrapping_add(16).cast_unsigned());
            let hs = u64::from(a.implicit_hs);
            let aro = u64::from(a.is_aromatic);
            let ring = u64::from(a.ring_sizes_mask);
            let iso = u64::from(a.isotope.unwrap_or(0));
            (z << 40)
                | (deg << 32)
                | (hs << 24)
                | (chg << 16)
                | (ring << 8)
                | (aro << 4)
                | (iso & 0xF)
        })
        .collect();

    let mut ranks = compress_ranks(&invs);
    for _ in 0..n.min(16) {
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
        invs.clear();
        let new_classes = cur;
        ranks = next_ranks;
        if new_classes == prev_classes || new_classes + 1 == n {
            break;
        }
    }
    ranks
}

fn compress_ranks(invs: &[u64]) -> Vec<usize> {
    let n = invs.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| invs[i]);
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

    // Step 2: Assign ring closure numbers to back-edges.
    let mut ring_opens: Vec<Vec<(u16, usize)>> = vec![Vec::new(); n];
    let mut ring_closes: Vec<Vec<u16>> = vec![Vec::new(); n];
    for (idx, &(anc, desc, b_idx)) in back_edges.iter().enumerate() {
        let num = u16::try_from(idx + 1).unwrap_or(99);
        ring_opens[anc].push((num, b_idx));
        ring_closes[desc].push(num);
    }

    // Step 3: Emit SMILES string along the spanning tree.
    let mut out = String::new();
    emit_smiles_node(
        mol,
        start,
        &tree_children,
        &ring_opens,
        &ring_closes,
        &mut out,
    );
    out
}

fn emit_smiles_node(
    mol: &Molecule,
    u: usize,
    tree_children: &[Vec<(usize, usize)>],
    ring_opens: &[Vec<(u16, usize)>],
    ring_closes: &[Vec<u16>],
    out: &mut String,
) {
    format_atom(mol, u, out);

    for &num in &ring_closes[u] {
        format_ring_num(num, out);
    }
    for &(num, b_idx) in &ring_opens[u] {
        format_bond(&mol.bonds[b_idx], &mol.atoms, out);
        format_ring_num(num, out);
    }

    let children = &tree_children[u];
    for (idx, &(v, b_idx)) in children.iter().enumerate() {
        let is_last = idx + 1 == children.len();
        if !is_last {
            out.push('(');
        }
        format_bond(&mol.bonds[b_idx], &mol.atoms, out);
        emit_smiles_node(mol, v, tree_children, ring_opens, ring_closes, out);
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

fn format_bond(bond: &Bond, atoms: &[Atom], out: &mut String) {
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

fn format_atom(mol: &Molecule, idx: usize, out: &mut String) {
    let atom = &mol.atoms[idx];
    let can_omit_brackets = atom.element.is_organic_subset()
        && atom.formal_charge == 0
        && atom.isotope.is_none()
        && atom.atom_class.is_none()
        && matches!(atom.chirality, Chirality::None)
        && !(atom.is_aromatic && atom.element == Element::N && atom.implicit_hs > 0);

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
    match atom.chirality {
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
