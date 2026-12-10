//! Pure-Rust MDL Molfile V2000 parser and writer (preserving 2D coordinates for the sketcher).

use std::fmt::{self, Write as _};

use crate::element::Element;
use crate::mol::{Atom, Bond, BondOrder, BondStereo, Molecule};
use crate::perceive::{kekulize, perceive};

/// Error returned when parsing a V2000 Molfile fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MolfileError {
    pub line: usize,
    pub message: String,
}

impl MolfileError {
    fn new(line: usize, msg: impl Into<String>) -> Self {
        Self {
            line,
            message: msg.into(),
        }
    }
}

impl fmt::Display for MolfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Molfile V2000 error on line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for MolfileError {}

/// Parses an MDL Molfile V2000 string into a perceived [`Molecule`] (preserving 2D coordinates).
///
/// # Errors
///
/// Returns [`MolfileError`] if the header, counts line, atom block, or bond block is malformed.
#[allow(clippy::too_many_lines)]
pub fn parse_molfile_v2000(input: &str) -> Result<Molecule, MolfileError> {
    let lines: Vec<&str> = input.lines().collect();
    if lines.len() < 4 {
        return Err(MolfileError::new(
            lines.len(),
            "Molfile must contain at least 4 header/counts lines",
        ));
    }

    // Line 4 (index 3) is the counts line: aaabbblllfffcccsssxxxrrrpppiiimmmvvvvvv
    let counts = lines[3];
    if counts.contains("V3000") {
        return Err(MolfileError::new(
            4,
            "Molfile V3000 is not supported (expected V2000)",
        ));
    }
    let num_atoms_str =
        slice_cols(counts, 0, 3).ok_or_else(|| MolfileError::new(4, "counts line is too short"))?;
    let num_bonds_str =
        slice_cols(counts, 3, 6).ok_or_else(|| MolfileError::new(4, "counts line is too short"))?;
    let num_atoms: usize = num_atoms_str
        .trim()
        .parse()
        .map_err(|_| MolfileError::new(4, "invalid atom count"))?;
    let num_bonds: usize = num_bonds_str
        .trim()
        .parse()
        .map_err(|_| MolfileError::new(4, "invalid bond count"))?;

    if lines.len() < 4 + num_atoms + num_bonds {
        return Err(MolfileError::new(
            lines.len(),
            "Molfile ended before atom/bond blocks completed",
        ));
    }

    let mut mol = Molecule::new();

    // Atom block: lines 4 .. 4 + num_atoms
    for i in 0..num_atoms {
        let line_no = 5 + i;
        let line = lines[4 + i];
        let x_str = slice_cols(line, 0, 10)
            .ok_or_else(|| MolfileError::new(line_no, "atom line is too short"))?;
        let y_str = slice_cols(line, 10, 20)
            .ok_or_else(|| MolfileError::new(line_no, "atom line is too short"))?;
        let sym_str = slice_cols_clamped(line, 31, 34)
            .ok_or_else(|| MolfileError::new(line_no, "atom line is too short"))?;
        let x: f64 = x_str
            .trim()
            .parse()
            .map_err(|_| MolfileError::new(line_no, "invalid atom x coordinate"))?;
        let y: f64 = y_str
            .trim()
            .parse()
            .map_err(|_| MolfileError::new(line_no, "invalid atom y coordinate"))?;
        if !x.is_finite() || !y.is_finite() {
            return Err(MolfileError::new(
                line_no,
                "atom coordinates must be finite numbers",
            ));
        }
        let sym = sym_str.trim();
        let element = Element::from_symbol(sym)
            .ok_or_else(|| MolfileError::new(line_no, format!("unknown element '{sym}'")))?;

        let mut atom = Atom::new(element);
        atom.coords_2d = Some([x, y]);

        // Legacy V2000 charge code at columns 37..39 (0-indexed 36..39)
        if let Some(chg_str) = slice_cols(line, 36, 39)
            && let Ok(chg_code) = chg_str.trim().parse::<u8>()
        {
            atom.formal_charge = match chg_code {
                1 => 3,
                2 => 2,
                3 => 1,
                5 => -1,
                6 => -2,
                7 => -3,
                _ => 0,
            };
        }
        mol.add_atom(atom);
    }

    // Bond block: lines 4 + num_atoms .. 4 + num_atoms + num_bonds
    for i in 0..num_bonds {
        let line_no = 5 + num_atoms + i;
        let line = lines[4 + num_atoms + i];
        let a1_str = slice_cols(line, 0, 3)
            .ok_or_else(|| MolfileError::new(line_no, "bond line is too short"))?;
        let a2_str = slice_cols(line, 3, 6)
            .ok_or_else(|| MolfileError::new(line_no, "bond line is too short"))?;
        let btype_str = slice_cols(line, 6, 9)
            .ok_or_else(|| MolfileError::new(line_no, "bond line is too short"))?;
        let a1: usize = a1_str
            .trim()
            .parse()
            .map_err(|_| MolfileError::new(line_no, "invalid bond first atom index"))?;
        let a2: usize = a2_str
            .trim()
            .parse()
            .map_err(|_| MolfileError::new(line_no, "invalid bond second atom index"))?;
        let btype: u8 = btype_str
            .trim()
            .parse()
            .map_err(|_| MolfileError::new(line_no, "invalid bond type"))?;

        if a1 == 0 || a2 == 0 || a1 > num_atoms || a2 > num_atoms {
            return Err(MolfileError::new(line_no, "bond atom index out of range"));
        }
        if a1 == a2 {
            return Err(MolfileError::new(line_no, "self-loop bond is not allowed"));
        }
        let order = match btype {
            1 => BondOrder::Single,
            2 => BondOrder::Double,
            3 => BondOrder::Triple,
            4 => BondOrder::Aromatic,
            _ => {
                return Err(MolfileError::new(
                    line_no,
                    format!("unsupported bond type {btype}"),
                ));
            }
        };

        let mut bond = Bond::new(a1 - 1, a2 - 1, order);
        if let Some(stereo_str) = slice_cols(line, 9, 12)
            && let Ok(stereo_code) = stereo_str.trim().parse::<u8>()
        {
            bond.stereo = match stereo_code {
                1 => BondStereo::Wedge,
                6 => BondStereo::Hash,
                _ => BondStereo::None,
            };
        }
        mol.add_bond(bond);
    }

    // Properties block (`M  CHG`, `M  ISO`, `M  END`)
    let mut cleared_legacy_charges = false;
    for line in &lines[4 + num_atoms + num_bonds..] {
        if line.starts_with("M  END") {
            break;
        }
        if let Some(rest) = line.strip_prefix("M  CHG") {
            if !cleared_legacy_charges {
                for a in &mut mol.atoms {
                    a.formal_charge = 0;
                }
                cleared_legacy_charges = true;
            }
            let Ok(nums) = rest
                .split_whitespace()
                .map(str::parse::<i32>)
                .collect::<Result<Vec<_>, _>>()
            else {
                continue;
            };
            let declared = usize::try_from(nums.first().copied().unwrap_or(0)).unwrap_or(0);
            for pair in nums
                .get(1..)
                .unwrap_or(&[])
                .as_chunks::<2>()
                .0
                .iter()
                .take(declared)
            {
                if let (Ok(idx), Ok(chg)) = (usize::try_from(pair[0]), i8::try_from(pair[1]))
                    && idx >= 1
                    && idx <= mol.atoms.len()
                {
                    mol.atoms[idx - 1].formal_charge = chg;
                }
            }
        } else if let Some(rest) = line.strip_prefix("M  ISO") {
            let Ok(nums) = rest
                .split_whitespace()
                .map(str::parse::<u16>)
                .collect::<Result<Vec<_>, _>>()
            else {
                continue;
            };
            let declared = usize::from(nums.first().copied().unwrap_or(0));
            for pair in nums
                .get(1..)
                .unwrap_or(&[])
                .as_chunks::<2>()
                .0
                .iter()
                .take(declared)
            {
                let idx = usize::from(pair[0]);
                if idx >= 1 && idx <= mol.atoms.len() {
                    mol.atoms[idx - 1].isotope = if pair[1] == 0 { None } else { Some(pair[1]) };
                }
            }
        }
    }

    let mut clean = mol.remove_explicit_hydrogens();
    perceive(&mut clean);
    Ok(clean)
}

/// Serializes a [`Molecule`] to an MDL Molfile V2000 string.
#[must_use]
pub fn to_molfile_v2000(mol: &Molecule, title: &str) -> String {
    let clean_title: String = title
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    let mut out = String::new();
    let _ = writeln!(out, "{clean_title}");
    let _ = writeln!(out, "  Solvmate 3.0");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "{:>3}{:>3}  0  0  0  0  0  0  0  0999 V2000",
        mol.num_atoms(),
        mol.num_bonds()
    );

    let mut charges: Vec<(usize, i8)> = Vec::new();
    let mut isotopes: Vec<(usize, u16)> = Vec::new();

    for (idx, atom) in mol.atoms.iter().enumerate() {
        let [x, y] = atom.coords_2d.unwrap_or([0.0, 0.0]);
        let _ = writeln!(
            out,
            "{x:>10.4}{y:>10.4}{z:>10.4} {sym:<3} 0  0  0  0  0  0  0  0  0  0  0  0",
            z = 0.0_f64,
            sym = atom.element.symbol()
        );
        if atom.formal_charge != 0 {
            charges.push((idx + 1, atom.formal_charge));
        }
        if let Some(iso) = atom.isotope {
            isotopes.push((idx + 1, iso));
        }
    }

    let kekule_orders = kekulize(mol);
    for (b_idx, bond) in mol.bonds.iter().enumerate() {
        let order = kekule_orders
            .as_ref()
            .map_or(bond.order, |orders| orders[b_idx]);
        let btype: u8 = match order {
            BondOrder::Single => 1,
            BondOrder::Double => 2,
            BondOrder::Triple | BondOrder::Quadruple => 3,
            BondOrder::Aromatic => 4,
        };
        let stereo: u8 = match bond.stereo {
            BondStereo::Wedge => 1,
            BondStereo::Hash => 6,
            _ => 0,
        };
        let _ = writeln!(
            out,
            "{:>3}{:>3}{:>3}{:>3}  0  0  0",
            bond.u + 1,
            bond.v + 1,
            btype,
            stereo
        );
    }

    for chunk in charges.chunks(8) {
        let _ = write!(out, "M  CHG{:>3}", chunk.len());
        for &(idx, chg) in chunk {
            let _ = write!(out, " {idx:>3} {chg:>3}");
        }
        out.push('\n');
    }
    for chunk in isotopes.chunks(8) {
        let _ = write!(out, "M  ISO{:>3}", chunk.len());
        for &(idx, iso) in chunk {
            let _ = write!(out, " {idx:>3} {iso:>3}");
        }
        out.push('\n');
    }

    out.push_str("M  END\n");
    out
}

/// Safely extracts character columns `[start..end)` from a line without panicking on UTF-8 boundaries.
fn slice_cols(line: &str, start: usize, end: usize) -> Option<&str> {
    let mut start_byte = None;
    let mut end_byte = None;
    for (ci, (bi, _)) in line.char_indices().enumerate() {
        if ci == start {
            start_byte = Some(bi);
        }
        if ci == end {
            end_byte = Some(bi);
            break;
        }
    }
    if start_byte.is_none() && start == line.chars().count() {
        start_byte = Some(line.len());
    }
    if end_byte.is_none() && end == line.chars().count() {
        end_byte = Some(line.len());
    }
    let s = start_byte?;
    let e = end_byte?;
    line.get(s..e)
}

/// Safely extracts character columns `[start..min(end, char_len))`, requiring at least 1 character.
fn slice_cols_clamped(line: &str, start: usize, end: usize) -> Option<&str> {
    let mut start_byte = None;
    let mut end_byte = line.len();
    for (ci, (bi, _)) in line.char_indices().enumerate() {
        if ci == start {
            start_byte = Some(bi);
        }
        if ci == end {
            end_byte = bi;
            break;
        }
    }
    let s = start_byte?;
    if s >= end_byte {
        return None;
    }
    line.get(s..end_byte)
}
