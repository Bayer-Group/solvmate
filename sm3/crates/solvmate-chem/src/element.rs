//! Periodic table elements, atomic weights, and standard valences.

/// Chemical element identified by atomic number (Z = 1..=118, plus wildcard `*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Element(u8);

impl Element {
    pub const WILDCARD: Self = Self(0);
    pub const H: Self = Self(1);
    pub const LI: Self = Self(3);
    pub const B: Self = Self(5);
    pub const C: Self = Self(6);
    pub const N: Self = Self(7);
    pub const O: Self = Self(8);
    pub const F: Self = Self(9);
    pub const NA: Self = Self(11);
    pub const MG: Self = Self(12);
    pub const AL: Self = Self(13);
    pub const SI: Self = Self(14);
    pub const P: Self = Self(15);
    pub const S: Self = Self(16);
    pub const CL: Self = Self(17);
    pub const K: Self = Self(19);
    pub const CA: Self = Self(20);
    pub const TI: Self = Self(22);
    pub const FE: Self = Self(26);
    pub const CU: Self = Self(29);
    pub const ZN: Self = Self(30);
    pub const GE: Self = Self(32);
    pub const AS: Self = Self(33);
    pub const SE: Self = Self(34);
    pub const BR: Self = Self(35);
    pub const PD: Self = Self(46);
    pub const AG: Self = Self(47);
    pub const SN: Self = Self(50);
    pub const SB: Self = Self(51);
    pub const TE: Self = Self(52);
    pub const I: Self = Self(53);
    pub const PT: Self = Self(78);
    pub const AU: Self = Self(79);
    pub const HG: Self = Self(80);
    pub const TL: Self = Self(81);
    pub const PB: Self = Self(82);
    pub const BI: Self = Self(83);

    /// Creates an element from its atomic number (`0` = wildcard, `1..=118` = periodic table).
    #[must_use]
    pub const fn from_atomic_number(z: u8) -> Option<Self> {
        if z <= 118 { Some(Self(z)) } else { None }
    }

    /// Returns the atomic number (`0` for wildcard `*`).
    #[must_use]
    pub const fn atomic_number(self) -> u8 {
        self.0
    }

    /// Looks up an element by its exact case-sensitive IUPAC symbol (e.g., `"Cl"`, `"C"`, `"*"`).
    #[must_use]
    pub fn from_symbol(sym: &str) -> Option<Self> {
        if sym == "*" {
            return Some(Self::WILDCARD);
        }
        SYMBOLS
            .iter()
            .position(|&s| s == sym)
            .and_then(|idx| u8::try_from(idx).ok())
            .map(Self)
    }

    /// Looks up an organic-subset element from a lowercase SMILES aromatic symbol (`b, c, n, o, p, s, se, as`).
    #[must_use]
    pub fn from_aromatic_symbol(sym: &str) -> Option<Self> {
        match sym {
            "b" => Some(Self::B),
            "c" => Some(Self::C),
            "n" => Some(Self::N),
            "o" => Some(Self::O),
            "p" => Some(Self::P),
            "s" => Some(Self::S),
            "se" => Some(Self::SE),
            "as" => Some(Self::AS),
            "te" => Some(Self::TE),
            _ => None,
        }
    }

    /// Returns the canonical IUPAC symbol (e.g., `"C"`, `"Cl"`).
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        SYMBOLS[self.0 as usize]
    }

    /// Returns the standard atomic weight in g/mol (IUPAC standard weights).
    #[must_use]
    pub const fn atomic_weight(self) -> f64 {
        WEIGHTS[self.0 as usize]
    }

    /// Returns true if the element belongs to the `OpenSMILES` unbracketed organic subset.
    #[must_use]
    pub const fn is_organic_subset(self) -> bool {
        matches!(
            self,
            Self::B
                | Self::C
                | Self::N
                | Self::O
                | Self::P
                | Self::S
                | Self::F
                | Self::CL
                | Self::BR
                | Self::I
        )
    }

    /// Returns the allowed neutral valences used for `OpenSMILES` implicit-hydrogen calculation.
    #[must_use]
    pub const fn organic_valences(self) -> &'static [u8] {
        match self {
            Self::B => &[3],
            Self::C => &[4],
            Self::N | Self::P => &[3, 5],
            Self::O => &[2],
            Self::S => &[2, 4, 6],
            Self::F | Self::CL | Self::BR | Self::I => &[1],
            _ => &[],
        }
    }

    /// Returns typical valence electrons for neutral main-group atoms (used for hybridization/lone pairs).
    #[must_use]
    pub const fn valence_electrons(self) -> Option<u8> {
        match self {
            Self::H | Self::LI | Self::NA | Self::K => Some(1),
            Self::MG | Self::CA => Some(2),
            Self::B | Self::AL => Some(3),
            Self::C | Self::SI | Self::GE | Self::SN | Self::PB => Some(4),
            Self::N | Self::P | Self::AS | Self::SB | Self::BI => Some(5),
            Self::O | Self::S | Self::SE | Self::TE => Some(6),
            Self::F | Self::CL | Self::BR | Self::I => Some(7),
            _ => None,
        }
    }
}

/// Periodic table symbols indexed by atomic number `0..=118`.
const SYMBOLS: [&str; 119] = [
    "*", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
    "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

/// Standard atomic weights (g/mol) indexed by atomic number `0..=118`.
const WEIGHTS: [f64; 119] = [
    0.0, 1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.180, 22.990,
    24.305, 26.982, 28.085, 30.974, 32.06, 35.45, 39.948, 39.098, 40.078, 44.956, 47.867, 50.942,
    51.996, 54.938, 55.845, 58.933, 58.693, 63.546, 65.38, 69.723, 72.630, 74.922, 78.971, 79.904,
    83.798, 85.468, 87.62, 88.906, 91.224, 92.906, 95.95, 98.0, 101.07, 102.91, 106.42, 107.87,
    112.41, 114.82, 118.71, 121.76, 127.60, 126.90, 131.29, 132.91, 137.33, 138.91, 140.12, 140.91,
    144.24, 145.0, 150.36, 151.96, 157.25, 158.93, 162.50, 164.93, 167.26, 168.93, 173.05, 174.97,
    178.49, 180.95, 183.84, 186.21, 190.23, 192.22, 195.08, 196.97, 200.59, 204.38, 207.2, 208.98,
    209.0, 210.0, 222.0, 223.0, 226.0, 227.0, 232.04, 231.04, 238.03, 237.0, 244.0, 243.0, 247.0,
    247.0, 251.0, 252.0, 257.0, 258.0, 259.0, 266.0, 267.0, 268.0, 269.0, 270.0, 277.0, 278.0,
    281.0, 282.0, 285.0, 286.0, 289.0, 290.0, 293.0, 294.0, 294.0,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbol_roundtrip_common_elements() {
        for z in 0..=118 {
            let elem = Element::from_atomic_number(z);
            assert!(elem.is_some());
            if let Some(el) = elem {
                assert_eq!(Element::from_symbol(el.symbol()), Some(el));
            }
        }
    }

    #[test]
    fn ethanol_weight_components() {
        let ethanol_mw = 2.0 * Element::C.atomic_weight()
            + 6.0 * Element::H.atomic_weight()
            + Element::O.atomic_weight();
        assert!((ethanol_mw - 46.069).abs() < 0.01);
    }
}
