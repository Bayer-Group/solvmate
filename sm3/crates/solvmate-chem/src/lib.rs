#![forbid(unsafe_code)]

//! Zero-dependency cheminformatics core for Solvmate 3.0.
//!
//! Planned modules (Phase 1):
//! - `smiles`: `OpenSMILES` parser & canonical SMILES writer
//! - `mol`: Molecular graph, valence, Kekulization, Hückel aromaticity, rings, stereo
//! - `featurize`: Atom/bond graph featurization (shared identically by training and WASM inference)
//! - `molfile`: MDL Molfile V2000 parser & writer
//! - `solvent`: Embedded solvent synonym table, mixture ratio, and temperature parser

/// Crate version reported to CLI and WASM frontends.
#[must_use]
pub const fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_non_empty() {
        assert_ne!(version(), "");
    }
}
