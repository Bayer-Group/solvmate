#![forbid(unsafe_code)]

//! Zero-dependency cheminformatics core for Solvmate 3.0.
//!
//! Provides:
//! - [`element`]: Periodic table, atomic weights, and neutral organic valences
//! - [`mol`]: Molecular graph data structures (`Molecule`, `Atom`, `Bond`)
//! - [`smiles`]: `OpenSMILES` parser and deterministic canonical SMILES writer
//! - [`perceive`]: Rings, Hückel aromaticity, implicit Hs, conjugation, hybridization, E/Z stereo, H-bond donors/acceptors
//! - [`featurize`]: OOV-safe GNN molecular graph featurizer (`MolGraph`)
//! - [`fingerprint`]: Morgan / ECFP4 circular molecular fingerprints and Tanimoto similarity
//! - [`solvent`]: Embedded solvent dictionary, mixture ratio normalization, and Kelvin temperature parser
//! - [`molfile`]: MDL Molfile V2000 parser and writer

pub mod element;
pub mod featurize;
pub mod fingerprint;
pub mod mol;
pub mod molfile;
pub mod perceive;
pub mod smiles;
pub mod solvent;

pub use element::Element;
pub use featurize::{EDGE_FEAT_DIM, MolGraph, NODE_FEAT_DIM, featurize_molecule};
pub use fingerprint::{
    FP_NUM_BITS, FP_WORDS, Fingerprint, ecfp4_fingerprint, morgan_fingerprint, tanimoto_similarity,
};
pub use mol::{Atom, Bond, BondOrder, BondStereo, Chirality, Hybridization, Molecule};
pub use molfile::{MolfileError, parse_molfile_v2000, to_molfile_v2000};
pub use perceive::{kekulize, perceive};
pub use smiles::{SmilesError, parse_smiles, parse_smiles_raw, to_canonical_smiles};
pub use solvent::{
    DEFAULT_TEMP_K, KELVIN_OFFSET, SOLVENT_CATALOG, SolventComponent, SolventInfo,
    SolventParseError, SolventSpec, lookup_solvent, name_for_smiles, parse_solvent_entry,
};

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
