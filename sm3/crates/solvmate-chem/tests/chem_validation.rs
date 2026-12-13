#![allow(clippy::expect_used, clippy::panic)]

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::PathBuf;

use solvmate_chem::{
    BondOrder, BondStereo, DEFAULT_TEMP_K, EDGE_FEAT_DIM, Element, FP_NUM_BITS, Fingerprint,
    Hybridization, NODE_FEAT_DIM, SOLVENT_CATALOG, ecfp4_fingerprint, featurize_molecule,
    morgan_fingerprint, parse_molfile_v2000, parse_smiles, parse_solvent_entry,
    tanimoto_similarity, to_canonical_smiles, to_molfile_v2000,
};

/// Splits the first `max_cols` fields of an RFC 4180 CSV line (handling quoted commas).
fn csv_first_cols(line: &str, max_cols: usize) -> Vec<String> {
    let mut cols = Vec::with_capacity(max_cols);
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else {
            match ch {
                '"' => in_quotes = true,
                ',' => {
                    cols.push(std::mem::take(&mut cur));
                    if cols.len() == max_cols {
                        return cols;
                    }
                }
                '\r' => {}
                _ => cur.push(ch),
            }
        }
    }
    if cols.len() < max_cols {
        cols.push(cur);
    }
    cols
}

#[test]
fn all_bigsoldb_v2_2_smiles_parse_and_featurize() {
    let csv_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../public_domain_data/BigSolDBv2.2.csv");
    let file = File::open(&csv_path)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", csv_path.display()));
    let reader = BufReader::new(file);

    let mut unique_smiles = BTreeSet::new();
    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res.expect("read csv line");
        if line_idx == 0 || line.trim().is_empty() {
            continue;
        }
        let cols = csv_first_cols(&line, 4);
        if let Some(solute) = cols.first().map(|s| s.trim())
            && !solute.is_empty()
            && solute != "-"
        {
            unique_smiles.insert(solute.to_string());
        }
        if let Some(solvent) = cols.get(3).map(|s| s.trim())
            && !solvent.is_empty()
            && solvent != "-"
        {
            unique_smiles.insert(solvent.to_string());
        }
    }

    // BigSolDB v2.2 uses "-" as a placeholder for polymeric solvents (e.g. PEG-400); verify it is rejected.
    assert!(parse_smiles("-").is_err());

    assert!(
        unique_smiles.len() >= 1_700,
        "expected >= 1700 unique BigSolDB v2.2 SMILES, got {}",
        unique_smiles.len()
    );

    let mut failures = Vec::new();
    for smi in &unique_smiles {
        match parse_smiles(smi) {
            Ok(mol) => {
                assert!(mol.num_atoms() > 0, "zero atoms for {smi}");
                let g = featurize_molecule(&mol);
                assert_eq!(g.num_nodes, mol.num_atoms());
                assert_eq!(g.node_dim, NODE_FEAT_DIM);
                assert_eq!(g.edge_dim, EDGE_FEAT_DIM);
                assert_eq!(g.node_features.len(), g.num_nodes * NODE_FEAT_DIM);
                assert_eq!(g.edge_features.len(), g.num_edges() * EDGE_FEAT_DIM);
                assert!(
                    g.node_features.iter().all(|v| v.is_finite()),
                    "non-finite node feature for {smi}"
                );
                assert!(
                    g.edge_features.iter().all(|v| v.is_finite()),
                    "non-finite edge feature for {smi}"
                );

                // Roundtrip canonical SMILES must also parse cleanly with the same atom & bond count.
                let can = to_canonical_smiles(&mol);
                match parse_smiles(&can) {
                    Ok(mol2) => {
                        assert_eq!(
                            mol.num_atoms(),
                            mol2.num_atoms(),
                            "atom count mismatch on roundtrip: {smi} -> {can}"
                        );
                        assert_eq!(
                            mol.num_bonds(),
                            mol2.num_bonds(),
                            "bond count mismatch on roundtrip: {smi} -> {can}"
                        );
                    }
                    Err(err) => failures.push(format!("roundtrip failed for {smi} -> {can}: {err}")),
                }
            }
            Err(err) => failures.push(format!("parse failed for {smi}: {err}")),
        }
    }

    assert!(
        failures.is_empty(),
        "failed on {}/{} BigSolDB v2.2 SMILES:\n{}",
        failures.len(),
        unique_smiles.len(),
        failures.join("\n")
    );
}

#[test]
fn canonical_smiles_invariance_and_aromaticity() {
    let cases = [
        ("CCO", "OCC"),
        ("c1ccccc1", "C1=CC=CC=C1"),
        ("c1ccc2ccccc2c1", "C1=CC=C2C=CC=CC2=C1"),
        ("CC(C)=O", "O=C(C)C"),
        ("c1ccncc1", "C1=CC=NC=C1"),
        ("c1ccoc1", "C1=COC=C1"),
        ("c1ccsc1", "C1=CSC=C1"),
    ];
    for (a, b) in cases {
        let ma = parse_smiles(a).expect("parse a");
        let mb = parse_smiles(b).expect("parse b");
        assert_eq!(
            to_canonical_smiles(&ma),
            to_canonical_smiles(&mb),
            "canonical mismatch for {a} vs {b}"
        );
    }
}

#[test]
fn chemical_perception_edge_cases() {
    // Thiophene: aromatic S must have 0 implicit Hs (not 1 from S valence=4!).
    let thiophene = parse_smiles("c1ccsc1").expect("thiophene");
    let s_idx = thiophene
        .atoms
        .iter()
        .position(|a| a.element == Element::S)
        .expect("sulfur");
    assert!(thiophene.atoms[s_idx].is_aromatic);
    assert_eq!(thiophene.atoms[s_idx].implicit_hs, 0);
    assert!(thiophene.atoms[s_idx].is_in_ring_size(5));
    assert!((thiophene.molecular_weight() - 84.14).abs() < 0.1);

    // Pyridine vs pyrrole: pyridine N is acceptor (0 H), pyrrole [nH] is donor (1 H, not acceptor).
    let pyridine = parse_smiles("c1ccncc1").expect("pyridine");
    let pn = pyridine
        .atoms
        .iter()
        .find(|a| a.element == Element::N)
        .expect("pyridine N");
    assert_eq!(pn.implicit_hs, 0);
    assert!(pn.is_hbond_acceptor);
    assert!(!pn.is_hbond_donor);

    let pyrrole = parse_smiles("c1cc[nH]c1").expect("pyrrole");
    let rn = pyrrole
        .atoms
        .iter()
        .find(|a| a.element == Element::N)
        .expect("pyrrole N");
    assert_eq!(rn.implicit_hs, 1);
    assert!(rn.is_hbond_donor);
    assert!(!rn.is_hbond_acceptor);

    // Amide N (DMF / acetamide) should not be marked H-bond acceptor, whereas O=C is acceptor.
    let acetamide = parse_smiles("CC(=O)N").expect("acetamide");
    let n_atom = acetamide.atoms.iter().find(|a| a.element == Element::N).expect("N");
    let o_atom = acetamide.atoms.iter().find(|a| a.element == Element::O).expect("O");
    assert!(n_atom.is_hbond_donor);
    assert!(!n_atom.is_hbond_acceptor);
    assert_eq!(n_atom.hybridization, Hybridization::Sp2);
    assert!(o_atom.is_hbond_acceptor);

    // E/Z alkene stereochemistry
    let trans_butene = parse_smiles(r"C/C=C/C").expect("trans-2-butene");
    let cis_butene = parse_smiles(r"C/C=C\C").expect("cis-2-butene");
    let trans_db = trans_butene
        .bonds
        .iter()
        .find(|b| b.order == BondOrder::Double)
        .expect("double bond");
    let cis_db = cis_butene
        .bonds
        .iter()
        .find(|b| b.order == BondOrder::Double)
        .expect("double bond");
    assert_eq!(trans_db.stereo, BondStereo::Trans);
    assert_eq!(cis_db.stereo, BondStereo::Cis);

    // Water (0 bonds) and sodium chloride salt (disconnected charged ions) featurize cleanly.
    let water = parse_smiles("O").expect("water");
    assert_eq!(water.atoms[0].implicit_hs, 2);
    assert!((water.molecular_weight() - 18.015).abs() < 0.01);
    let wg = featurize_molecule(&water);
    assert_eq!(wg.num_nodes, 1);
    assert_eq!(wg.num_edges(), 0);

    let nacl = parse_smiles("[Na+].[Cl-]").expect("NaCl");
    assert_eq!(nacl.total_charge(), 0);
    assert_eq!(nacl.connected_components().len(), 2);
    let ng = featurize_molecule(&nacl);
    assert_eq!(ng.num_nodes, 2);
}

#[test]
fn solvent_catalog_all_entries_valid() {
    for entry in SOLVENT_CATALOG {
        let mol = parse_smiles(entry.smiles)
            .unwrap_or_else(|e| panic!("catalog entry '{}' invalid SMILES '{}': {e}", entry.name, entry.smiles));
        assert!(mol.num_atoms() > 0);
        let parsed = parse_solvent_entry(entry.name)
            .unwrap_or_else(|e| panic!("catalog entry '{}' failed self-lookup: {e}", entry.name));
        assert_eq!(parsed.components.len(), 1);
    }
}

#[test]
fn v2_ess_and_all_solvent_presets_parse_cleanly() {
    let ess_and_all = [
        // V2 ESS preset (including German names & mixtures)
        "n-Heptan",
        "Cyclohexan",
        "Diisopropylether",
        "Toluol",
        "Tetrahydrofuran",
        "Aceton",
        "Ethylacetat",
        "ACN",
        "2-Propanol",
        "Ethanol",
        "EtOH / Wasser 1:1",
        "Methanol",
        "Wasser",
        "Dichlormethan",
        "Isopropanol/Wasser 1/1",
        // Representative V2 ALL preset entries
        "2,2-dimethyl-4-methylpentane",
        "di-isopropylether",
        "methyl t-butylether",
        "methylisobutylketone",
        "water : Nonaethyleneglycol 1 : 1",
        "Nonaethylene glycol",
        "methylene chloride",
        "ethanol : water 1 : 1",
        "4-methyl pentan-2-ol",
        "2-methyl pentanol",
        "iso-butanol",
        "butylacetate",
        "1,4-dioxane",
        "t-butyl alcohol",
        "isoamyl alcohol",
        "dimethyl sulfoxide",
        "dimethylformamide",
        // Direct SMILES & ternary mixture
        "CS(C)=O",
        "MeOH : Water = 10 : 1",
        "MeOH : DCM : H2O = 10 : 10 : 1",
        "ethanol/water(70:30)vol",
    ];

    for entry in ess_and_all {
        let spec = parse_solvent_entry(entry)
            .unwrap_or_else(|e| panic!("failed to parse preset solvent '{entry}': {e}"));
        let frac_sum: f32 = spec.components.iter().map(|c| c.fraction).sum();
        assert!(
            (frac_sum - 1.0).abs() < 1e-5,
            "fractions did not sum to 1 for '{entry}': {frac_sum}"
        );
    }
}

#[test]
fn temperature_and_mixture_bug_regressions() {
    // V2 bug regression: 25C and 298.15K MUST map to the exact same canonical Kelvin value!
    let c25 = parse_solvent_entry("ethanol 25C").expect("25C");
    let k298 = parse_solvent_entry("ethanol 298.15K").expect("298.15K");
    let def = parse_solvent_entry("ethanol").expect("default");
    assert!((c25.temp_k - DEFAULT_TEMP_K).abs() < 1e-4);
    assert!((k298.temp_k - DEFAULT_TEMP_K).abs() < 1e-4);
    assert!((def.temp_k - DEFAULT_TEMP_K).abs() < 1e-4);

    let cold = parse_solvent_entry("acetone -20 °C").expect("-20C");
    assert!((cold.temp_c() - (-20.0)).abs() < 1e-4);
    assert!((cold.temp_k - 253.15).abs() < 1e-4);

    // Invalid physical temperature rejected
    assert!(parse_solvent_entry("ethanol -300C").is_err());
    assert!(parse_solvent_entry("ethanol 0K").is_err());

    // V2 bug regression: non-uniform ratios must normalize by SUM (11), not length (2)!
    let mix = parse_solvent_entry("MeOH : Water = 10 : 1 50C").expect("10:1 mix");
    assert_eq!(mix.components.len(), 2);
    assert!((mix.components[0].fraction - (10.0 / 11.0)).abs() < 1e-5);
    assert!((mix.components[1].fraction - (1.0 / 11.0)).abs() < 1e-5);
    assert!((mix.temp_c() - 50.0).abs() < 1e-4);

    // Ternary mixture works cleanly (no max_mix=2 restriction!)
    let tri = parse_solvent_entry("MeOH : DCM : H2O = 10 : 10 : 1").expect("ternary");
    assert_eq!(tri.components.len(), 3);
    assert!((tri.components[0].fraction - (10.0 / 21.0)).abs() < 1e-5);
    assert!((tri.components[2].fraction - (1.0 / 21.0)).abs() < 1e-5);

    // Unrecognized solvent returns an explicit error instead of silently dropping!
    assert!(parse_solvent_entry("unobtanium_solvent").is_err());
    assert!(parse_solvent_entry("MeOH : Water = 1 : 0").is_err());
}

#[test]
fn molfile_v2000_roundtrip_preserves_coords_and_charges() {
    let mut mol = parse_smiles("C[N+](=O)[O-]").expect("nitromethane");
    for (i, a) in mol.atoms.iter_mut().enumerate() {
        a.coords_2d = Some([f64::from(u32::try_from(i).expect("idx")), 1.5]);
    }
    let sdf = to_molfile_v2000(&mol, "nitromethane");
    let parsed = parse_molfile_v2000(&sdf).expect("parse v2000");

    assert_eq!(parsed.num_atoms(), mol.num_atoms());
    assert_eq!(parsed.num_bonds(), mol.num_bonds());
    assert_eq!(parsed.total_charge(), 0);
    assert_eq!(to_canonical_smiles(&parsed), to_canonical_smiles(&mol));
    assert_eq!(parsed.atoms[2].coords_2d, Some([2.0, 1.5]));
}

#[test]
fn molfile_v2000_handles_utf8_v3000_nan_and_trimmed_lines_without_panicking() {
    // Non-ASCII UTF-8 BOM on counts line and multi-byte chars inside atom columns must return Err, never panic.
    let utf8_counts = "title\n  prog\n\n\u{feff}  1  0  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0\nM  END\n";
    assert!(parse_molfile_v2000(utf8_counts).is_err());

    let utf8_atom = "title\n  prog\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 äöü\nM  END\n";
    assert!(parse_molfile_v2000(utf8_atom).is_err());

    // V3000 must be rejected instead of silently returning an empty molecule.
    let v3000 = "title\n  prog\n\n  0  0  0  0  0  0  0  0  0  0999 V3000\nM  END\n";
    assert!(parse_molfile_v2000(v3000).is_err());

    // Non-finite coordinates must be rejected.
    let nan_coords = "title\n  prog\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n       NaN    0.0000    0.0000 C  \nM  END\n";
    assert!(parse_molfile_v2000(nan_coords).is_err());

    // Trimmed 32-char atom line (trailing spaces stripped after "C") should parse cleanly.
    let trimmed = "title\n  prog\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C\nM  END\n";
    let parsed = parse_molfile_v2000(trimmed).expect("trimmed atom line");
    assert_eq!(parsed.num_atoms(), 1);
    assert_eq!(to_canonical_smiles(&parsed), "C");

    // Newlines in writer title must be sanitized so header line count stays intact.
    let mol = parse_smiles("CCO").expect("ethanol");
    let written = to_molfile_v2000(&mol, "line1\nline2");
    assert!(parse_molfile_v2000(&written).is_ok());
}

#[test]
fn sprint2_kekulization_heteroaromatics_biaryls_radicals_and_hybridization() {
    // C1: Kekule pyrrole, aromatic [nH] pyrrole, and explicit-[H] pyrrole must all match!
    let p1 = parse_smiles("C1=CC=CN1").expect("kekule pyrrole");
    let p2 = parse_smiles("c1cc[nH]c1").expect("aromatic pyrrole");
    let p3 = parse_smiles("c1ccn([H])c1").expect("explicit-H aromatic pyrrole");
    let p4 = parse_smiles("C1=CC=CN([H])1").expect("explicit-H kekule pyrrole");
    assert_eq!(to_canonical_smiles(&p1), to_canonical_smiles(&p2));
    assert_eq!(to_canonical_smiles(&p2), to_canonical_smiles(&p3));
    assert_eq!(to_canonical_smiles(&p3), to_canonical_smiles(&p4));
    assert!(to_canonical_smiles(&p1).contains("[nH]"));

    // C1: V2000 roundtrip preserves aromaticity and H counts on 5-membered heteroaromatics
    for (name, smi) in [
        ("pyrrole", "c1cc[nH]c1"),
        ("furan", "c1ccoc1"),
        ("thiophene", "c1ccsc1"),
        ("indole", "c1ccc2[nH]ccc2c1"),
        ("caffeine (PubChem CID 2519, BigSolDB v2.2)", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"),
    ] {
        let orig = parse_smiles(smi).expect(name);
        let sdf = to_molfile_v2000(&orig, name);
        let rt = parse_molfile_v2000(&sdf).expect("v2000 roundtrip");
        assert_eq!(
            to_canonical_smiles(&rt),
            to_canonical_smiles(&orig),
            "V2000 roundtrip broke {name}"
        );
        assert!(
            (rt.molecular_weight() - orig.molecular_weight()).abs() < 1e-4,
            "MW drift on V2000 roundtrip for {name}"
        );
    }

    // H3: Unhyphenated biaryl matches explicit single-bond and Kekule biphenyl
    let b1 = parse_smiles("c1ccccc1c2ccccc2").expect("unhyphenated biphenyl");
    let b2 = parse_smiles("c1ccccc1-c2ccccc2").expect("hyphenated biphenyl");
    let b3 = parse_smiles("C1=CC=CC=C1C2=CC=CC=C2").expect("kekule biphenyl");
    assert_eq!(to_canonical_smiles(&b1), to_canonical_smiles(&b2));
    assert_eq!(to_canonical_smiles(&b2), to_canonical_smiles(&b3));

    // C4: Neutral radicals preserve bracketed H counts on canonicalization
    assert_eq!(to_canonical_smiles(&parse_smiles("[CH3]").expect("methyl radical")), "[CH3]");
    assert_eq!(to_canonical_smiles(&parse_smiles("[OH]").expect("hydroxyl radical")), "[OH]");

    // H2: Sulfone & sulfoxide S hybridization must be Sp3 (not Sp / Sp2)
    let sulfolane = parse_smiles("O=S1(=O)CCCC1").expect("sulfolane");
    let s_atom = sulfolane.atoms.iter().find(|a| a.element == Element::S).expect("S");
    assert_eq!(s_atom.hybridization, Hybridization::Sp3);

    let dmso = parse_smiles("CS(C)=O").expect("dmso");
    let dmso_s = dmso.atoms.iter().find(|a| a.element == Element::S).expect("S");
    assert_eq!(dmso_s.hybridization, Hybridization::Sp3);

    // H4: Isotope mod-16 collision fixed (`[16O]`)
    assert_eq!(
        to_canonical_smiles(&parse_smiles("[16O]CCO").expect("iso1")),
        to_canonical_smiles(&parse_smiles("OCC[16O]").expect("iso2"))
    );
}

#[test]
fn sprint2_chirality_and_ez_stereo_permutation_invariance() {
    // C2: Four equivalent representations of the exact same enantiomer must canonicalize identically
    // AND produce bit-for-bit identical chirality node features!
    let e1 = parse_smiles("F[C@H](Cl)Br").expect("e1");
    let e2 = parse_smiles("Cl[C@@H](F)Br").expect("e2");
    let e3 = parse_smiles("[C@@H](F)(Cl)Br").expect("e3");
    let e4 = parse_smiles("[C@](F)(Cl)(Br)[H]").expect("e4");
    let opp = parse_smiles("F[C@@H](Cl)Br").expect("opposite enantiomer");

    let c1 = to_canonical_smiles(&e1);
    assert_eq!(c1, to_canonical_smiles(&e2));
    assert_eq!(c1, to_canonical_smiles(&e3));
    assert_eq!(c1, to_canonical_smiles(&e4));
    assert_ne!(c1, to_canonical_smiles(&opp));

    let g1 = featurize_molecule(&e1);
    let g2 = featurize_molecule(&e2);
    // Find carbon atom in each and compare chirality feature slice [59..61]
    let c_idx1 = e1.atoms.iter().position(|a| a.element == Element::C).expect("C1");
    let c_idx2 = e2.atoms.iter().position(|a| a.element == Element::C).expect("C2");
    assert_eq!(
        &g1.node_features[c_idx1 * NODE_FEAT_DIM + 59..c_idx1 * NODE_FEAT_DIM + 61],
        &g2.node_features[c_idx2 * NODE_FEAT_DIM + 59..c_idx2 * NODE_FEAT_DIM + 61]
    );

    // H1: E/Z stereochemistry preserved in canonical SMILES & permutation invariant!
    // Fumaric acid (trans, PubChem CID 444972, BigSolDB v2.2) vs Maleic acid (cis, PubChem CID 444266, BigSolDB v2.2)
    let fumaric = parse_smiles(r"O=C(O)/C=C/C(=O)O").expect("fumaric");
    let maleic = parse_smiles(r"O=C(O)/C=C\C(=O)O").expect("maleic");
    assert_ne!(to_canonical_smiles(&fumaric), to_canonical_smiles(&maleic));

    let z1 = parse_smiles(r"F/C(Cl)=C/C").expect("z1");
    let z2 = parse_smiles(r"Cl\C(F)=C/C").expect("z2");
    assert_eq!(to_canonical_smiles(&z1), to_canonical_smiles(&z2));

    // Explicit [H] E/Z preserved after hydrogen removal
    let exp_h_trans = parse_smiles(r"[H]/C(C)=C(/[H])C").expect("exp_h_trans");
    let plain_trans = parse_smiles(r"C/C=C/C").expect("plain_trans");
    assert_eq!(to_canonical_smiles(&exp_h_trans), to_canonical_smiles(&plain_trans));
}

#[test]
fn sprint2_solvent_catalog_and_mixture_parser_fixes() {
    // H5: Adipates must have 4 CH2 carbons (CCCC), not 5 (pimelate)
    let dm_ad = parse_solvent_entry("dimethyl adipate").expect("dimethyl adipate");
    assert_eq!(
        dm_ad.components[0].smiles,
        to_canonical_smiles(&parse_smiles("COC(=O)CCCC(=O)OC").expect("adipate"))
    );

    // H6: SMILES mixtures with parens/`=`, catalog aliases with parens, ratio units, lowercase T
    let dmso_mix = parse_solvent_entry("CS(C)=O / O 1:1").expect("dmso/water SMILES mix");
    assert_eq!(dmso_mix.components.len(), 2);

    let diglyme_mix =
        parse_solvent_entry("bis(2-methoxyethyl)ether / water 1:1").expect("diglyme/water mix");
    assert_eq!(diglyme_mix.components.len(), 2);

    let vv = parse_solvent_entry("ethanol/water 70:30 v/v").expect("v/v");
    assert!((vv.components[0].fraction - 0.7).abs() < 1e-4);

    let pct = parse_solvent_entry("ethanol/water 70%/30%").expect("percent");
    assert!((pct.components[0].fraction - 0.7).abs() < 1e-4);

    let lower_t = parse_solvent_entry("ethanol (50c)").expect("lowercase parenthesized T");
    assert!((lower_t.temp_c() - 50.0).abs() < 1e-4);

    let colon_smi = parse_solvent_entry("c1:c:c:c:c:c:1").expect("colon aromatic smiles");
    assert_eq!(colon_smi.components.len(), 1);
}

#[test]
fn ecfp4_invariance_and_tanimoto_properties() {
    // 1. Permutation & Kekule/aromatic invariance: equivalent SMILES must produce identical bitsets.
    let equivalent_pairs = [
        ("c1ccccc1", "C1=CC=CC=C1"),
        ("CCO", "OCC"),
        ("CC(=O)Oc1ccccc1C(=O)O", "O=C(O)c1ccccc1OC(=O)C"),
        ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"),
        ("CC(=O)Nc1ccc(O)cc1", "Oc1ccc(NC(C)=O)cc1"),
        ("c1cc2ccc3cccc4ccc(c1)c2c34", "c1cc2ccc3cccc4ccc(c1)c2c43"),
    ];
    for (a, b) in equivalent_pairs {
        let ma = parse_smiles(a).expect("parse a");
        let mb = parse_smiles(b).expect("parse b");
        assert_eq!(
            to_canonical_smiles(&ma),
            to_canonical_smiles(&mb),
            "canonical SMILES mismatch for equivalent SMILES {a} vs {b}"
        );
        let fa = ecfp4_fingerprint(&ma);
        let fb = ecfp4_fingerprint(&mb);
        assert_eq!(fa, fb, "ECFP4 mismatch for equivalent SMILES {a} vs {b}");
        assert!((tanimoto_similarity(&fa, &fb) - 1.0).abs() < 1e-12);
        assert!(fa.popcount() > 0 && (fa.popcount() as usize) <= FP_NUM_BITS);
    }

    // 2. Empty fingerprint edge case matches RDKit convention (0.0).
    let empty = Fingerprint::empty();
    assert_eq!(empty.popcount(), 0);
    assert!((tanimoto_similarity(&empty, &empty) - 0.0).abs() < 1e-12);

    // 3. Symmetry & chemical similarity ordering.
    let aspirin = ecfp4_fingerprint(&parse_smiles("CC(=O)Oc1ccccc1C(=O)O").expect("aspirin"));
    let salicylic = ecfp4_fingerprint(&parse_smiles("O=C(O)c1ccccc1O").expect("salicylic"));
    let ibuprofen = ecfp4_fingerprint(&parse_smiles("CC(C)Cc1ccc(cc1)C(C)C(=O)O").expect("ibuprofen"));
    let heptane = ecfp4_fingerprint(&parse_smiles("CCCCCCC").expect("heptane"));

    let sim_asp_sal = tanimoto_similarity(&aspirin, &salicylic);
    let sim_sal_asp = tanimoto_similarity(&salicylic, &aspirin);
    let sim_asp_hep = tanimoto_similarity(&aspirin, &heptane);
    let sim_asp_ibu = tanimoto_similarity(&aspirin, &ibuprofen);

    assert!((sim_asp_sal - sim_sal_asp).abs() < 1e-12, "symmetry violated");
    assert!(
        sim_asp_sal > sim_asp_ibu && sim_asp_ibu > sim_asp_hep,
        "expected sim(aspirin, salicylic)={sim_asp_sal:.3} > sim(aspirin, ibuprofen)={sim_asp_ibu:.3} > sim(aspirin, heptane)={sim_asp_hep:.3}"
    );
    assert!(
        (0.0..=1.0).contains(&sim_asp_sal) && (0.0..=1.0).contains(&sim_asp_hep),
        "tanimoto out of [0, 1]"
    );

    // 4. Radius monotonicity: ECFP4 (r=2) sets at least as many bits as ECFP2 (r=1) and ECFP0 (r=0).
    let caf = parse_smiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C").expect("caffeine");
    let fp0 = morgan_fingerprint(&caf, 0);
    let fp1 = morgan_fingerprint(&caf, 1);
    let fp2 = ecfp4_fingerprint(&caf);
    assert!(fp0.popcount() < fp1.popcount() && fp1.popcount() < fp2.popcount());
}
