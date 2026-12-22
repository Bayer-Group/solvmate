#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

//! Split reproducibility: `source_row` bookkeeping and leakage-group integrity.

use std::collections::HashSet;
use std::fs;

use solvmate_nn::SolubilityDataset;

/// Minimal BigSolDB-shaped CSV (only columns 0, 1, 3, 6 and 10 are read).
const CSV: &str = "\
SMILES_Solute,Temperature_K,Solvent,SMILES_Solvent,x,y,LogS(mol/L),z,Compound_Name,CAS,PubChem_CID
CC(N)C(=O)O,298.15,ethanol,CCO,,,-1.0,,alanine,,1
C[C@H](N)C(=O)O,298.15,ethanol,CCO,,,-1.1,,L-alanine,,2
C[C@@H](N)C(=O)O,298.15,water,O,,,-0.2,,D-alanine,,3
CC(=O)Oc1ccccc1C(=O)O,298.15,ethanol,CCO,,,-0.3,,aspirin,,4
CC(=O)Oc1ccccc1C(=O)O,310.15,ethanol,CCO,,,-0.1,,aspirin,,4
CC(=O)Oc1ccccc1C(=O)O.[Na+],298.15,water,O,,,0.5,,aspirin sodium,,5
c1ccccc1O,298.15,ethanol,CCO,,,0.8,,phenol,,6
c1ccccc1O,298.15,-,-,,,0.1,,skipped row,,6
Oc1ccccc1,305.15,water,O,,,-0.5,,phenol again,,6
c1ccc2ccccc2c1,298.15,toluene,Cc1ccccc1,,,-0.9,,naphthalene,,7
CCCCCCCCO,298.15,water,O,,,-2.4,,octanol,,8
";

fn load() -> SolubilityDataset {
    let path = std::env::temp_dir().join(format!("solvmate_split_test_{}.csv", std::process::id()));
    fs::write(&path, CSV).expect("write temp csv");
    let ds = SolubilityDataset::load_bigsoldb_csv(&path).expect("load csv");
    let _ = fs::remove_file(&path);
    ds
}

#[test]
fn source_rows_point_back_to_the_csv() {
    let ds = load();
    let data_rows: Vec<&str> = CSV.lines().skip(1).collect();
    let mut seen = HashSet::new();
    for obs in ds.by_solute.iter().flatten() {
        let cols: Vec<&str> = data_rows[obs.source_row].split(',').collect();
        let log_s: f32 = cols[6].parse().unwrap();
        assert!((log_s - obs.log_s).abs() < 1e-6, "row {} mismatch", obs.source_row);
        assert!(seen.insert(obs.source_row), "row {} used twice", obs.source_row);
    }
    assert_eq!(ds.skipped_rows, 1);
    assert!(!seen.contains(&7), "the row with SMILES '-' must be skipped");
    assert_eq!(seen.len(), data_rows.len() - 1);
}

#[test]
fn leakage_groups_merge_salts_and_stereoisomers() {
    let ds = load();
    let groups = ds.leakage_groups();
    // Every solute appears in exactly one group.
    let mut all: Vec<usize> = groups.iter().flatten().copied().collect();
    all.sort_unstable();
    assert_eq!(all, (0..ds.solute_smiles.len()).collect::<Vec<_>>());

    // Identify solutes by the CSV data row they came from.
    let solute_of_row = |row: usize| {
        ds.by_solute
            .iter()
            .flatten()
            .find(|o| o.source_row == row)
            .map_or_else(|| panic!("row {row} not loaded"), |o| o.solute_id)
    };
    let group_of_row = |row: usize| {
        let sid = solute_of_row(row);
        groups.iter().position(|g| g.contains(&sid)).unwrap()
    };
    // Rows 0-2: racemic, L- and D-alanine are three distinct solutes in one group.
    let alanines: HashSet<usize> = [0, 1, 2].into_iter().map(solute_of_row).collect();
    assert_eq!(alanines.len(), 3);
    assert_eq!(group_of_row(0), group_of_row(1));
    assert_eq!(group_of_row(0), group_of_row(2));
    // Rows 3 and 5: aspirin and its sodium salt share a group.
    assert_ne!(solute_of_row(3), solute_of_row(5));
    assert_eq!(group_of_row(3), group_of_row(5));
    // Rows 6 and 8: two spellings of phenol are canonicalised to the same solute.
    assert_eq!(solute_of_row(6), solute_of_row(8));
    // Unrelated compounds stay apart.
    assert_ne!(group_of_row(9), group_of_row(10));
}

#[test]
fn splits_never_separate_a_leakage_group_and_are_deterministic() {
    let ds = load();
    let groups = ds.leakage_groups();
    for seed in [1_u64, 42, 43, 44, 1234] {
        let s = ds.split_by_solute(0.6, 0.2, seed);
        let label = |sid: usize| {
            if s.train_solutes.contains(&sid) {
                0
            } else if s.val_solutes.contains(&sid) {
                1
            } else {
                assert!(s.test_solutes.contains(&sid), "solute {sid} unassigned");
                2
            }
        };
        for g in &groups {
            let first = label(g[0]);
            assert!(g.iter().all(|&sid| label(sid) == first), "seed {seed}: group split apart");
        }
        let again = ds.split_by_solute(0.6, 0.2, seed);
        assert_eq!(s.train_solutes, again.train_solutes);
        assert_eq!(s.val_solutes, again.val_solutes);
        assert_eq!(s.test_solutes, again.test_solutes);
    }
}
