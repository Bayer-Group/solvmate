#![forbid(unsafe_code)]

//! Zero-dependency CLI for Solvmate 3.0 training, evaluation, solvent ranking, and T-curves.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use solvmate_chem::{KELVIN_OFFSET, SolventSpec, parse_smiles, parse_solvent_entry};
use solvmate_nn::{
    AnchorObs, ModelConfig, SolubilityDataset, SolvmateModel, TrainConfig, WeightDtype,
    evaluate_model, train_model, using_accelerate,
};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return ExitCode::SUCCESS;
    };

    let result = match cmd {
        "--version" | "-V" | "version" => {
            println!(
                "solvmate {} (accelerate_amx={})",
                solvmate_chem::version(),
                using_accelerate()
            );
            Ok(())
        }
        "--help" | "-h" | "help" => {
            print_usage();
            Ok(())
        }
        "train" => cmd_train(&args[1..]),
        "eval" => cmd_eval(&args[1..]),
        "rank" => cmd_rank(&args[1..]),
        "t-curve" => cmd_t_curve(&args[1..]),
        other => Err(format!("unknown subcommand '{other}'")),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    let mut data_path = PathBuf::from("public_domain_data/BigSolDBv2.2.csv");
    let mut out_path = PathBuf::from("solvmate3.sm3");
    let mut cfg = TrainConfig::default();
    let mut dtype = WeightDtype::F16;

    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => {
                data_path = PathBuf::from(next_val(args, &mut i, "--data")?);
            }
            "--out" => {
                out_path = PathBuf::from(next_val(args, &mut i, "--out")?);
            }
            "--epochs" => {
                cfg.epochs = parse_val(args, &mut i, "--epochs")?;
            }
            "--hidden" => {
                cfg.model.hidden_dim = parse_val(args, &mut i, "--hidden")?;
            }
            "--layers" => {
                cfg.model.num_layers = parse_val(args, &mut i, "--layers")?;
            }
            "--batch-solutes" => {
                cfg.batch_solutes = parse_val(args, &mut i, "--batch-solutes")?;
            }
            "--lr" => {
                cfg.lr = parse_val(args, &mut i, "--lr")?;
            }
            "--seed" => {
                cfg.seed = parse_val(args, &mut i, "--seed")?;
            }
            "--eval-every" => {
                cfg.eval_every = parse_val(args, &mut i, "--eval-every")?;
            }
            "--f32" => {
                dtype = WeightDtype::F32;
                i += 1;
            }
            flag => return Err(format!("unknown train flag '{flag}'")),
        }
    }

    println!(
        "Loading BigSolDB dataset from {} (accelerate_amx={})...",
        data_path.display(),
        using_accelerate()
    );
    let dataset = SolubilityDataset::load_bigsoldb_csv(&data_path)?;
    println!(
        "Loaded {} observations across {} unique solutes & {} unique solvents (skipped {} rows).",
        dataset.total_observations,
        dataset.solute_graphs.len(),
        dataset.solvent_graphs.len(),
        dataset.skipped_rows
    );

    let split = dataset.split_by_solute(0.8, 0.1, cfg.seed);
    let summary = train_model(&dataset, &split, cfg, |msg| println!("{msg}"));

    let bytes = summary.best_model.to_checkpoint_bytes(dtype);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create dir: {e}"))?;
    }
    fs::write(&out_path, &bytes)
        .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;

    #[allow(clippy::cast_precision_loss)]
    let kb = (bytes.len() as f64) / 1024.0;
    println!(
        "Saved {:?} checkpoint to {} ({kb:.1} KiB, best epoch {}).",
        dtype,
        out_path.display(),
        summary.best_epoch
    );
    Ok(())
}

fn cmd_eval(args: &[String]) -> Result<(), String> {
    let mut data_path = PathBuf::from("public_domain_data/BigSolDBv2.2.csv");
    let mut model_path: Option<PathBuf> = None;
    let mut seed = 42_u64;

    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data_path = PathBuf::from(next_val(args, &mut i, "--data")?),
            "--model" => model_path = Some(PathBuf::from(next_val(args, &mut i, "--model")?)),
            "--seed" => seed = parse_val(args, &mut i, "--seed")?,
            flag => return Err(format!("unknown eval flag '{flag}'")),
        }
    }

    let model_path = model_path.ok_or("missing required flag --model <path>")?;
    let bytes =
        fs::read(&model_path).map_err(|e| format!("failed to read {}: {e}", model_path.display()))?;
    let model = SolvmateModel::from_checkpoint_bytes(&bytes).map_err(|e| e.to_string())?;
    let dataset = SolubilityDataset::load_bigsoldb_csv(&data_path)?;
    let split = dataset.split_by_solute(0.8, 0.1, seed);

    let val_m = evaluate_model(&model, &dataset, &split.val_solutes);
    let test_m = evaluate_model(&model, &dataset, &split.test_solutes);

    println!(
        "VAL  ({} solutes, {} obs): rho={:.3} (med={:.3}, tau={:.3}, abs-only rho={:.3}) | MAE={:.3} RMSE={:.3} R2={:.3}",
        val_m.num_ranked_solutes,
        val_m.num_observations,
        val_m.mean_spearman,
        val_m.median_spearman,
        val_m.mean_kendall,
        val_m.abs_only_spearman,
        val_m.abs_mae,
        val_m.abs_rmse,
        val_m.abs_r2
    );
    println!(
        "TEST ({} solutes, {} obs): rho={:.3} (med={:.3}, tau={:.3}, abs-only rho={:.3}) | MAE={:.3} RMSE={:.3} R2={:.3}",
        test_m.num_ranked_solutes,
        test_m.num_observations,
        test_m.mean_spearman,
        test_m.median_spearman,
        test_m.mean_kendall,
        test_m.abs_only_spearman,
        test_m.abs_mae,
        test_m.abs_rmse,
        test_m.abs_r2
    );
    Ok(())
}

fn cmd_rank(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut solute: Option<String> = None;
    let mut solvents_csv =
        "n-Heptan,Cyclohexan,Toluol,THF,Aceton,Ethylacetat,ACN,2-Propanol,Ethanol,EtOH / Wasser 1:1,Methanol,Wasser,DCM,DMSO,DMF"
            .to_string();
    let mut raw_anchors: Vec<String> = Vec::new();

    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => model_path = Some(PathBuf::from(next_val(args, &mut i, "--model")?)),
            "--solute" => solute = Some(next_val(args, &mut i, "--solute")?),
            "--solvents" => solvents_csv = next_val(args, &mut i, "--solvents")?,
            "--anchor" => raw_anchors.push(next_val(args, &mut i, "--anchor")?),
            flag => return Err(format!("unknown rank flag '{flag}'")),
        }
    }

    let model_path = model_path.ok_or("missing required flag --model <path>")?;
    let solute = solute.ok_or("missing required flag --solute <SMILES>")?;
    let bytes =
        fs::read(&model_path).map_err(|e| format!("failed to read {}: {e}", model_path.display()))?;
    let model = SolvmateModel::from_checkpoint_bytes(&bytes).map_err(|e| e.to_string())?;

    let solu_mol = parse_smiles(&solute).map_err(|e| format!("invalid solute SMILES: {e}"))?;
    let mw = solu_mol.molecular_weight();

    let mut specs: Vec<SolventSpec> = Vec::new();
    for entry in solvents_csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        specs.push(parse_solvent_entry(entry).map_err(|e| e.to_string())?);
    }

    // Parse optional experimental anchors `--anchor "ethanol=-1.2"`
    let mut anchors: Vec<AnchorObs> = Vec::new();
    for raw_anc in &raw_anchors {
        let (solv_str, val_str) = raw_anc
            .rsplit_once('=')
            .ok_or_else(|| format!("anchor must be '<solvent>=<logS>', got '{raw_anc}'"))?;
        let target_spec = parse_solvent_entry(solv_str.trim()).map_err(|e| e.to_string())?;
        let log_s: f64 = val_str
            .trim()
            .parse()
            .map_err(|_| format!("invalid anchor logS value '{val_str}'"))?;
        let idx = specs
            .iter()
            .position(|s| {
                s.components == target_spec.components
                    && (s.temp_k - target_spec.temp_k).abs() < 0.5
            })
            .unwrap_or_else(|| {
                let next = specs.len();
                specs.push(target_spec);
                next
            });
        anchors.push(AnchorObs {
            idx,
            log_s,
            weight: 100.0,
        });
    }

    let mut ranked = model.rank_solvents(&solute, &specs, &anchors)?;
    ranked.sort_by(|a, b| b.log_s.total_cmp(&a.log_s));

    println!("Solute: {solute} (MW = {mw:.2} g/mol)");
    if !anchors.is_empty() {
        println!("Calibrated with {} experimental anchor(s).", anchors.len());
    }
    println!(
        "\n{:<4} {:<24} {:>7} {:>10} {:>12} {:>10}",
        "Rank", "Solvent", "T (°C)", "log S", "mg/mL", "raw abs"
    );
    println!("{}", "-".repeat(72));
    for (pos, row) in ranked.iter().enumerate() {
        let mol_per_l = 10.0_f64.powf(row.log_s);
        let mg_per_ml = mol_per_l * mw;
        println!(
            "{:<4} {:<24} {:>7.1} {:>10.3} {:>12.2} {:>10.3}",
            pos + 1,
            row.raw_input,
            row.temp_k - KELVIN_OFFSET,
            row.log_s,
            mg_per_ml,
            row.abs_log_s
        );
    }
    Ok(())
}

fn cmd_t_curve(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut solute: Option<String> = None;
    let mut solvents_csv = "ethanol,acetone,water".to_string();
    let mut t_start_c = -10_i32;
    let mut t_end_c = 70_i32;
    let mut t_step_c = 10_i32;

    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => model_path = Some(PathBuf::from(next_val(args, &mut i, "--model")?)),
            "--solute" => solute = Some(next_val(args, &mut i, "--solute")?),
            "--solvents" => solvents_csv = next_val(args, &mut i, "--solvents")?,
            "--start" => t_start_c = parse_val(args, &mut i, "--start")?,
            "--end" => t_end_c = parse_val(args, &mut i, "--end")?,
            "--step" => t_step_c = parse_val(args, &mut i, "--step")?,
            flag => return Err(format!("unknown t-curve flag '{flag}'")),
        }
    }
    if t_step_c <= 0 {
        return Err("--step must be > 0".to_string());
    }

    let model_path = model_path.ok_or("missing required flag --model <path>")?;
    let solute = solute.ok_or("missing required flag --solute <SMILES>")?;
    let bytes =
        fs::read(&model_path).map_err(|e| format!("failed to read {}: {e}", model_path.display()))?;
    let model = SolvmateModel::from_checkpoint_bytes(&bytes).map_err(|e| e.to_string())?;

    let mut specs = Vec::new();
    for entry in solvents_csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let base = parse_solvent_entry(entry).map_err(|e| e.to_string())?;
        let mut tc = t_start_c;
        while tc <= t_end_c {
            let mut s = base.clone();
            #[allow(clippy::cast_precision_loss)]
            {
                s.temp_k = (tc as f32) + KELVIN_OFFSET;
            }
            s.raw_input = entry.to_string();
            specs.push(s);
            tc += t_step_c;
        }
    }

    let results = model.rank_solvents(&solute, &specs, &[])?;
    println!("Solvent,Temp_C,LogS_mol_L");
    for row in results {
        println!(
            "{},{:.1},{:.4}",
            row.raw_input,
            row.temp_k - KELVIN_OFFSET,
            row.log_s
        );
    }
    Ok(())
}

fn next_val(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    let Some(val) = args.get(*i + 1) else {
        return Err(format!("missing value for {flag}"));
    };
    *i += 2;
    Ok(val.clone())
}

fn parse_val<T: std::str::FromStr>(args: &[String], i: &mut usize, flag: &str) -> Result<T, String> {
    let raw = next_val(args, i, flag)?;
    raw.parse::<T>()
        .map_err(|_| format!("invalid value '{raw}' for {flag}"))
}

fn print_usage() {
    let def_cfg = ModelConfig::default();
    println!(
        "solvmate {} — zero-dependency pure-Rust solvent recommender",
        solvmate_chem::version()
    );
    println!();
    println!("Usage:");
    println!(
        "  solvmate train   --data <csv> --out <model.sm3> [--epochs 40] [--hidden {}] [--layers {}] [--lr 0.002] [--seed 42] [--f32]",
        def_cfg.hidden_dim, def_cfg.num_layers
    );
    println!("  solvmate eval    --data <csv> --model <model.sm3> [--seed 42]");
    println!("  solvmate rank    --model <model.sm3> --solute <SMILES> [--solvents \"ethanol,water,...\"] [--anchor \"ethanol=-1.2\"]");
    println!("  solvmate t-curve --model <model.sm3> --solute <SMILES> [--solvents \"ethanol,acetone\"] [--start -10] [--end 70] [--step 10]");
    println!("  solvmate version");
}
