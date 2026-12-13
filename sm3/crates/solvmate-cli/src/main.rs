#![forbid(unsafe_code)]

//! Zero-dependency CLI for Solvmate 3.0 training, evaluation, solvent ranking, and T-curves.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use solvmate_chem::{KELVIN_OFFSET, SolventSpec, parse_smiles, parse_solvent_entry};
use solvmate_nn::{
    AnchorObs, ExternalDataset, ModelConfig, SimAggregation, SimilarityBinReport,
    SolubilityDataset, SolvmateModel, TempHead, TrainConfig, TrainExclusionIndex, WeightDtype,
    evaluate_external, evaluate_model, train_model, using_accelerate,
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
        "validate-ext" => cmd_validate_ext(&args[1..]),
        "ablation" => cmd_ablation(&args[1..]),
        "ablation-temp" => cmd_ablation_temp(&args[1..]),
        "rank" => cmd_rank(&args[1..]),
        "t-curve" => cmd_t_curve(&args[1..]),
        "export-splits" => cmd_export_splits(&args[1..]),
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
            "--abs-weight" => {
                cfg.abs_loss_weight = parse_val(args, &mut i, "--abs-weight")?;
            }
            "--pair-weight" => {
                cfg.pair_loss_weight = parse_val(args, &mut i, "--pair-weight")?;
            }
            "--temp-head" => {
                let raw = next_val(args, &mut i, "--temp-head")?;
                cfg.model.temp_head = parse_temp_head(&raw)?;
            }
            "--f32" => {
                dtype = WeightDtype::F32;
                i += 1;
            }
            flag => return Err(format!("unknown train flag '{flag}'")),
        }
    }

    if cfg.batch_solutes == 0 {
        return Err("--batch-solutes must be > 0".to_string());
    }
    if cfg.model.hidden_dim == 0 || cfg.model.num_layers == 0 {
        return Err("--hidden and --layers must be > 0".to_string());
    }
    if !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        return Err("--lr must be a finite positive number".to_string());
    }
    if !cfg.abs_loss_weight.is_finite()
        || !cfg.pair_loss_weight.is_finite()
        || cfg.abs_loss_weight < 0.0
        || cfg.pair_loss_weight < 0.0
    {
        return Err("--abs-weight and --pair-weight must be finite non-negative numbers".to_string());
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
        "Model: hidden={}, layers={}, temp_head={}",
        model.config.hidden_dim,
        model.config.num_layers,
        model.config.temp_head.as_str()
    );
    println!(
        "VAL  ({} solutes, {} obs): rho={:.3} (cs={:.3}, tau={:.3}) | MAE={:.3} R2={:.3} | dT_MAE={:.3} dH_MAE={:.1} kJ/mol dH_r={:.3} within_dH_rho={:.3}",
        val_m.num_ranked_solutes,
        val_m.num_observations,
        val_m.mean_spearman,
        val_m.cross_solvent_spearman,
        val_m.mean_kendall,
        val_m.abs_mae,
        val_m.abs_r2,
        val_m.temp_delta_mae,
        val_m.dh_sol_mae_kj,
        val_m.dh_sol_pearson_r,
        val_m.within_solute_dh_spearman
    );
    println!(
        "TEST ({} solutes, {} obs): rho={:.3} (cs={:.3}, tau={:.3}) | MAE={:.3} R2={:.3} | dT_MAE={:.3} dH_MAE={:.1} kJ/mol dH_r={:.3} within_dH_rho={:.3}",
        test_m.num_ranked_solutes,
        test_m.num_observations,
        test_m.mean_spearman,
        test_m.cross_solvent_spearman,
        test_m.mean_kendall,
        test_m.abs_mae,
        test_m.abs_r2,
        test_m.temp_delta_mae,
        test_m.dh_sol_mae_kj,
        test_m.dh_sol_pearson_r,
        test_m.within_solute_dh_spearman
    );
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn cmd_ablation(args: &[String]) -> Result<(), String> {
    let mut data_path = PathBuf::from("public_domain_data/BigSolDBv2.2.csv");
    let mut epochs = 40_usize;
    let mut hidden_dim = 96_usize;
    let mut num_layers = 3_usize;
    let mut temp_head = ModelConfig::default().temp_head;
    let mut seeds_csv = "42,43,44".to_string();
    let mut csv_out: Option<PathBuf> = None;

    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data_path = PathBuf::from(next_val(args, &mut i, "--data")?),
            "--epochs" => epochs = parse_val(args, &mut i, "--epochs")?,
            "--hidden" => hidden_dim = parse_val(args, &mut i, "--hidden")?,
            "--layers" => num_layers = parse_val(args, &mut i, "--layers")?,
            "--temp-head" => {
                let raw = next_val(args, &mut i, "--temp-head")?;
                temp_head = parse_temp_head(&raw)?;
            }
            "--seeds" => seeds_csv = next_val(args, &mut i, "--seeds")?,
            "--csv" => csv_out = Some(PathBuf::from(next_val(args, &mut i, "--csv")?)),
            flag => return Err(format!("unknown ablation flag '{flag}'")),
        }
    }

    let seeds: Vec<u64> = seeds_csv
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u64>().map_err(|_| format!("invalid seed '{s}'")))
        .collect::<Result<_, _>>()?;
    if seeds.is_empty() {
        return Err("at least one seed is required".to_string());
    }

    println!(
        "=== Solvmate 3.0 Controlled Ablation: Absolute vs. Relative vs. Joint (accelerate_amx={}) ===",
        using_accelerate()
    );
    let dataset = SolubilityDataset::load_bigsoldb_csv(&data_path)?;
    println!(
        "Dataset: {} obs, {} solutes, {} solvents | hidden={hidden_dim}, layers={num_layers}, temp_head={}, epochs={epochs}, seeds={seeds:?}\n",
        dataset.total_observations,
        dataset.solute_graphs.len(),
        dataset.solvent_graphs.len(),
        temp_head.as_str()
    );

    let arms: [(&str, f32, f32); 3] = [
        ("Pure Absolute (abs=1.0, pair=0.0)", 1.0, 0.0),
        ("Pure Relative (abs=0.0, pair=1.0)", 0.0, 1.0),
        ("Joint Multi-Task (abs=0.4, pair=1.0)", 0.4, 1.0),
    ];

    let mut csv_rows = String::from(
        "temp_head,framing,abs_weight,pair_weight,seed,best_epoch,elapsed_s,all_cond_spearman,cross_solvent_spearman,cross_solvent_kendall,abs_mae,abs_rmse,abs_r2\n",
    );

    println!(
        "{:<38} {:>12} {:>12} {:>12} {:>10}",
        "Framing", "All-Cond ρ", "CrossSolv ρ", "CrossSolv τ", "Abs MAE"
    );
    println!("{}", "-".repeat(88));

    for (label, abs_w, pair_w) in arms {
        let mut all_rhos = Vec::with_capacity(seeds.len());
        let mut cs_rhos = Vec::with_capacity(seeds.len());
        let mut cs_taus = Vec::with_capacity(seeds.len());
        let mut maes = Vec::with_capacity(seeds.len());

        for &seed in &seeds {
            let split = dataset.split_by_solute(0.8, 0.1, seed);
            let cfg = TrainConfig {
                model: ModelConfig {
                    hidden_dim,
                    num_layers,
                    temp_head,
                    ..ModelConfig::default()
                },
                epochs,
                abs_loss_weight: abs_w,
                pair_loss_weight: pair_w,
                eval_every: 5,
                seed,
                ..TrainConfig::default()
            };
            let summary = train_model(&dataset, &split, cfg, |_| {});
            let m = summary.test_metrics;

            let (all_rho, cs_rho, cs_tau) = if pair_w <= 0.0 {
                (
                    m.abs_only_spearman,
                    m.abs_only_cross_solvent_spearman,
                    m.abs_only_cross_solvent_kendall,
                )
            } else if abs_w <= 0.0 {
                (
                    m.pair_only_spearman,
                    m.pair_only_cross_solvent_spearman,
                    m.pair_only_cross_solvent_kendall,
                )
            } else {
                (m.mean_spearman, m.cross_solvent_spearman, m.cross_solvent_kendall)
            };

            all_rhos.push(all_rho);
            cs_rhos.push(cs_rho);
            cs_taus.push(cs_tau);
            maes.push(m.abs_mae);

            let _ = writeln!(
                csv_rows,
                "{},\"{label}\",{abs_w},{pair_w},{seed},{},{:.2},{all_rho:.6},{cs_rho:.6},{cs_tau:.6},{:.6},{:.6},{:.6}",
                temp_head.as_str(),
                summary.best_epoch,
                summary.elapsed_secs,
                m.abs_mae,
                m.abs_rmse,
                m.abs_r2
            );
        }

        let (m_all, s_all) = mean_std(&all_rhos);
        let (m_cs, s_cs) = mean_std(&cs_rhos);
        let (m_tau, s_tau) = mean_std(&cs_taus);
        let (m_mae, s_mae) = mean_std(&maes);
        let mae_str = if abs_w <= 0.0 {
            "   n/a".to_string()
        } else {
            format!("{m_mae:.3}±{s_mae:.3}")
        };
        println!(
            "{label:<38} {m_all:.3}±{s_all:.3}  {m_cs:.3}±{s_cs:.3}  {m_tau:.3}±{s_tau:.3}  {mae_str:>10}"
        );
    }

    if let Some(path) = csv_out {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("failed to create dir: {e}"))?;
        }
        fs::write(&path, &csv_rows)
            .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
        println!("\nWrote per-seed ablation results to {}", path.display());
    }

    Ok(())
}

#[allow(clippy::too_many_lines)]
fn cmd_ablation_temp(args: &[String]) -> Result<(), String> {
    let mut data_path = PathBuf::from("public_domain_data/BigSolDBv2.2.csv");
    let mut epochs = 40_usize;
    let mut hidden_dim = 96_usize;
    let mut num_layers = 3_usize;
    let mut seeds_csv = "42,43,44".to_string();
    let mut csv_out: Option<PathBuf> = None;

    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data_path = PathBuf::from(next_val(args, &mut i, "--data")?),
            "--epochs" => epochs = parse_val(args, &mut i, "--epochs")?,
            "--hidden" => hidden_dim = parse_val(args, &mut i, "--hidden")?,
            "--layers" => num_layers = parse_val(args, &mut i, "--layers")?,
            "--seeds" => seeds_csv = next_val(args, &mut i, "--seeds")?,
            "--csv" => csv_out = Some(PathBuf::from(next_val(args, &mut i, "--csv")?)),
            flag => return Err(format!("unknown ablation-temp flag '{flag}'")),
        }
    }

    let seeds: Vec<u64> = seeds_csv
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u64>().map_err(|_| format!("invalid seed '{s}'")))
        .collect::<Result<_, _>>()?;
    if seeds.is_empty() {
        return Err("at least one seed is required".to_string());
    }

    println!(
        "=== Solvmate 3.0 Temperature Law Ablation: MLP vs. van 't Hoff vs. Apelblat (accelerate_amx={}) ===",
        using_accelerate()
    );
    let dataset = SolubilityDataset::load_bigsoldb_csv(&data_path)?;
    println!(
        "Dataset: {} obs, {} solutes, {} solvents | hidden={hidden_dim}, layers={num_layers}, epochs={epochs}, seeds={seeds:?}\n",
        dataset.total_observations,
        dataset.solute_graphs.len(),
        dataset.solvent_graphs.len()
    );

    let arms: [(&str, TempHead); 3] = [
        ("MLP Temp Concat (baseline)", TempHead::Mlp),
        ("van 't Hoff (2-param A, B)", TempHead::VantHoff),
        ("Apelblat (3-param A, B, C)", TempHead::Apelblat),
    ];

    let mut csv_rows = String::from(
        "temp_head,seed,best_epoch,elapsed_s,all_cond_spearman,cross_solvent_spearman,abs_mae,temp_delta_mae,dh_sol_mae_kj,dh_sol_pearson_r,within_solute_dh_spearman,num_temp_curves\n",
    );

    println!(
        "{:<28} {:>11} {:>11} {:>10} {:>10} {:>12} {:>10} {:>11}",
        "Temp Head", "All-Cond ρ", "CrossSolv ρ", "Abs MAE", "ΔT MAE", "ΔH MAE(kJ)", "ΔH r", "Solute ΔH ρ"
    );
    println!("{}", "-".repeat(110));

    for (label, head) in arms {
        let mut all_rhos = Vec::with_capacity(seeds.len());
        let mut cs_rhos = Vec::with_capacity(seeds.len());
        let mut maes = Vec::with_capacity(seeds.len());
        let mut dt_maes = Vec::with_capacity(seeds.len());
        let mut dh_maes = Vec::with_capacity(seeds.len());
        let mut dh_rs = Vec::with_capacity(seeds.len());
        let mut wdh_rhos = Vec::with_capacity(seeds.len());

        for &seed in &seeds {
            let split = dataset.split_by_solute(0.8, 0.1, seed);
            let cfg = TrainConfig {
                model: ModelConfig {
                    hidden_dim,
                    num_layers,
                    temp_head: head,
                    ..ModelConfig::default()
                },
                epochs,
                eval_every: 5,
                seed,
                ..TrainConfig::default()
            };
            let summary = train_model(&dataset, &split, cfg, |_| {});
            let m = summary.test_metrics;

            all_rhos.push(m.mean_spearman);
            cs_rhos.push(m.cross_solvent_spearman);
            maes.push(m.abs_mae);
            dt_maes.push(m.temp_delta_mae);
            dh_maes.push(m.dh_sol_mae_kj);
            dh_rs.push(m.dh_sol_pearson_r);
            wdh_rhos.push(m.within_solute_dh_spearman);

            let _ = writeln!(
                csv_rows,
                "{},{seed},{},{:.2},{:.6},{:.6},{:.6},{:.6},{:.4},{:.6},{:.6},{}",
                head.as_str(),
                summary.best_epoch,
                summary.elapsed_secs,
                m.mean_spearman,
                m.cross_solvent_spearman,
                m.abs_mae,
                m.temp_delta_mae,
                m.dh_sol_mae_kj,
                m.dh_sol_pearson_r,
                m.within_solute_dh_spearman,
                m.num_temp_curves
            );
        }

        let (m_all, s_all) = mean_std(&all_rhos);
        let (m_cs, s_cs) = mean_std(&cs_rhos);
        let (m_mae, s_mae) = mean_std(&maes);
        let (m_dt, s_dt) = mean_std(&dt_maes);
        let (m_dh, s_dh) = mean_std(&dh_maes);
        let (m_r, s_r) = mean_std(&dh_rs);
        let (m_wdh, s_wdh) = mean_std(&wdh_rhos);
        println!(
            "{label:<28} {m_all:.3}±{s_all:.3} {m_cs:.3}±{s_cs:.3} {m_mae:.3}±{s_mae:.3} {m_dt:.3}±{s_dt:.3} {m_dh:5.1}±{s_dh:4.1}   {m_r:.3}±{s_r:.3} {m_wdh:.3}±{s_wdh:.3}"
        );
    }

    if let Some(path) = csv_out {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("failed to create dir: {e}"))?;
        }
        fs::write(&path, &csv_rows)
            .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
        println!("\nWrote per-seed temperature ablation results to {}", path.display());
    }

    Ok(())
}

fn parse_temp_head(raw: &str) -> Result<TempHead, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mlp" => Ok(TempHead::Mlp),
        "vanthoff" | "vant-hoff" | "vh" => Ok(TempHead::VantHoff),
        "apelblat" | "clarke-glew" => Ok(TempHead::Apelblat),
        other => Err(format!(
            "unknown --temp-head '{other}' (expected: mlp | vanthoff | apelblat)"
        )),
    }
}

fn mean_std(xs: &[f64]) -> (f64, f64) {
    if xs.is_empty() {
        return (0.0, 0.0);
    }
    #[allow(clippy::cast_precision_loss)]
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / n;
    (mean, var.sqrt())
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
    let sep = if solvents_csv.contains(';') { ';' } else { ',' };
    for entry in solvents_csv.split(sep).map(str::trim).filter(|s| !s.is_empty()) {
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
        if !log_s.is_finite() || !(-30.0..=30.0).contains(&log_s) {
            return Err(format!(
                "anchor logS value '{val_str}' must be finite and within [-30, 30]"
            ));
        }
        let idx = specs
            .iter()
            .position(|s| s.same_condition(&target_spec))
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
    if t_start_c <= -273 {
        return Err("--start must be > -273 °C".to_string());
    }
    if t_end_c < t_start_c {
        return Err("--end must be >= --start".to_string());
    }

    let model_path = model_path.ok_or("missing required flag --model <path>")?;
    let solute = solute.ok_or("missing required flag --solute <SMILES>")?;
    let bytes =
        fs::read(&model_path).map_err(|e| format!("failed to read {}: {e}", model_path.display()))?;
    let model = SolvmateModel::from_checkpoint_bytes(&bytes).map_err(|e| e.to_string())?;

    let mut base_specs = Vec::new();
    let sep = if solvents_csv.contains(';') { ';' } else { ',' };
    for entry in solvents_csv.split(sep).map(str::trim).filter(|s| !s.is_empty()) {
        base_specs.push(parse_solvent_entry(entry).map_err(|e| e.to_string())?);
    }
    let mut temps_c = Vec::new();
    let mut tc = t_start_c;
    while tc <= t_end_c {
        temps_c.push(tc);
        let Some(next_tc) = tc.checked_add(t_step_c) else {
            break;
        };
        tc = next_tc;
    }

    let series = model.predict_t_curves(&solute, &base_specs, &temps_c, &[])?;
    println!("Solvent,Temp_C,LogS_mol_L,dH_sol_kJ_mol");
    for s in series {
        let dh_str = s
            .dh_sol_kj
            .map_or_else(String::new, |v| format!("{v:.2}"));
        for (&t, &y) in temps_c.iter().zip(&s.log_s) {
            println!("{},{t}.0,{y:.4},{dh_str}", s.raw_input);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn cmd_validate_ext(args: &[String]) -> Result<(), String> {
    let mut train_data = PathBuf::from("public_domain_data/BigSolDBv2.2.csv");
    let mut model_path: Option<PathBuf> = None;
    let mut ext_data: Option<PathBuf> = None;
    let mut dataset_name = String::from("external");
    let mut seed = 42_u64;
    let mut out_solutes: Option<PathBuf> = None;
    let mut out_bins: Option<PathBuf> = None;

    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--train-data" => train_data = PathBuf::from(next_val(args, &mut i, "--train-data")?),
            "--model" => model_path = Some(PathBuf::from(next_val(args, &mut i, "--model")?)),
            "--ext-data" => ext_data = Some(PathBuf::from(next_val(args, &mut i, "--ext-data")?)),
            "--name" => dataset_name = next_val(args, &mut i, "--name")?,
            "--seed" => seed = parse_val(args, &mut i, "--seed")?,
            "--out-solutes" => {
                out_solutes = Some(PathBuf::from(next_val(args, &mut i, "--out-solutes")?));
            }
            "--out-bins" => out_bins = Some(PathBuf::from(next_val(args, &mut i, "--out-bins")?)),
            flag => return Err(format!("unknown validate-ext flag '{flag}'")),
        }
    }

    let model_path = model_path.ok_or("missing required flag --model <path>")?;
    let ext_data = ext_data.ok_or("missing required flag --ext-data <tsv>")?;

    let bytes =
        fs::read(&model_path).map_err(|e| format!("failed to read {}: {e}", model_path.display()))?;
    let model = SolvmateModel::from_checkpoint_bytes(&bytes).map_err(|e| e.to_string())?;
    let train_index = TrainExclusionIndex::from_bigsoldb_csv(&train_data, seed)?;
    let ext_ds = ExternalDataset::load_tsv(&ext_data)?;
    let report = evaluate_external(&model, &train_index, &ext_ds);

    println!("=== External Hold-Out Validation: {dataset_name} ===");
    println!(
        "Model: hidden={}, layers={}, temp_head={} | Ref train parents: {} (BigSolDB total: {})",
        model.config.hidden_dim,
        model.config.num_layers,
        model.config.temp_head.as_str(),
        train_index.train_parent_fps.len(),
        train_index.total_ref_solutes
    );
    let reason_str: Vec<String> = report
        .excluded_by_reason
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    println!(
        "Solute filter: {} input -> {} excluded ({}) -> {} strictly unseen ({} obs; {} rows skipped on load)",
        report.total_input_solutes,
        report.excluded_solutes,
        if reason_str.is_empty() {
            "none".to_string()
        } else {
            reason_str.join(", ")
        },
        report.unseen_solutes,
        report.overall.num_observations,
        ext_ds.skipped_rows
    );
    println!(
        "ECFP4 Tanimoto vs train: max mean={:.3} (median={:.3}) | top5 mean={:.3} | global mean={:.3}",
        report.mean_max_tanimoto,
        report.median_max_tanimoto,
        report.mean_top5_tanimoto,
        report.mean_all_tanimoto
    );

    let m = report.overall;
    println!(
        "OVERALL ({} unseen, {} ranked, {} cs_25C, {} obs, {} T-curves):",
        m.num_solutes,
        m.num_ranked_solutes,
        m.num_cross_solvent_solutes,
        m.num_observations,
        m.num_temp_curves
    );
    println!(
        "  All-Cond rho={:.3} (median={:.3}, pair={:.3}, abs={:.3}, tau={:.3}) | Cross-Solvent(25C) rho={:.3} (tau={:.3})",
        m.mean_spearman,
        m.median_spearman,
        m.pair_only_spearman,
        m.abs_only_spearman,
        m.mean_kendall,
        m.cross_solvent_spearman,
        m.cross_solvent_kendall
    );
    println!(
        "  Abs MAE={:.3} RMSE={:.3} R2={:.3} | Within-Solvent dT_MAE={:.3} | dH_MAE={:.1} kJ/mol dH_r={:.3} within_dH_rho={:.3}",
        m.abs_mae,
        m.abs_rmse,
        m.abs_r2,
        m.temp_delta_mae,
        m.dh_sol_mae_kj,
        m.dh_sol_pearson_r,
        m.within_solute_dh_spearman
    );

    print_similarity_bins("Max Tanimoto to Train (closest training solute)", &report.bins_max);
    print_similarity_bins("Top-5 Mean Tanimoto to Train", &report.bins_top5);
    print_similarity_bins("Global Mean Tanimoto to Train", &report.bins_mean);

    if let Some(path) = out_solutes {
        let mut tsv = String::from(
            "dataset\tcanonical_smiles\tparent_key\tname\tnum_obs\tnum_conds\tmax_tanimoto\ttop5_tanimoto\tmean_tanimoto\tnearest_train_name\tnearest_train_smiles\tall_cond_rho\tall_cond_tau\tcs_rho\tcs_tau\tabs_mae\tabs_rmse\tnum_t_curves\n",
        );
        for r in &report.solute_results {
            let fmt_opt = |o: Option<f64>| o.map_or_else(String::new, |v| format!("{v:.4}"));
            let clean_name = r.name.replace(['\t', '\n', '\r'], " ");
            let clean_nn = r.sim.nearest_train_name.replace(['\t', '\n', '\r'], " ");
            let _ = writeln!(
                tsv,
                "{dataset_name}\t{}\t{}\t{clean_name}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{clean_nn}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{}",
                r.canonical_smiles,
                r.parent_key,
                r.num_obs,
                r.num_distinct_conditions,
                r.sim.max_tanimoto,
                r.sim.top5_mean_tanimoto,
                r.sim.mean_tanimoto,
                r.sim.nearest_train_smiles,
                fmt_opt(r.all_cond_spearman),
                fmt_opt(r.all_cond_kendall),
                fmt_opt(r.cs_spearman),
                fmt_opt(r.cs_kendall),
                r.abs_mae,
                r.abs_rmse,
                r.dh_true.len()
            );
        }
        fs::write(&path, tsv).map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    }

    if let Some(path) = out_bins {
        let mut csv = String::from(
            "dataset,sim_agg,bin,low,high,mean_sim,num_solutes,num_ranked,num_cs,num_obs,num_t_curves,all_cond_rho,all_cond_tau,cs_rho,cs_tau,abs_mae,abs_rmse,abs_r2,temp_delta_mae,dh_mae_kj,dh_pearson_r\n",
        );
        for (agg, bins) in [
            (SimAggregation::Max, &report.bins_max),
            (SimAggregation::Top5Mean, &report.bins_top5),
            (SimAggregation::Mean, &report.bins_mean),
        ] {
            for b in bins {
                let bm = b.metrics;
                let _ = writeln!(
                    csv,
                    "{dataset_name},{},{:.1}-{:.1},{:.1},{:.1},{:.4},{},{},{},{},{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.2},{:.4}",
                    agg.as_str(),
                    b.low,
                    b.high,
                    b.low,
                    b.high,
                    b.mean_sim,
                    bm.num_solutes,
                    bm.num_ranked_solutes,
                    bm.num_cross_solvent_solutes,
                    bm.num_observations,
                    bm.num_temp_curves,
                    bm.mean_spearman,
                    bm.mean_kendall,
                    bm.cross_solvent_spearman,
                    bm.cross_solvent_kendall,
                    bm.abs_mae,
                    bm.abs_rmse,
                    bm.abs_r2,
                    bm.temp_delta_mae,
                    bm.dh_sol_mae_kj,
                    bm.dh_sol_pearson_r
                );
            }
        }
        fs::write(&path, csv).map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    }

    Ok(())
}

fn print_similarity_bins(title: &str, bins: &[SimilarityBinReport]) {
    println!("\n  [{title}]");
    println!(
        "  {:>9} | {:>5} | {:>6} | {:>5} | {:>6} | {:>8} | {:>7} | {:>7} | {:>7} | {:>7}",
        "Bin", "Sol", "Rank", "CS25", "Obs", "All_rho", "CS_rho", "Abs_MAE", "dT_MAE", "dH_MAE"
    );
    for b in bins {
        let bm = b.metrics;
        if bm.num_solutes == 0 {
            continue;
        }
        let all_rho = if bm.num_ranked_solutes > 0 {
            format!("{:.3}", bm.mean_spearman)
        } else {
            "-".to_string()
        };
        let cs_rho = if bm.num_cross_solvent_solutes > 0 {
            format!("{:.3}", bm.cross_solvent_spearman)
        } else {
            "-".to_string()
        };
        let dt_mae = if bm.temp_delta_mae > 0.0 {
            format!("{:.3}", bm.temp_delta_mae)
        } else {
            "-".to_string()
        };
        let dh_mae = if bm.num_temp_curves > 0 {
            format!("{:.1}", bm.dh_sol_mae_kj)
        } else {
            "-".to_string()
        };
        println!(
            "  {:.1} - {:.1} | {:>5} | {:>6} | {:>5} | {:>6} | {:>8} | {:>7} | {:>7.3} | {:>7} | {:>7}",
            b.low,
            b.high,
            bm.num_solutes,
            bm.num_ranked_solutes,
            bm.num_cross_solvent_solutes,
            bm.num_observations,
            all_rho,
            cs_rho,
            bm.abs_mae,
            dt_mae,
            dh_mae
        );
    }
}

/// Fractions used by every training/evaluation command (`train`, `eval`, `ablation*`).
const TRAIN_FRAC: f32 = 0.8;
const VAL_FRAC: f32 = 0.1;

/// Writes the exact parent-grouped train/valid/test splits used for training to CSV files,
/// so that the splits can be reproduced without running Solvmate.
///
/// For every seed, `<out>/seed<seed>/` receives:
/// - `solutes.csv`: one row per unique (canonical) solute with its split and leakage group;
/// - `rows.csv`: one row per data row of the input CSV with its split (`excluded` if skipped);
/// - `train.csv`, `valid.csv`, `test.csv` (unless `--compact`): the verbatim input rows of each
///   split with an appended `source_row` column.
#[allow(clippy::too_many_lines)]
fn cmd_export_splits(args: &[String]) -> Result<(), String> {
    let mut data_path = PathBuf::from("public_domain_data/BigSolDBv2.2.csv");
    let mut out_dir = PathBuf::from("experiments/splits");
    let mut seeds_csv = "42,43,44".to_string();
    let mut compact = false;

    let mut i = 0_usize;
    while i < args.len() {
        match args[i].as_str() {
            "--data" => data_path = PathBuf::from(next_val(args, &mut i, "--data")?),
            "--out" => out_dir = PathBuf::from(next_val(args, &mut i, "--out")?),
            "--seeds" => seeds_csv = next_val(args, &mut i, "--seeds")?,
            "--compact" => {
                compact = true;
                i += 1;
            }
            flag => return Err(format!("unknown export-splits flag '{flag}'")),
        }
    }
    let seeds: Vec<u64> = seeds_csv
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u64>().map_err(|_| format!("invalid seed '{s}'")))
        .collect::<Result<_, _>>()?;
    if seeds.is_empty() {
        return Err("at least one seed is required".to_string());
    }

    let dataset = SolubilityDataset::load_bigsoldb_csv(&data_path)?;
    let raw = fs::read_to_string(&data_path)
        .map_err(|e| format!("failed to read {}: {e}", data_path.display()))?;
    let mut lines = raw.lines();
    let header = lines.next().ok_or("input CSV is empty")?;
    let data_lines: Vec<&str> = lines.collect();

    // Map every accepted data row to its solute (rows the loader skipped stay `None`).
    let mut row_solute: Vec<Option<usize>> = vec![None; data_lines.len()];
    let mut n_obs = vec![0_usize; dataset.solute_smiles.len()];
    for obs in dataset.by_solute.iter().flatten() {
        let slot = row_solute
            .get_mut(obs.source_row)
            .ok_or("observation refers to a row beyond the end of the CSV")?;
        *slot = Some(obs.solute_id);
        n_obs[obs.solute_id] += 1;
    }

    let groups = dataset.leakage_groups();
    let mut group_of = vec![0_usize; dataset.solute_smiles.len()];
    for (gi, g) in groups.iter().enumerate() {
        for &sid in g {
            group_of[sid] = gi;
        }
    }

    println!(
        "Dataset: {} rows ({} valid, {} skipped), {} solutes in {} leakage groups",
        data_lines.len(),
        dataset.total_observations,
        dataset.skipped_rows,
        dataset.solute_smiles.len(),
        groups.len()
    );

    for &seed in &seeds {
        let split = dataset.split_by_solute(TRAIN_FRAC, VAL_FRAC, seed);
        let mut label: Vec<&str> = vec![""; dataset.solute_smiles.len()];
        for (name, ids) in [
            ("train", &split.train_solutes),
            ("valid", &split.val_solutes),
            ("test", &split.test_solutes),
        ] {
            for &sid in ids {
                label[sid] = name;
            }
        }
        if label.iter().any(|l| l.is_empty()) {
            return Err(format!("seed {seed}: some solutes were not assigned to any split"));
        }

        let dir = out_dir.join(format!("seed{seed}"));
        fs::create_dir_all(&dir).map_err(|e| format!("failed to create {}: {e}", dir.display()))?;

        let mut solutes = String::from(
            "solute_id,split,group_id,canonical_smiles,parent_key,pubchem_cid,n_observations\n",
        );
        for sid in 0..dataset.solute_smiles.len() {
            let _ = writeln!(
                solutes,
                "{sid},{},{},{},{},{},{}",
                label[sid],
                group_of[sid],
                csv_field(&dataset.solute_smiles[sid]),
                csv_field(&dataset.solute_parent_keys[sid]),
                dataset.solute_pubchem_cids[sid].as_deref().unwrap_or(""),
                n_obs[sid]
            );
        }
        write_file(&dir.join("solutes.csv"), &solutes)?;

        let mut rows = String::from("source_row,split\n");
        for (r, sid) in row_solute.iter().enumerate() {
            let _ = writeln!(rows, "{r},{}", sid.map_or("excluded", |s| label[s]));
        }
        write_file(&dir.join("rows.csv"), &rows)?;

        let mut counts = Vec::new();
        for name in ["train", "valid", "test"] {
            let n_solutes = label.iter().filter(|&&l| l == name).count();
            let n_rows = row_solute.iter().filter(|s| s.is_some_and(|s| label[s] == name)).count();
            counts.push(format!("{name} {n_solutes} solutes / {n_rows} rows"));
            if !compact {
                let mut out = format!("{header},source_row\n");
                for (r, line) in data_lines.iter().enumerate() {
                    if row_solute[r].is_some_and(|s| label[s] == name) {
                        let _ = writeln!(out, "{line},{r}");
                    }
                }
                write_file(&dir.join(format!("{name}.csv")), &out)?;
            }
        }
        println!("seed {seed}: {} -> {}", counts.join(", "), dir.display());
    }
    Ok(())
}

/// Quotes a CSV field if it contains a comma, quote, or line break.
fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn write_file(path: &std::path::Path, content: &str) -> Result<(), String> {
    fs::write(path, content).map_err(|e| format!("failed to write {}: {e}", path.display()))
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
        "  solvmate train         --data <csv> --out <model.sm3> [--epochs 40] [--hidden {}] [--layers {}] [--temp-head vanthoff|apelblat|mlp] [--lr 0.002] [--seed 42] [--f32]",
        def_cfg.hidden_dim, def_cfg.num_layers
    );
    println!("  solvmate eval          --data <csv> --model <model.sm3> [--seed 42]");
    println!("  solvmate validate-ext  --model <model.sm3> --train-data <bigsoldb.csv> --ext-data <ext.tsv> [--name <label>] [--seed 42] [--out-solutes <tsv>] [--out-bins <csv>]");
    println!("  solvmate ablation      --data <csv> [--epochs 40] [--hidden 96] [--layers 3] [--temp-head vanthoff|apelblat|mlp] [--seeds 42,43,44] [--csv <out.csv>]");
    println!("  solvmate ablation-temp --data <csv> [--epochs 40] [--hidden 96] [--layers 3] [--seeds 42,43,44] [--csv <out.csv>]");
    println!("  solvmate rank          --model <model.sm3> --solute <SMILES> [--solvents \"ethanol,water,...\"] [--anchor \"ethanol=-1.2\"]");
    println!("  solvmate t-curve       --model <model.sm3> --solute <SMILES> [--solvents \"ethanol,acetone\"] [--start -10] [--end 70] [--step 10]");
    println!("  solvmate export-splits --data <csv> [--seeds 42,43,44] [--out experiments/splits] [--compact]");
    println!("  solvmate version");
}
