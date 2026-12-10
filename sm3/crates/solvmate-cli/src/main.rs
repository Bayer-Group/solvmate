#![forbid(unsafe_code)]

//! Zero-dependency CLI entry point for Solvmate 3.0.

use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    match args.next().as_deref() {
        Some("--version" | "-V" | "version") => {
            println!("solvmate {}", solvmate_chem::version());
            ExitCode::SUCCESS
        }
        Some("--help" | "-h" | "help") | None => {
            print_usage();
            ExitCode::SUCCESS
        }
        Some(cmd) => {
            eprintln!("error: unknown subcommand '{cmd}'");
            print_usage();
            ExitCode::FAILURE
        }
    }
}

fn print_usage() {
    println!("solvmate {} — pure-Rust solvent recommender", solvmate_chem::version());
    println!();
    println!("Usage:");
    println!("  solvmate version    Print version");
    println!("  solvmate help       Show this message");
    println!();
    println!("Planned subcommands: rank, t-curve, train, eval, finetune");
}
