//! Standalone verifier. Only the caller selects the public plan and tables.
mod common;
use common::{SetupTimer, ms, options, pcs, public_parameters, read_plan};
use pcs::{E, Verifier, wire};
use std::{env, fs, io, path::Path, process::ExitCode, time::Instant};

fn verify_files(plan: &Path, dir: &Path) -> io::Result<bool> {
    let config = read_plan(plan)?;
    let point: Vec<E> = wire::decode(&fs::read(dir.join("point.bin"))?)?;
    let value: E = wire::decode(&fs::read(dir.join("value.bin"))?)?;
    let commitment = fs::read(dir.join("commitment.bin"))?;
    let proof = fs::read(dir.join("proof.bin"))?;
    let timer = SetupTimer::start();
    let params = public_parameters(config, false)?;
    let bytes = params.weight_bytes();
    let verifier = Verifier::prepare_with(&params, options(), timer.observer());
    drop(params);
    let setup_ms = timer.elapsed();
    let start = Instant::now();
    let valid = verifier.verify(
        &wire::decode(&commitment)?,
        &point,
        value,
        &wire::decode(&proof)?,
    );
    println!(
        "setup_ms={setup_ms:.3} public_weight_bytes={bytes} verify_ms={:.3}",
        ms(start)
    );
    Ok(valid)
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [plan, directory] = args.as_slice() else {
        eprintln!("usage: verify-CODE PLAN DIRECTORY");
        return ExitCode::FAILURE;
    };
    match verify_files(Path::new(plan), Path::new(directory)) {
        Ok(true) => {
            println!("verified");
            ExitCode::SUCCESS
        }
        Ok(false) => {
            eprintln!("rejected");
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("verification failed: {e}");
            ExitCode::FAILURE
        }
    }
}
