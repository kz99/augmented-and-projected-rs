//! CLI for the archived benchmark sweep. All clocks and fixtures live outside the PCS.
mod common;
mod encoding;
mod fixtures;
use common::{SetupTimer, hex_digest, ms, options, pcs, public_parameters, read_plan};
use fixtures::{Fixture, shared_seeds};
use p3_field::PrimeCharacteristicRing;
use p3_symmetric::CryptographicHasher;
use pcs::{Commitment, E, MerkleHash, PcsConfig, Proof, Prover, wire, worker_activity};
use std::{
    env, io,
    path::{Path, PathBuf},
    time::Instant,
};

struct Timings {
    commit_ms: f64,
    open_ms: f64,
    verify_ms: f64,
    commit_bytes: usize,
    proof_bytes: usize,
    parent_encode_ms: f64,
    commitment_digest: [u8; 32],
    proof_digest: [u8; 32],
}

fn join(values: impl IntoIterator<Item = usize>) -> String {
    values
        .into_iter()
        .map(|n| n.to_string())
        .collect::<Vec<_>>()
        .join("/")
}

fn measure(
    prover: &Prover,
    fixture: &Fixture,
    warmup: bool,
    verifier_workers: pcs::Workers,
    export: Option<&Path>,
) -> Timings {
    let Fixture {
        message,
        point,
        value,
    } = fixture;
    let value = *value;
    let start = Instant::now();
    let mut parent_encode_ms = 0.;
    let (commitment, data) = prover.commit_with(message, || parent_encode_ms = ms(start));
    let encoded_commitment = wire::encode(&commitment);
    let commit_ms = ms(start);
    let start = Instant::now();
    let proof = data.open(point, value);
    let encoded = wire::encode(&proof);
    let open_ms = ms(start);
    // Compare worker modes once during warmup. Recorded trials verify once.
    if warmup {
        let other = match verifier_workers {
            pcs::Workers::One => pcs::Workers::Eight,
            pcs::Workers::Eight => pcs::Workers::One,
        };
        assert!(prover.verify_with_workers(&commitment, point, value, &proof, other));
    }
    let before = worker_activity().0;
    let start = Instant::now();
    let commitment = wire::decode(&encoded_commitment).unwrap();
    let proof = wire::decode(&encoded).unwrap();
    assert!(prover.verify(&commitment, point, value, &proof));
    let verify_ms = ms(start);
    let dispatches = worker_activity().0 - before;
    if verifier_workers == pcs::Workers::One {
        assert_eq!(dispatches, 0, "serial verification dispatched workers");
    }
    if warmup {
        eprintln!(
            "verifier-workers,{},dispatches,{dispatches}",
            verifier_workers as u32
        );
        check_rejections(prover, &commitment, point, value, proof);
    }
    if let Some(dir) = export {
        for (file, bytes) in [
            ("commitment.bin", &encoded_commitment),
            ("proof.bin", &encoded),
            ("point.bin", &wire::encode(&point.to_vec())),
            ("value.bin", &wire::encode(&value)),
        ] {
            std::fs::write(dir.join(file), bytes).unwrap();
        }
    }
    Timings {
        commit_ms,
        open_ms,
        verify_ms,
        commit_bytes: encoded_commitment.len(),
        proof_bytes: encoded.len(),
        parent_encode_ms,
        commitment_digest: MerkleHash.hash_slice(&encoded_commitment),
        proof_digest: MerkleHash.hash_slice(&encoded),
    }
}

fn check_rejections(pcs: &Prover, commitment: &Commitment, point: &[E], value: E, proof: Proof) {
    assert!(!pcs.verify(commitment, point, value + E::ONE, &proof));
    for i in 0..proof.switches.len() {
        let mut corrupt = proof.clone();
        corrupt.switches[i].next_commitment.ood_replies[0] += E::ONE;
        assert!(!pcs.verify(commitment, point, value, &corrupt));
        corrupt = proof.clone();
        corrupt.switches[i].sumcheck.round[0][0] += E::ONE;
        assert!(!pcs.verify(commitment, point, value, &corrupt));
        corrupt = proof.clone();
        corrupt.switches[i].opening.values[0] += E::ONE;
        assert!(!pcs.verify(commitment, point, value, &corrupt));
    }
    let mut corrupt = proof.clone();
    corrupt.terminal_opening.values[0] += E::ONE;
    assert!(!pcs.verify(commitment, point, value, &corrupt));
    let mut corrupt = proof;
    corrupt.terminal[0] += E::ONE;
    assert!(!pcs.verify(commitment, point, value, &corrupt));
}

fn report(config: &PcsConfig, trial: usize, setup_ms: f64, setup_bytes: usize, t: Timings) {
    let rounds = config.rounds();
    let last = rounds.last().unwrap();
    println!(
        "{},{},{},{},{},{},{},{},{},{:.4},{},{:.6},{:.6},{:.6},{:.6},{},{},{},{}",
        pcs::FAMILY,
        config.num_variables(),
        rounds[0].geometry.rate_denominator(),
        trial,
        join(rounds.iter().map(|s| s.geometry.fold_arity)),
        join(
            rounds
                .iter()
                .map(|s| s.geometry.rate_denominator().ilog2() as usize)
        ),
        last.geometry.k,
        join(rounds.iter().map(|s| s.queries)),
        rounds
            .iter()
            .map(|s| format!("{}+0", s.ood_samples))
            .collect::<Vec<_>>()
            .join("/"),
        setup_ms,
        setup_bytes,
        t.parent_encode_ms,
        t.commit_ms,
        t.open_ms,
        t.verify_ms,
        t.commit_bytes,
        t.proof_bytes,
        hex_digest(&t.commitment_digest),
        hex_digest(&t.proof_digest)
    );
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if let [mode, path, trials] = args.as_slice()
        && mode == "--encoding"
    {
        return encoding::run(Path::new(path), trials.parse().expect("number of trials"));
    }
    let (path, trials) = match args.as_slice() {
        [path, trials] => (path, trials),
        // Older scripts supplied redundant size, rate, and family fields.
        [mode, trials, _, _, path, ..] if mode == "rbr-grid" => (path, trials),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "usage: pcs-CODE PLAN TRIALS",
            ));
        }
    };
    let trials = trials.parse::<usize>().expect("number of trials");
    let config = read_plan(Path::new(path))?;
    if let [mode, _, vars, rate, _, _, family, ..] = args.as_slice()
        && mode == "rbr-grid"
    {
        let initial = config.rounds()[0].geometry.rate_denominator().ilog2();
        if vars.parse() != Ok(config.num_variables())
            || rate.parse() != Ok(initial)
            || family != pcs::FAMILY
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "arguments disagree with the selected plan",
            ));
        }
    }
    let seeds = shared_seeds(trials);
    let export = env::var_os("PCS_EXPORT").map(PathBuf::from);
    let warmup = env::var_os("PROX_BENCH_NO_WARMUP").is_none();
    let timer = SetupTimer::start();
    let params = public_parameters(config.clone(), env::var_os("PCS_RANDOM_SETUP").is_some())?;
    let setup_bytes = params.weight_bytes();
    let tuning = options();
    let prover = Prover::prepare_inspecting(&params, tuning, timer.observer(), |code| {
        timer.exclude(|| encoding::check_transpose(code));
    });
    drop(params);
    let setup_ms = timer.elapsed();
    println!(
        "profile,vars,rate,trial,folds,log_rates,terminal,queries,ood,prep_ms,setup_bytes,parent_encode_ms,commit_ms,open_ms,verify_ms,commit_bytes,proof_bytes,commitment_digest,proof_digest"
    );

    for (trial, seed) in seeds.into_iter().enumerate().skip(usize::from(!warmup)) {
        let fixture = Fixture::new(config.num_variables(), trial, seed);
        let result = measure(
            &prover,
            &fixture,
            trial == usize::from(!warmup),
            tuning.verifier_workers,
            export.as_deref().filter(|_| trial == 1),
        );
        if trial != 0 {
            report(&config, trial, setup_ms, setup_bytes, result);
        }
    }
    eprintln!(
        "pcs_workers: completed one partition on each of {} distinct threads",
        worker_activity().1
    );
    Ok(())
}
