//! End-to-end example using only the public API. Each Cargo package runs it.
#[cfg(backend = "elliptic")]
use pcs_elliptic as pcs;
#[cfg(backend = "projected")]
use pcs_projected as pcs;
#[cfg(backend = "rs")]
use pcs_rs as pcs;

use pcs::{
    E, OptimizationConfig, PcsConfig, TowerLevel, WeightSource, Workers, evaluate,
    prover_preprocessing, setup, verifier_preprocessing, wire,
};

fn schedule() -> PcsConfig {
    let (plan, width) = match pcs::FAMILY {
        "scalar-johnson-ood" => (
            include_str!("../benchmarks/paper/plans/scalar-johnson-ood-16-16.tsv"),
            None,
        ),
        "elliptic" => (
            include_str!("../benchmarks/paper/plans/elliptic-16-16.tsv"),
            None,
        ),
        "projected-self" => (
            include_str!("../benchmarks/paper/plans/projected-16-16.tsv"),
            Some(25),
        ),
        _ => unreachable!(),
    };
    PcsConfig::from_plan(plan, width).unwrap()
}

#[test]
fn same_opening_with_independent_roles_and_different_tuning() {
    check_opening(schedule());
}

#[cfg(backend = "projected")]
#[test]
fn full_field_projection_in_both_layouts() {
    assert!(schedule().with_projection_bits(96).is_err());
    check_opening(schedule().with_projection_bits(128).unwrap());
    let width13 = PcsConfig::from_plan(
        include_str!("../benchmarks/paper/plans/projected-16-4.tsv"),
        Some(13),
    )
    .unwrap();
    check_opening(width13.with_projection_bits(128).unwrap());
}

#[cfg(backend = "projected")]
#[test]
fn extracted_rounds_keep_the_projection_field() {
    let plan = include_str!("../benchmarks/paper/plans/optimized/projected-opt-16-4.tsv");
    let mut config = PcsConfig::from_plan_with_widths(plan, &[13, 39]).unwrap();
    assert_eq!(config.rounds()[0].code.projection_bits(), Some(64));
    for bits in [128, 64] {
        config = config.with_projection_bits(bits).unwrap();
        let rebuilt = PcsConfig::new(config.num_variables(), config.rounds().to_vec()).unwrap();
        let public = setup(rebuilt, WeightSource::Random { save_to: None }).unwrap();
        for (i, round) in config.rounds().iter().enumerate() {
            let spec = round.code_spec().unwrap();
            assert_eq!(spec.projection_bits(), Some(bits));
            assert_eq!(spec.config(), round.code);
            assert_eq!(spec.config().projection_width(), Some([13, 39][i]));
            assert_eq!(spec, public.code_setup(i).unwrap().spec());
        }
    }
}

#[cfg(backend = "projected")]
#[test]
fn projected_switch_with_wide_windows() {
    let plan = include_str!("../benchmarks/paper/plans/optimized/projected-opt-16-4.tsv");
    let config = PcsConfig::from_plan_with_widths(plan, &[13, 39]).unwrap();
    check_opening(config);
}

fn check_opening(config: PcsConfig) {
    let params = setup(config, WeightSource::Random { save_to: None }).unwrap();
    for (i, round) in params.config().rounds().iter().enumerate() {
        assert_eq!(
            round.code_spec().unwrap(),
            params.code_setup(i).unwrap().spec()
        );
    }
    let vars = params.config().num_variables();
    let message: Vec<_> = (0..1usize << vars)
        .map(|i| E::from_repr(((i as u128 + 1) << 91) ^ (i as u128 * 137)))
        .collect();
    let point: Vec<_> = (0..vars)
        .map(|i| E::from_repr(47 + 31 * i as u128))
        .collect();
    let value = evaluate(&message, &point);

    let serial = OptimizationConfig::default();
    let parallel = OptimizationConfig {
        workers: Workers::Eight,
        tree_block: Some(1024),
        split_rs: true,
        projection_strips: 64,
        paired_windows: true,
        terminal_lookup: true,
        tensor_verify: true,
        window_tile: 2048,
        fft_tile: 8192,
        ..serial
    };
    let prove = |options| {
        let prover = prover_preprocessing(&params, options);
        let (commitment, data) = prover.commit(&message);
        let proof = data.open(&point, value);
        assert!(prover.verify(&commitment, &point, value, &proof));
        (wire::encode(&commitment), wire::encode(&proof))
    };
    let (commitment, proof) = prove(serial);
    let (other_commitment, other_proof) = prove(parallel);
    assert!(
        commitment == other_commitment,
        "commitment depends on tuning"
    );
    assert!(proof == other_proof, "proof depends on tuning");

    // The verifier retains its public data independently of both prover plans.
    let verifier = verifier_preprocessing(&params, serial);
    drop(params);
    let commitment = wire::decode(&commitment).unwrap();
    let mut proof = wire::decode(&proof).unwrap();
    let before = pcs::worker_activity().0;
    assert!(verifier.verify(&commitment, &point, value, &proof));
    assert_eq!(before, pcs::worker_activity().0);
    assert!(!verifier.verify(&commitment, &point, value + E::from_repr(1), &proof));
    let switch = proof.switches.pop().unwrap();
    assert!(!verifier.verify(&commitment, &point, value, &proof));
    proof.switches.push(switch);
    let mut shortened = proof.clone();
    shortened.switches[0].sumcheck.round.pop();
    assert!(!verifier.verify(&commitment, &point, value, &shortened));
    proof.terminal.pop();
    assert!(!verifier.verify(&commitment, &point, value, &proof));
}

#[test]
fn first_round_and_standalone_code_share_weights_and_rows() {
    let params = setup(schedule(), WeightSource::Random { save_to: None }).unwrap();
    let options = OptimizationConfig::default();
    let setup = params.code_setup(0).unwrap();
    let code = setup.prepare(options);
    let prover = prover_preprocessing(&params, options);
    let message: Vec<_> = (0..1 << params.config().num_variables())
        .map(|i| E::from_repr(17 * i + 3))
        .collect();
    let (commitment, _) = prover.commit(&message);
    let mut buffer = Vec::new();
    let rows = code.encode_interleaved_into(&message, &mut buffer);
    let tree = code.commit_rows(&message);
    assert_eq!(tree.root(), commitment.root.roots()[0]);
    assert!(rows.native_values() == tree.native_values());
    assert!(params.code_setup(params.config().rounds().len()).is_none());
}
