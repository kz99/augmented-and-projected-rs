//! Direct functional checks of the shared kernels, independent of proof fixtures.
use super::interleaved::InterleavedMessage;
use super::*;

fn values(n: usize, seed: u128) -> Vec<E> {
    (0..n)
        .map(|i| E::from_repr((i as u128 + seed).wrapping_mul(0x9e3779b97f4a7c15123456789abcdef1)))
        .collect()
}

fn inner(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn parse(line: &str) -> std::io::Result<PcsConfig> {
    let width = if cfg!(backend = "projected") {
        Some(if line.split_whitespace().nth(2) == Some("2") {
            13
        } else {
            25
        })
    } else {
        None
    };
    PcsConfig::from_plan(line, width)
}

fn schedules() -> Vec<String> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/paper/plans");
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|s| s == "tsv"))
        .map(|p| std::fs::read_to_string(p).unwrap())
        .filter(|s| s.split_whitespace().next() == Some(codes::FAMILY))
        .collect()
}

#[test]
fn archived_rounds_cover_the_whole_message() {
    let lines = schedules();
    assert_eq!(lines.len(), 6);
    for line in lines {
        let config = parse(&line).unwrap();
        let rounds = config.rounds();
        assert!(
            rounds
                .windows(2)
                .all(|w| w[0].geometry.k == w[1].geometry.message_len())
        );
        assert_eq!(rounds.last().unwrap().geometry.k, 256);
    }
}

#[test]
fn reject_truncated_schedule() {
    let line = schedules().pop().unwrap();
    let truncated = line.trim().rsplit_once('\t').unwrap().0;
    assert!(parse(truncated).is_err());
}

#[test]
fn batched_ood_and_folding_match_direct_products() {
    let line = schedules()
        .into_iter()
        .find(|s| s.split_whitespace().nth(1) == Some("16"))
        .unwrap();
    let shape = parse(&line).unwrap().rounds()[0].geometry;
    let table = values(shape.message_len(), 19);
    let points = values(7 * shape.log_k(), 33);
    let message = InterleavedMessage::new(&table, shape);
    // A single evaluation works before any commitment batch has been computed.
    let first = message.evaluate(&points[..shape.log_k()]);
    assert!(message.evaluate_many(&[]).is_empty());
    let replies = message.evaluate_many(&points);
    assert_eq!(first, &replies[..shape.fold_arity]);
    for (point, row) in points
        .chunks_exact(shape.log_k())
        .zip(replies.chunks_exact(shape.fold_arity))
    {
        let weight = row_mle(point);
        for (j, &answer) in row.iter().enumerate() {
            let expected: E = table
                .chunks_exact(shape.fold_arity)
                .zip(weight.as_slice())
                .map(|(r, &a)| r[j] * a)
                .sum();
            assert_eq!(answer, expected);
        }
    }
    let mix = values(shape.fold_arity, 91);
    let folded = message.fold(&mix);
    assert_eq!(folded.len(), shape.k);
    for (row, &actual) in table.chunks_exact(shape.fold_arity).zip(&folded) {
        assert_eq!(inner(&mix, row), actual);
    }
}

#[test]
fn equality_accumulation_matches_dense_weights() {
    for vars in [8, 13] {
        let terms: Vec<_> = (1..=5)
            .map(|i| (values(vars, 4 * i), E::from_repr(103 * i)))
            .collect();
        let mut computed = values(1 << vars, 8);
        let mut expected = computed.clone();
        for (p, s) in &terms {
            for (e, &w) in expected.iter_mut().zip(row_mle(p).as_slice()) {
                *e += *s * w;
            }
        }
        let points: Vec<_> = terms.iter().flat_map(|(p, _)| p.iter().copied()).collect();
        let scales: Vec<_> = terms.iter().map(|(_, s)| *s).collect();
        native::add_terms(&mut computed, &points, &scales);
        assert_eq!(computed, expected);
    }
}

#[test]
fn sumcheck_replay_and_residual_match() {
    for size in [256, 4096] {
        let mut message = values(size, 55);
        let mut weights = values(size, 1234);
        let sum = inner(&message, &weights);
        let mut reference_message = message.clone();
        let mut reference_weights = weights.clone();
        let mut prover = Transcript::new(b"sumcheck-test");
        let mut verifier = prover.clone();
        let (proof, point, residual) =
            sumcheck::sumcheck_prove(&mut prover, 4, &mut message, &mut weights, sum);
        // Independent scalar reference using Plonky3 for each round polynomial.
        for (sent, &gamma) in proof.iter().zip(point.iter().rev()) {
            let poly = p3_sumcheck::strategy::VariableOrder::Suffix
                .sumcheck_coefficients(&reference_message, &reference_weights);
            assert_eq!(*sent, [poly.c_a, poly.c_inf]);
            for table in [&mut reference_message, &mut reference_weights] {
                *table = table
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| pair[0] + gamma * (pair[1] + pair[0]))
                    .collect();
            }
        }
        assert_eq!(message, reference_message);
        assert_eq!(weights, reference_weights);
        assert_eq!(message.len(), size / 16);
        assert_eq!(inner(&message, &weights), residual);
        assert_eq!(
            sumcheck::sumcheck_accept(&mut verifier, &proof, sum),
            (point, residual)
        );
        assert_eq!(prover.challenge(), verifier.challenge());
    }
}

#[test]
fn wire_rejects_truncation_and_trailing_data() {
    let value = values(16, 314);
    let mut bytes = wire::encode(&value);
    assert_eq!(wire::decode::<Vec<E>>(&bytes).unwrap(), value);
    assert!(wire::decode::<Vec<E>>(&bytes[..bytes.len() - 1]).is_err());
    bytes.push(0);
    assert!(wire::decode::<Vec<E>>(&bytes).is_err());
}

#[test]
fn reserved_wire_fields_must_be_zero() {
    let fold = FoldProof {
        round: vec![[E::ONE, E::ZERO]],
    };
    let mut bytes = wire::encode(&fold);
    assert_eq!(wire::decode::<FoldProof>(&bytes).unwrap().round, fold.round);
    assert_eq!(&bytes[..4], &[0; 4]);
    bytes[0] = 1;
    assert!(wire::decode::<FoldProof>(&bytes).is_err());
    // Empty switch list with a single terminal opening. V1 requires its length.
    let mut proof = vec![0; 32];
    proof[12] = 1;
    assert!(wire::decode::<Proof>(&proof).is_ok());
    proof[4] = 1;
    assert!(wire::decode::<Proof>(&proof).is_err());
}

#[test]
fn reject_second_ood_batch() {
    let line = schedules().pop().unwrap();
    let mut fields: Vec<_> = line.split_whitespace().map(str::to_string).collect();
    let mut round: Vec<_> = fields[3].split(',').collect();
    round[11] = "1";
    fields[3] = round.join(",");
    assert!(parse(&fields.join("\t")).is_err());
}

#[test]
fn typed_configs_reproduce_the_archive() {
    for line in schedules() {
        let config = parse(&line).unwrap();
        let rebuilt = PcsConfig::new(config.num_variables(), config.rounds().to_vec()).unwrap();
        assert_eq!(config.plan(), rebuilt.plan());
        assert_eq!(config.label("weights"), rebuilt.label("weights"));
        let spaced = parse(&line.replacen('\t', "  ", 1)).unwrap();
        assert_eq!(config.rounds(), spaced.rounds());
        assert_ne!(config.label("weights"), spaced.label("weights"));
    }
}

#[test]
fn inconsistent_schedule_is_rejected_before_setup() {
    let config = parse(&schedules()[0]).unwrap();
    let mut rounds = config.rounds().to_vec();
    rounds[1].geometry.n *= 4; // An eightfold rate drop is not a supported switch.
    assert!(PcsConfig::new(config.num_variables(), rounds).is_err());
    let mut rounds = config.rounds().to_vec();
    rounds[0].geometry.fold_arity = 8;
    assert!(PcsConfig::new(config.num_variables(), rounds).is_err());
    if cfg!(backend = "projected") {
        assert!(PcsConfig::from_plan(config.plan(), None).is_err());
        assert!(PcsConfig::from_plan(config.plan(), Some(1)).is_err());
    }
}

#[test]
fn wire_rejects_mismatched_switch_counts() {
    // The openings column includes the terminal, the sumcheck column does not.
    let mut encoded = vec![0; 32];
    assert!(wire::decode::<Proof>(&encoded).is_err());
    encoded[12] = 1;
    let proof = wire::decode::<Proof>(&encoded).unwrap();
    assert_eq!(wire::encode(&proof), encoded);
    encoded[24] = 1;
    assert!(wire::decode::<Proof>(&encoded).is_err());
}

#[test]
fn field_bytes_match_the_wire_representation() {
    let elements = values(5, 93);
    assert_eq!(wire::field_bytes(&elements), &wire::encode(&elements)[4..]);
    assert_eq!(
        wire::decode::<Vec<E>>(&wire::encode(&elements)).unwrap(),
        elements
    );
}

#[test]
#[cfg(backend = "projected")]
fn projected_rounds_choose_their_own_rate_and_width() {
    let line = include_str!("../../benchmarks/paper/plans/optimized/projected-opt-24-16.tsv");
    let parse = |widths: &[usize]| PcsConfig::from_plan_with_widths(line, widths);
    let config = parse(&[25, 44, 63, 73]).unwrap();
    let rounds = config.rounds();
    assert_eq!(
        rounds
            .iter()
            .map(|r| r.geometry.rate_denominator())
            .collect::<Vec<_>>(),
        [16, 64, 256, 512]
    );
    let rebuilt = PcsConfig::new(24, rounds.to_vec()).unwrap();
    assert_eq!(rebuilt.plan(), config.plan());
    assert_eq!(rebuilt.label("tables"), config.label("tables"));
    assert!(config.label("tables").contains(":width25/44/63/73:"));
    let full = config.clone().with_projection_bits(128).unwrap();
    assert_eq!(full.plan(), config.plan());
    assert_eq!(
        full.label("tables"),
        config.label("tables").replace(":k64:", ":k128:")
    );
    let mut mixed = full.rounds().to_vec();
    mixed[1] = rounds[1];
    assert!(PcsConfig::new(24, mixed).is_err());
    assert_ne!(
        config.label("tables"),
        parse(&[25, 44, 64, 73]).unwrap().label("tables")
    );
    assert_eq!(
        parse(&[25]).unwrap().label("tables"),
        parse(&[25; 4]).unwrap().label("tables")
    );
    for invalid in [
        &[25, 44][..],
        &[25, 44, 63, 73, 80],
        &[25, 44, 1, 73],
        &[25, 44, 63, 257],
    ] {
        assert!(parse(invalid).is_err());
    }
    for log in ["4,5,", "4,90,"] {
        let bad_rate = line.replacen("4,6,", log, 1);
        assert!(PcsConfig::from_plan_with_widths(&bad_rate, &[25, 44, 63, 73]).is_err());
    }
}

#[test]
fn encoder_grid_is_separate_from_pcs_schedules() {
    let (plan, widths): (&str, &[usize]) = match codes::FAMILY {
        "elliptic" => (
            include_str!("../../benchmarks/encoding/rotated/plans/r2-EC-ARS-w14.tsv"),
            &[],
        ),
        "scalar-johnson-ood" => (
            include_str!("../../benchmarks/encoding/rotated/plans/r2-RS.tsv"),
            &[],
        ),
        "projected-self" => (
            include_str!("../../benchmarks/encoding/rotated/plans/r2-PRS-64-w13.tsv"),
            &[13],
        ),
        _ => unreachable!(),
    };
    let stage = RoundConfig::encoder_round(plan, widths).unwrap();
    assert_eq!(stage.geometry.rate_denominator(), 2);
    assert!(PcsConfig::from_plan_with_widths(plan, widths).is_err());
    assert!(RoundConfig::encoder_round(&format!("{plan} {plan}"), widths).is_err());
    assert!(RoundConfig::encoder_round(&plan.replacen("262144", "131072", 1), widths).is_err());
}

#[cfg(backend = "projected")]
#[test]
fn full_projection_matches_subfield_embedding_and_dense_rows() {
    use crate::CodeSetup;
    let options = OptimizationConfig::default();
    let _scope = Execution::enter(&options, Workers::One);
    for (line, width) in [
        (
            include_str!("../../benchmarks/paper/plans/weights128/projected-16-4.tsv"),
            13,
        ),
        (
            include_str!("../../benchmarks/paper/plans/weights128/projected-16-16.tsv"),
            25,
        ),
        // Last round has 81 random taps, spanning several 32-row FFT tiles.
        (
            include_str!("../../benchmarks/paper/plans/optimized/projected-opt-20-4.tsv"),
            82,
        ),
    ] {
        let config = PcsConfig::from_plan(line, Some(width))
            .unwrap()
            .with_projection_bits(128)
            .unwrap();
        let round = *config.rounds().last().unwrap();
        let n = round.geometry.n;
        let message: Vec<_> = (0..round.geometry.message_len())
            .map(|i| {
                E::from_repr((i as u128 + 17).wrapping_mul(0x9e3779b97f4a7c15123456789abcdef1))
            })
            .collect();
        let base: Vec<_> = (0..n * (width - 1))
            .map(|i| (i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15))
            .collect();
        let make = |words: Vec<u64>| {
            let bits = if words.len() == n * (width - 1) {
                64
            } else {
                128
            };
            let mut round = round;
            round.code = round.code.with_projection_bits(bits).unwrap();
            let code = CodeSetup::from_words(round.code_spec().unwrap(), words)
                .unwrap()
                .prepare(options);
            Stage {
                round,
                code: code.kernel,
                native_tree: false,
            }
        };
        let root = |stage: &Stage<true>| stage.commit_encoded(&message, || {}).0.roots()[0];
        let mut full: Vec<_> = base.iter().flat_map(|&x| [x, 0]).collect();
        let original = root(&make(base));
        assert_eq!(root(&make(full.clone())), original);
        for (i, x) in full.iter_mut().skip(1).step_by(2).enumerate() {
            *x = (i as u64 + 3).wrapping_mul(0xd6e8feb86659fd93);
        }
        let stage = make(full);
        let (changed, tree) = stage.commit_encoded(&message, || {});
        assert_ne!(changed.roots()[0], original);
        let indices: Vec<_> = (0..n).collect();
        let raw = stage.open_rows(&commitment::merkle_mmcs(), &tree, &indices);
        let rows = stage.code.decode_rows(&raw.values);
        for lane in 0..16 {
            let col: Vec<_> = message.iter().skip(lane).step_by(16).copied().collect();
            let dense = stage.code.evaluate(&col, &indices);
            assert!(rows.iter().skip(lane).step_by(16).copied().eq(dense));
        }
    }
}
