//! Exercise each encoder without a commitment, transcript or schedule.
#[cfg(backend = "elliptic")]
use pcs_elliptic as library;
#[cfg(backend = "projected")]
use pcs_projected as library;
#[cfg(backend = "rs")]
use pcs_rs as library;

use library::codes::{
    CodeConfig, CodeSetup, CodeSpec, E, LANES, OptimizationConfig, TowerLevel, WeightSource,
    Workers,
};
use p3_field::PrimeCharacteristicRing;

fn config() -> CodeConfig {
    #[cfg(backend = "rs")]
    return CodeConfig::ReedSolomon;
    #[cfg(backend = "projected")]
    return CodeConfig::Projected { width: 13 };
    #[cfg(backend = "elliptic")]
    return CodeConfig::Augmented {
        checks: 128,
        spacing: 14,
        window: 30,
        stride: 2,
        dimension: 17,
    };
}

fn sample(i: usize) -> E {
    E::from_repr((i as u128 + 23).wrapping_mul(0x9e3779b97f4a7c15123456789abcdef1))
}
fn dot(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}
fn expand(terminal: &[E], point: &[E]) -> Vec<E> {
    let mut values = terminal.to_vec();
    for &p in point {
        values = values
            .iter()
            .flat_map(|&x| [x * (E::ONE + p), x * p])
            .collect();
    }
    values
}

#[test]
fn independent_encoder_matches_rows_adjoint_and_lifts() {
    for k in [256, 512] {
        let n = 4 * k;
        let spec = CodeSpec::new(k, n, config()).unwrap();
        #[cfg(backend = "projected")]
        let spec = spec
            .with_projection_bits(if k == 256 { 64 } else { 128 })
            .unwrap();
        let setup = CodeSetup::new(spec, WeightSource::Random { save_to: None }).unwrap();
        let words = setup
            .weight_bytes()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&b| u64::from_ne_bytes(b))
            .collect();
        let code = CodeSetup::from_words(spec, words)
            .unwrap()
            .prepare(OptimizationConfig::default());
        let parallel = setup.prepare(OptimizationConfig {
            workers: Workers::Eight,
            tensor_verify: true,
            ..Default::default()
        });
        drop(setup);
        let input: Vec<_> = (0..k * LANES).map(sample).collect();
        let matrix = parallel.encode_interleaved(&input);
        assert_eq!(matrix.len(), n * LANES);
        let indices = [0, 1, 2, k - 1, k, k + 1, n - 1];
        let weights: Vec<_> = (7..7 + indices.len()).map(sample).collect();
        for lane in [0, 7, 15] {
            let message: Vec<_> = input.iter().skip(lane).step_by(LANES).copied().collect();
            let dense = code.encode(&message);
            assert_eq!(dense.len(), n);
            assert!(
                matrix
                    .iter()
                    .skip(lane)
                    .step_by(LANES)
                    .copied()
                    .eq(dense.iter().copied())
            );
            let selected = code.evaluate(&message, &indices);
            assert!(selected.iter().copied().eq(indices.map(|i| dense[i])));
            assert_eq!(
                dot(&message, &code.transpose(&indices, &weights)),
                dot(&selected, &weights)
            );
            assert!(code.evaluate(&message, &[]).is_empty());
            assert_eq!(code.transpose(&[], &[]), E::zero_vec(k));
            for point in [&[][..], &[sample(1), sample(2)][..]] {
                let terminal = &message[..k >> point.len()];
                let expanded = expand(terminal, point);
                let values = code.evaluate(&expanded, &indices);
                assert_eq!(parallel.evaluate_lifted(terminal, point, &indices), values);
                for plan in [&code, &parallel] {
                    assert_eq!(
                        plan.evaluate_lifted_sum(terminal, point, &indices, &weights),
                        dot(&values, &weights)
                    );
                }
            }
        }
    }
}
#[test]
fn invalid_shapes_and_weight_counts_are_rejected() {
    assert!(CodeSpec::new(256, 256, config()).is_err());
    assert!(CodeSpec::new(257, 1024, config()).is_err());
    assert!(CodeSpec::new(256, 1025, config()).is_err());
    let spec = CodeSpec::new(256, 1024, config()).unwrap();
    assert!(CodeSetup::from_words(spec, vec![1]).is_err());
    assert!(spec.with_projection_bits(96).is_err());
    if !matches!(config(), CodeConfig::ReedSolomon) {
        assert!(CodeSetup::new(spec, WeightSource::None).is_err());
    }
}

// Each case has its own seed, including the public weights. Replaying one
// case therefore needs neither archived tables nor an earlier RNG state.
mod properties {
    use super::*;
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    fn random_case(seed: u64) -> (StdRng, CodeSetup) {
        let mut rng = StdRng::seed_from_u64(seed);
        // Include one matrix large enough for the 64-strip PRS implementation.
        let (k, n) = if seed == 23 {
            (4096, 32768)
        } else {
            let k = 1 << rng.random_range(8..=10);
            (k, k << rng.random_range(1..=3))
        };
        let (family, words) = match config() {
            CodeConfig::ReedSolomon => (CodeConfig::ReedSolomon, 0),
            CodeConfig::Augmented { .. } => {
                let checks = k / 2;
                let spacing = rng.random_range(1..=n / checks);
                let window = spacing + rng.random_range(1..=24);
                let code = CodeConfig::Augmented {
                    checks,
                    spacing,
                    window,
                    stride: rng.random_range(1..=2),
                    dimension: window - spacing + 1,
                };
                (code, 2 * checks * window)
            }
            CodeConfig::Projected { .. } | CodeConfig::Projected128 { .. } => {
                let width = rng.random_range(2..=32);
                let bits = if seed % 2 == 1 { 128 } else { 64 };
                let code = CodeConfig::Projected { width }
                    .with_projection_bits(bits)
                    .unwrap();
                (code, n * (width - 1) * (bits / 64))
            }
        };
        let spec = CodeSpec::new(k, n, family).unwrap();
        let table = (0..words).map(|_| rng.random()).collect();
        (rng, CodeSetup::from_words(spec, table).unwrap())
    }

    fn symbols(rng: &mut StdRng, len: usize) -> Vec<E> {
        (0..len).map(|_| E::from_repr(rng.random())).collect()
    }

    #[test]
    fn randomized_encoding_identities() {
        for seed in 0..16 {
            let (mut rng, setup) = random_case(seed);
            let k = setup.spec().dimension();
            let n = setup.spec().block_len();
            let code = setup.prepare(OptimizationConfig {
                workers: if seed % 4 < 2 {
                    Workers::One
                } else {
                    Workers::Eight
                },
                tensor_verify: seed % 4 >= 2,
                ..Default::default()
            });
            let case = format!("seed {seed}, {:?}", setup.spec());

            // A random combination tests scalar multiplication
            // in the full field even when the projection weights are smaller.
            let x = symbols(&mut rng, k);
            let y = symbols(&mut rng, k);
            let alpha = E::from_repr(rng.random());
            let combined: Vec<_> = x.iter().zip(&y).map(|(&a, &b)| a + alpha * b).collect();
            let cx = code.encode(&x);
            let cy = code.encode(&y);
            let word = code.encode(&combined);
            for i in 0..n {
                assert_eq!(word[i], cx[i] + alpha * cy[i], "linearity at {i}, {case}");
            }

            let mut indices: Vec<usize> = (0..rng.random_range(1..=64))
                .map(|_| rng.random_range(0..n))
                .collect();
            indices.sort_unstable();
            indices.dedup();
            let weights = symbols(&mut rng, indices.len());
            let selected: Vec<_> = indices.iter().map(|&i| word[i]).collect();
            assert_eq!(
                code.evaluate(&combined, &indices),
                selected,
                "queries, {case}"
            );
            assert_eq!(
                dot(&combined, &code.transpose(&indices, &weights)),
                dot(&selected, &weights),
                "adjoint, {case}"
            );

            // Use a dense scalar encoding as the reference for a factored message.
            let depth = match seed {
                0 => 0,
                1 => k.ilog2() as usize,
                _ => rng.random_range(1..k.ilog2() as usize),
            };
            let point = symbols(&mut rng, depth);
            let terminal = symbols(&mut rng, k >> depth);
            let dense = code.encode(&expand(&terminal, &point));
            let expected: Vec<_> = indices.iter().map(|&i| dense[i]).collect();
            assert_eq!(
                code.evaluate_lifted(&terminal, &point, &indices),
                expected,
                "lift, {case}"
            );
            assert_eq!(
                code.evaluate_lifted_sum(&terminal, &point, &indices, &weights),
                dot(&expected, &weights),
                "weighted lift, {case}"
            );
        }
    }

    #[test]
    fn every_interleaved_column_matches_scalar_encoding() {
        let mut buffer = Vec::new();
        for seed in 16..24 {
            let (mut rng, setup) = random_case(seed);
            let k = setup.spec().dimension();
            let n = setup.spec().block_len();
            let scalar = setup.prepare(Default::default());
            let batch = setup.prepare(OptimizationConfig {
                projection_strips: 64,
                workers: Workers::Eight,
                ..Default::default()
            });
            let message = symbols(&mut rng, k * LANES);
            let rows = batch.encode_interleaved_into(&message, &mut buffer);
            let mut reference = vec![[E::ZERO; LANES]; n];
            for j in 0..LANES {
                let column: Vec<_> = message.iter().skip(j).step_by(LANES).copied().collect();
                let word = scalar.encode(&column);
                assert_eq!(word.len(), n);
                for (row, symbol) in reference.iter_mut().zip(word) {
                    row[j] = symbol;
                }
            }
            for (i, expected) in reference.iter().enumerate() {
                assert_eq!(
                    &rows.row(i),
                    expected,
                    "seed {seed}, row {i}, {:?}",
                    setup.spec()
                );
            }
        }
    }
}
