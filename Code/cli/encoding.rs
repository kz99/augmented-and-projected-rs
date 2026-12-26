//! The coordinator gives one waiting encoder at a time permission to start a trial.
use crate::{
    common::{number, options, pcs, projected_widths, report_weights},
    fixtures::{Fixture, shared_seeds},
};
use p3_field::PrimeCharacteristicRing;
use pcs::{
    E, RoundConfig, TowerLevel, WeightSource,
    codes::{Code, CodeSetup, LANES},
    worker_activity,
};
use std::time::{Duration, Instant};
use std::{
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

pub fn run(plan: &Path, trials: usize) -> io::Result<()> {
    let directory = env::var_os("PCS_WEIGHTS").map(PathBuf::from);
    let source = directory
        .as_deref()
        .map_or(WeightSource::None, WeightSource::Directory);
    let round = RoundConfig::encoder_round(&fs::read_to_string(plan)?, &projected_widths()?)?;
    let mut spec = round.code_spec()?;
    if let Some(bits) = number("PROX_PROJECTED_TAP_BITS") {
        spec = spec.with_projection_bits(bits as usize)?;
    }
    let setup = CodeSetup::new(spec, source)?;
    report_weights(setup.weight_digest().as_slice());
    let code = setup.prepare(options());
    drop(setup);
    check_transpose(&code);
    check_rows(&code);
    let variables = round.geometry.log_k() + round.geometry.fold_bits();
    for (trial, seed) in shared_seeds(trials).into_iter().enumerate() {
        if trial > 0 {
            let mut line = String::new();
            io::stdin().read_line(&mut line)?;
            if line.trim().parse::<usize>() != Ok(trial) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "unexpected trial",
                ));
            }
        }
        let fixture = Fixture::new(variables, trial, seed);
        let hash_first = trial % 2 == 0;
        let elapsed = measure(&code, &fixture.message, hash_first, trial == 0);
        if trial == 0 {
            println!("ready");
        } else {
            println!("{trial},{hash_first},{:.6}", elapsed.as_secs_f64() * 1000.);
        }
        io::stdout().flush()?;
    }
    eprintln!("peak_threads={}", worker_activity().1);
    Ok(())
}

/// The timed call uses the public encoder. Hashes, allocation and the
/// comparison with a full commitment all occur outside the timer.
fn measure(code: &Code, message: &[E], hash_first: bool, warmup: bool) -> Duration {
    let mut buffer = vec![E::ONE; code.spec().block_len() * LANES];
    let mut plain = || {
        let start = Instant::now();
        code.encode_interleaved_into(message, &mut buffer);
        start.elapsed()
    };
    let hashed = || code.commit_rows(message);
    let (elapsed, reference) = if hash_first {
        let reference = hashed();
        (plain(), reference)
    } else {
        (plain(), hashed())
    };
    assert!(buffer == reference.native_values());
    if warmup {
        assert_eq!(reference.root(), hashed().root());
        eprintln!("validated_root=true");
    }
    elapsed
}

pub fn check_transpose(code: &Code) {
    let input: Vec<_> = (0..code.spec().dimension())
        .map(|i| E::from_repr((i as u128 + 34) << 61))
        .collect();
    let n = code.spec().block_len();
    let indices = [0, n / 8, n / 2, n - 1];
    let scales = [E::ONE, E::from_repr(19), E::from_repr(45), E::from_repr(9)];
    let dot = |x: &[E], y: &[E]| -> E {
        assert_eq!(x.len(), y.len());
        x.iter().zip(y).map(|(&a, &b)| a * b).sum()
    };
    assert_eq!(
        dot(&input, &code.transpose(&indices, &scales)),
        dot(&code.evaluate(&input, &indices), &scales)
    );
}

fn check_rows(code: &Code) {
    let spec = code.spec();
    let message: Vec<_> = (0..spec.dimension() * LANES)
        .map(|i| E::from_repr((i as u128 + 17).wrapping_mul(0x9e3779b97f4a7c15123456789abcdef1)))
        .collect();
    let mut buffer = Vec::new();
    let rows = code.encode_interleaved_into(&message, &mut buffer);
    let indices: Vec<_> = (0..=256)
        .map(|i| i * (spec.block_len() - 1) / 256)
        .collect();
    for lane in [0, LANES - 1] {
        let col: Vec<_> = message.iter().skip(lane).step_by(LANES).copied().collect();
        let expected = code.evaluate(&col, &indices);
        assert!(indices.iter().map(|&i| rows.row(i)[lane]).eq(expected));
    }
    eprintln!("scalar_reference={}", 2 * indices.len());
}
