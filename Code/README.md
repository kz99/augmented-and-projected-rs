# Linear codes and Ligerito polynomial commitments

Three packages share a single Ligerito implementation. Each builds a benchmark executable and a standalone verifier for one code family. The protocols open one multilinear evaluation over the 128-bit binary field. The schedules fold 16 ways and stop at 256 symbols. The base schedules halve the rate at each switch. The optimized projected schedules can also quarter it. Each stage uses one out-of-domain batch and zero agreement loss.

| Runner name | Code | Transform | Code-specific work |
|---|---|---|---|
| rs | Ordinary RS | [Additive FFT](protocols/rs/canonical_fft.hpp) | Sparse query evaluation and transposed weights |
| elliptic | Elliptic Aug-RS | [Elliptic FFT](native/include/elliptic_fft.hpp) | Window parities and corrections |
| projected, projected-opt | Projected RS and PRS* | [Elliptic FFT](native/include/elliptic_fft.hpp) | Striped layout, projection weights and row decoding |

## Start here

Run the commands below from `Code/`. To follow one encoding from Rust into C++, start with the projected RS example below.

1. [`CodeSpec`](src/codes/spec.rs) sets the message length, codeword length and window parameters.
2. [`CodeSetup`](src/codes/weights.rs) fixes the public weights. Two independent random setups generally give different codes, even with the same dimensions.
3. [`prepare`](src/codes/mod.rs) builds a reusable encoder. Changing the worker count here leaves the code unchanged.
4. [`Code::encode`](src/codes/mod.rs) calls [`Kernel::encode_one`](src/codes/kernel.rs). For projected RS this calls [`projected_encode_one`](protocols/projected/verifier.cpp) in C++. The PCS uses the [16-column encoder](protocols/projected/encoder.cpp) for the same map.

The three Cargo packages share [one Rust library](src/lib.rs). The [build script](native/build.rs) selects the family and compiles its C++ routines. The [command-line programs](cli) use this library to run benchmarks and verify saved proofs. For the searchable Rust API, run `cargo doc --locked --no-deps --lib -p pcs-projected --open`.

## Use a code independently

The [standalone example](examples/encoders/src/main.rs) links all three families in one program. Its [Cargo manifest](examples/encoders/Cargo.toml) disables the default `pcs` feature. This leaves out the Merkle trees, sumcheck, transcripts and proof handling. Run it on Apple silicon with Xcode command line tools and Rust 2024.

~~~sh
cargo run --release --locked -p encoders
~~~

Here is a rate-1/4 projected code. Each symbol combines 13 consecutive evaluations. The leading coefficient is one and the other 12 weights per position are sampled once in the 64-bit subfield. The messages and codewords use the full 128-bit field.

~~~rust
use pcs_projected::{CodeConfig, CodeSetup, CodeSpec, E, TowerLevel, WeightSource};

fn main() -> std::io::Result<()> {
    let spec = CodeSpec::new(4096, 16384, CodeConfig::Projected { width: 13 })?;
    let setup = CodeSetup::new(spec, WeightSource::Random { save_to: None })?;
    let code = setup.prepare(Default::default());

    let message: Vec<E> = (0..4096).map(E::from_repr).collect();
    let word = code.encode(&message);
    let indices = [0, 127, 16383];
    assert_eq!(code.evaluate(&message, &indices), indices.map(|i| word[i]));
    Ok(())
}
~~~

In Rust, `&message` borrows the vector for the call. The parameter type `&[E]` means a read-only slice of field elements. Here `E` is our name for Plonky3’s `Ghash128`, and importing `TowerLevel` makes `E::from_repr` available. The `?` after each constructor returns early if setup fails.

The [same interface](src/codes/mod.rs) works for RS and elliptic Aug-RS. A scalar message has `k` symbols and a codeword has `n`. Both lengths are powers of two with `256 ≤ k ≤ 2^20` and `2k ≤ n ≤ 2^24`. The code checks the transform geometry. Decoding bounds require a separate argument.

- `encode` returns the codeword in logical order. `evaluate` reads a strictly increasing list of positions. `transpose` returns the weighted sum of the corresponding generator rows.
- `evaluate_lifted` encodes the tensor product of a shorter message and the equality weights at a point, at the requested positions. `evaluate_lifted_sum` computes a weighted sum directly. The last coordinate corresponds to the low index bit.
- `encode_interleaved` maps a row-major matrix of size `k × 16` to one of size `n × 16`. For repeated calls, pass a reusable vector to `encode_interleaved_into`. Its view exposes logical rows via `row(i)` and the native storage via `native_values()`. PRS stores striped rows in a different basis. The timed call leaves them in that layout.

Use `Code::new(spec, source, options)` as a shortcut for setup followed by preparation. `CodeSetup::from_words` accepts native weights in row-major order. RS uses no weights. Aug-RS uses two limbs per window entry. PRS uses one limb per nonleading tap by default, or two with `spec.with_projection_bits(128)?`. Two-limb values are low limb first. For an existing PCS, `public.code_setup(i)` returns the exact map used at round `i`, indexed from zero. See [the independent tests](tests/code_api.rs).

## Read the protocol

Start with [the prover](src/pcs/prover.rs) and [the verifier](src/pcs/verifier.rs). They visit the same adjacent pairs of rounds in the same order. For an example that runs without the benchmark harness, see [the public API test](tests/public_api.rs).

1. **Commit.** Encode the interleaved message and hash each completed row. Observe the Merkle root, draw the OOD points, then observe the replies. Each point has one reply per interleave. The [interleaved message](src/pcs/interleaved.rs) borrows the original symbols for both evaluation and folding.
2. **Open the parent.** Split the evaluation point into a column point and a row point. The prover sends the individual evaluations at the column point. The verifier checks their multilinear combination at the row point against the claimed value. Both sides derive the same folding weights.
3. **Switch codes.** Commit to the next encoding before sampling positions in the previous one. Authenticate those rows and combine them with the OOD replies and the incoming claim. Run sumcheck and carry a single residual to the next switch. A [SwitchProof](src/pcs/proof.rs) groups the next commitment, the current row opening and the sumcheck messages.
4. **Finish.** Reveal the terminal message. The verifier evaluates the inherited linear claims after the remaining folds and checks the final OOD replies and Merkle openings.

[claims.rs](src/pcs/claims.rs) shares one flat batch of evaluation points and scales between the prover and verifier. The prover builds a weight vector with the transpose of the encoding map. The verifier evaluates its contribution on the terminal message and the remaining challenges. [transcript.rs](src/pcs/transcript.rs) defines the shared order of messages and challenges. [proof.rs](src/pcs/proof.rs) lists the public fields and [wire.rs](src/pcs/wire.rs) preserves the v1 byte order, including reserved zero lengths.

## Use the PCS library

The [16-variable PRS plan](benchmarks/paper/plans/projected-16-4.tsv) starts with the same dimensions as the scalar example. Arrange the 65,536 symbols in 4,096 rows of 16. Column `j` consists of the entries `message[16*i + j]` as `i` varies. Encoding all columns gives 16,384 Merkle leaves of 16 symbols each.

| Round | Message shape | Encoded shape | Rate | OOD points | Query draws |
|---|---|---|---|---|---|
| First | 4,096 × 16 | 16,384 × 16 | 1/4 | 7 | 62 |
| Second | 256 × 16 | 2,048 × 16 | 1/8 | 7 | 44 |

Each fold combines the 16 entries of each message row into one symbol. The first leaves 4,096 symbols, which we reshape for the second round. The second leaves 256 symbols, which the proof reveals. Each round sends 7 × 16 OOD replies. Query draws use replacement, so the proof opens each distinct row once.

The v1 plan stores the dimensions and sample counts. Supply the projection width separately as `Some(13)`. For an irregular PRS* schedule, use `PcsConfig::from_plan_with_widths` with one width per round. Ordinary RS and elliptic Aug-RS use `None` with `from_plan`.

~~~rust
use pcs_projected::{
    E, OptimizationConfig, PcsConfig, TowerLevel, WeightSource, evaluate, setup,
    prover_preprocessing, verifier_preprocessing,
};

fn main() -> std::io::Result<()> {
    let plan = std::fs::read_to_string("benchmarks/paper/plans/projected-16-4.tsv")?;
    let config = PcsConfig::from_plan(&plan, Some(13))?;
    let public = setup(config, WeightSource::Random { save_to: None })?;
    let prover = prover_preprocessing(&public, OptimizationConfig::default());
    let verifier = verifier_preprocessing(&public, OptimizationConfig::default());
    drop(public);

    let message: Vec<_> = (0..1u128 << 16).map(E::from_repr).collect();
    let point = vec![E::from_repr(7); 16];
    let value = evaluate(&message, &point);
    let (commitment, state) = prover.commit(&message);
    let proof = state.open(&point, value);
    assert!(verifier.verify(&commitment, &point, value, &proof));
    Ok(())
}
~~~

Both roles use the same `public` parameters. For an existing setup use `WeightSource::Directory(path)`. Ordinary RS also accepts `WeightSource::None`. A prover can verify with its existing plan. A standalone verifier has its own plan and skips prover preprocessing.

The commitment state borrows its prover and the original message. Calling `state.open(&point, value)` consumes the state. The existing `prover.open(state, &point, value)` entry point also works with the originating prover.

### Migrating Rust callers

The v1 files and command-line interface are unchanged. Code that accesses the Rust types directly needs these updates.

| Previous API | Current API |
|---|---|
| `E::from_bits(x)`, `x.bits()` | Import the re-exported `TowerLevel` trait and use `E::from_repr(x)`, `x.to_repr()` on Plonky3’s `Ghash128`. |
| `round.k`, `round.n`, `round.fold` | Use `round.geometry.k`, `round.geometry.n` and `round.geometry.fold_arity`. The geometry also provides `log_k()`, `fold_bits()` and `rate_denominator()`. |
| `proof.subsequent[i]`, `proof.openings[i]`, `proof.folds[i]` | Read `next_commitment`, `opening` and `sumcheck` from `proof.switches[i]`. The final opening is `proof.terminal_opening`. |
| `Encoder::from_plan`, `Encoder::measure` | Prepare a `Code` and time `encode_interleaved_into`. The [benchmark CLI](cli/encoding.rs) reads archived plans and checks the result. |
| `OptimizationConfig::ood_tile_log` | Remove this setting. One factored evaluation kernel handles every batch size. |

### Configuration

- [PcsConfig](src/pcs/config.rs) holds the variable count and a sequence of `RoundConfig` values. Each `round.geometry` groups the dimension `k`, block length `n` and folding factor. The message is a matrix of `k` rows and `fold_arity` columns. Its rate is `k/n` after interleaving. The round also specifies query and OOD counts, list metadata and a `CodeConfig`. The projected width and augmented window geometry are code parameters.
- Use `PcsConfig::new(num_variables, rounds)` for typed parameters or `PcsConfig::from_plan` for a trusted archived schedule. [The v1 adapter](src/pcs/config/v1.rs) retains the original schedule text because whitespace participates in the transcript. The shape checks enforce the supported folding and rate pattern. They do not establish decoding or soundness bounds for a new choice of parameters.
- `OptimizationConfig` controls execution. Choose `Workers::One` or `Workers::Eight`, FFT and window tiling, striped storage, tree construction and optional cached tables here. Projection strips control memory layout. They are independent of projection width. The library defaults to serial execution. The benchmark uses the [benchmark configuration](benchmarks/config.json) for prover settings. Both Python entry points default to one verifier worker. Select a different verifier budget with `--verifier-workers`.
- The [catalog](benchmarks/catalog.py) derives plans, weight files and native options from one configuration. [The CLI adapter](cli/common.rs) maps those options to Rust. The benchmark runner, reports and certificate checks share [one parser for the plan columns](benchmarks/plan.py). The library and native kernels take explicit settings. Worker threads inherit the settings of the current operation.

## Reproduce the tables and figure

Run `python3 -B reproduce.py --out reports` from `Code/` to regenerate the LaTeX rows, Pareto figure, CSV summaries and numerical examples. The [reproduction guide](benchmarks/README.md#reproduce-the-paper) describes the reports. By default, the script reads the archive and runs no new timings. For fresh data from both sweeps below, use `python3 -B reproduce.py --measurements pcs-results --encoding encoding-results --out new-reports`. Each destination must be new.

## Run the benchmarks

Use Apple silicon, Xcode command line tools, Python 3.9 or newer and Rust with edition 2024 support. The native kernels use ARM intrinsics and CommonCrypto. All three packages share the [root lockfile](Cargo.lock) and [pinned Plonky3 snapshot](vendor/README.md).

~~~sh
python3 -B build.py
python3 -B run.py
python3 -B run.py projected --variables 20 --rate 1/4 --trials 15
python3 -B run.py --all-cases --out pcs-results
python3 -B run.py --encoding --out encoding-results
~~~

Run these commands in the project root. Add --offline to the build or check command when the Cargo cache is populated. To rebuild one pair of executables, run `python3 -B build.py elliptic`.

The default smoke test runs one message per profile at 16 variables and rate 1/4. Each complete sweep uses 15 timed messages per configuration and saves the raw measurements and summary in a new directory. The [paper results](benchmarks/paper/README.md) cover all 24 configurations of RS, ARS, PRS and PRS* with the current list bounds. The [fold tables](benchmarks/paper/folds.tex) include every projection width, rate and query count. The complete sweep covers 16, 20 and 24 variables at initial rates 1/4 and 1/16. Each block uses eight prover workers, an excluded warmup with rejection checks, and 1–15 timed trials. Large cases require several GiB of temporary storage and memory. Default replay checks every non-timing column against the recorded fixtures. It leaves the [published measurements](benchmarks/paper/summary.csv) unchanged.

For the tables and Pareto chart from your PCS sweep, run `python3 -B benchmarks/paper/audit.py --quick --measurements pcs-results --out pcs-reports`. Omitting `--measurements` regenerates the published results. For Tables 6–8 and both introductory examples, run `python3 -B -m benchmarks.parameters --encoding encoding-results --out code-tables`. Omit `--encoding encoding-results` to compute only the mathematical parameters.

The [encoding benchmarks](benchmarks/encoding/README.md) cover the three code parameter tables and the matched RS baselines. For a single rate, run `python3 -B run.py --encoding --rate 1/4 --out quarter`. Either encoding command builds missing default executables on a fresh checkout and writes medians and ratios to `summary.csv` in the new directory.

### Run optimized projected RS

PRS* starts with the same code as PRS and uses rates and widths optimized for proof size at subsequent folds. It uses the standard PRS executable, prover, verifier and proof format. The [six plans](benchmarks/paper/plans/optimized) specify the block lengths, queries and OOD samples. The [width schedules](benchmarks/config.json) give the projection width in round order, including the leading coefficient. All six use 64-bit projection weights.

~~~sh
python3 -B run.py projected-opt --variables 20 --rate 1/4 --trials 15
python3 -B run.py projected-opt --all-cases --trials 15
python3 -B run.py projected-opt --export prs-opening
python3 -B verify.py projected-opt prs-opening
~~~

For example, the rate 1/4 plan at 20 variables uses rates 1/4, 1/16 and 1/64 with widths 13, 64 and 82. In Rust, call `PcsConfig::from_plan_with_widths(&plan, &[13, 64, 82])?` or supply each round's `CodeConfig::Projected { width }` directly to `PcsConfig::new`. Each round uses its own dimension and block length. A constant width retains the original transcript label. A varying schedule binds all widths in order.

### Compare projection weights

The default projected run uses the [current 64-bit schedules](benchmarks/paper/plans). The 128-bit control with `--fixed-queries` uses the same query counts. Select 128-bit weights to use the [full-field schedules](benchmarks/paper/plans/weights128). The comparison keeps all folding factors, widths, rates, messages and evaluation points fixed. See the [full-field certificates](benchmarks/paper/weights128.csv) for the comparison.

~~~sh
python3 -B benchmarks/projected_weights.py
python3 -B run.py projected --weight-bits 128 --variables 24 --rate 1/4 --trials 15
python3 -B run.py projected --weight-bits 128 --fixed-queries --variables 24 --rate 1/4 --trials 15
~~~

Use the same flags for the standalone verifier. In Rust select a matching trusted schedule and call `PcsConfig::from_plan(&plan, Some(width))?.with_projection_bits(128)?`. Each round stores its width and weight field in `CodeConfig::Projected` (64 bits) or `CodeConfig::Projected128` (128 bits). Use `config.rounds()[i].code_spec()?` for the standalone specification and `public.code_setup(i)` to reuse the sampled weights.

The v1 transcript binds one weight field across all rounds and the digest of each weight table. A schedule certified for full-field weights requires that field. The v1 plan by itself does not carry the weight field or certify its list bound.

## Verify in a separate process

Select one case and a new directory for the first timed opening.

~~~sh
python3 -B run.py projected --variables 16 --rate 1/4 --export opening
python3 -B verify.py projected opening --variables 16 --rate 1/4 --show-setup
~~~

The export contains `point.bin`, `value.bin`, `commitment.bin` and `proof.bin`. The first two specify the evaluation claim. The verifier checks the claim against the supplied commitment. Applications must separately identify the commitment and claim they expect. The export omits the message, seeds, Merkle tree and all prover scratch.

[verify.py](verify.py) selects the trusted plan from [config.json](benchmarks/config.json) and recreates the archived public tables by default. The verifier needs no archived messages or trial records. For a fresh setup, explicitly select the trusted weights from that setup.

~~~sh
python3 -B run.py elliptic --random-setup --export fresh
python3 -B verify.py elliptic fresh --weights fresh/weights
~~~

Only use `--weights` with tables you trust independently of the proof. The example uses the tables just generated locally. The verifier never auto-selects tables from an opening. The standalone setup timer covers loading and binding tables and creating native plans. Recreating fixture files, starting the process and reading the opening files are outside both timers. The verification timer includes decoding the commitment and proof. The public byte count reports the raw weight tables, excluding derived FFT tables and scratch memory.

## Public weights and setup

For a new draw of the public code, run either command below.

~~~sh
python3 -B run.py elliptic --random-setup --show-setup
python3 -B run.py projected --random-setup --show-setup
~~~

Each weighted round samples one independent table from the operating system. The prover and verifier use the same table for every trial in that run. The message and evaluation point still come from the archived seeds. The runner prints each table’s byte count and digest with `--show-setup`. With `--export`, fresh weights are saved in a separate `weights/` subdirectory. Otherwise they are discarded. Omit `--random-setup` for reproducible replay.

[Shared setup](src/pcs/setup.rs) hashes each table into the transcript label. The benchmark also validates the encoder against the transpose before the first commitment. The standalone verifier skips that prover check. The setup log reports the stage dimension and elapsed milliseconds for each operation. The two elliptic FFT plans share [field conversions](native/include/field_extension.hpp) and [orbit construction](native/include/elliptic_orbit.hpp). The ordinary RS plan builds its [additive basis](protocols/rs/encoder.cpp) separately. All setup is excluded from prover and verifier time.

- **Elliptic Aug-RS** uses one 128-bit coefficient per window entry. [The plan](protocols/elliptic/plan.cpp) normalizes the weights once. `prover_preprocessing` optionally caches pair products for overlapping windows. `verifier_preprocessing` selects the evaluation strategy and optionally builds the terminal generator matrix. Both functions use the normalized weights in the plan. Standalone verification skips the prover tables and uses the scalar transform for terminal lookup construction.
- **Projected RS** fixes the leading coefficient at one and samples the remaining `width - 1` coefficients per row in the 64-bit subfield by default. The full-field option samples each coefficient in the 128-bit field using two consecutive native 64-bit limbs. Both sides read the table directly. [The FFT plan](protocols/projected/plan.hpp) builds twiddles for both roles. Only the prover builds the denominator multipliers. The verifier still needs the public tap table. The encoder applies the projection while completing FFT subtrees. There is no separate weight preprocessing.
- **Ordinary RS** uses an additive FFT and no public weights. Random setup leaves this baseline unchanged.

New weights change the transcript and can change the number of distinct Merkle openings. With random setup the runner checks verification, schedule, public table sizes, input fixtures and rejection tests. Exact commitment and proof digests and proof lengths are checked in deterministic replay. A successful run checks implementation behavior. The list bounds remain conditional as described in the [benchmark notes](benchmarks/README.md).

## Check a change

The [encoder property tests](tests/code_api.rs) run 24 seeded cases per family. They check linearity, selected positions, the transpose identity, lifted evaluations and all 16 interleaved columns. A case’s seed determines the public weights and messages. These small examples exercise the implementation without making list-decoding claims.

To run just those tests, use `cargo test --locked --release --workspace --test code_api properties`.

Each Rust `unsafe` block has a `SAFETY` comment explaining the assumptions on layout, lifetime or buffer lengths. Clippy flags undocumented blocks in the library. To check the Rust code and API documentation, run both commands with and without `--no-default-features`.

~~~sh
cargo clippy --locked --workspace --all-targets --no-deps
RUSTDOCFLAGS="-D missing_docs -D warnings" cargo doc --locked --workspace --lib --no-deps
~~~

To check the implementation and benchmark records, run the local suite. The second command also replays the timed proofs.

~~~sh
python3 -B check.py --offline
python3 -B check.py --offline --replay
~~~

The first command checks the dependency pin, runs the Rust tests with and without the PCS feature and runs a [standalone FFT test](tests/elliptic_fft.cpp). The public API tests compare serialized commitments and proofs under serial and parallel tuning and verify them with independently constructed plans. It also checks the trial hashes, stored certificate integers, code parameters and published reports. Add `--full-lists` to recompute the projected list bounds. The second command additionally rebuilds both executables per family, checks standalone verification and rejection after changing each public file, and replays all 360 timed proofs across 24 configurations. See the [benchmark notes](benchmarks/README.md) for the measurement method and conditional soundness target.

## Where to make changes

| Task | Starting point |
|---|---|
| Trace a code switch | [prover.rs](src/pcs/prover.rs), [verifier.rs](src/pcs/verifier.rs), [claims.rs](src/pcs/claims.rs) and [sumcheck.rs](src/pcs/sumcheck.rs) |
| Follow a commitment and its openings | [commitment.rs](src/pcs/commitment.rs), [interleaved.rs](src/pcs/interleaved.rs) and [multilinear.rs](src/pcs/multilinear.rs) |
| Change a projected code schedule | [Schedule parameters](benchmarks/config.json), [catalog](benchmarks/catalog.py) and [profile selection](settings.py) |
| Change a code implementation | [Code API](src/codes/mod.rs), [Rust backends](src/codes) and [native code families](protocols) |
| Change elliptic FFTs | [Orbit](native/include/elliptic_orbit.hpp), [domain](native/include/fft_domain.hpp), [forward](native/include/elliptic_fft.hpp), [transpose](native/include/transpose_fft.hpp) and [folded evaluation](native/include/folded_fft.hpp) |
| Change shared native kernels | [Arithmetic](native/arithmetic.cpp), [multilinear weights](native/multilinear.cpp), [OOD evaluation](native/ood.cpp) and [sumcheck](native/sumcheck.cpp) |
| Change hashing or parallel execution | [Row hashing](native/include/row_hash.hpp), [hashing](native/hash.cpp), [worker pool](native/workers.hpp) and [execution scope](src/execution.rs) |
| Reproduce timings | [Benchmark client](cli/benchmark.rs), [fixtures](cli/fixtures.rs), [standalone verifier](cli/verify.rs), [runner](run.py) and [measurement notes](benchmarks/README.md) |

The benchmark client measures commitment and opening through serialization. The parent encoding interval ends after leaf hashing and before the internal Merkle layers. Verification includes decoding the commitment and proof. Preprocessing and fixture creation are outside those intervals. These are research implementations. The measured configurations and conditional bounds are documented in the benchmark archive.

## License

The original software and its documentation are available under the [MIT license](../LICENSE). The vendored copies of [Plonky3](vendor/Plonky3/LICENSE-MIT) ([Apache 2.0 alternative](vendor/Plonky3/LICENSE-APACHE)) and [BLAKE3](vendor/blake3/LICENSE) retain their own licenses.
