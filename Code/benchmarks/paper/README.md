# Section 5 benchmarks

Each proof opens one multilinear evaluation over the 128-bit binary field. Every fold combines 16 rows, uses one OOD batch and incurs no agreement loss. We stop at 256 symbols. ARS, PRS and RS halve the rate at each switch. Both PRS profiles use 64-bit weights, with first-stage widths 13 and 25 at rates 1/4 and 1/16. PRS keeps its width fixed. PRS* uses a schedule of rates and widths optimized for proof size.

We used an Apple M2 Pro with 32 GB of RAM. The prover used eight workers and the verifier used one. Each row reports the median over the same 15 random messages and evaluation points per size, with one excluded warmup. Only the first accepted pass contributes to the paper. We add commitment and opening time within each trial before taking the median, and likewise for proof size. Timings exclude setup and preprocessing.

We ran one configuration at a time. We waited for at least 80% median CPU idle over 30 seconds before starting the sweep. We monitored other CPU activity, compilation and paging independently of the timings. The [load log](load-checks.csv) records each attempt, including any blocks repeated because of interference. CPU usage is expressed as a percentage of one core, apart from the initial idle fraction, which covers the whole machine.

| Symbols | Rate | Code | Prover (ms) | Verifier (ms) | Proof (KiB) | Queries | OOD per row |
|---:|---:|:---|---:|---:|---:|:---|:---|
| 2^16 | 1/4 | ARS | 2.23 | 0.312 | 52.99 | 55/42 | 12/9 |
| 2^16 | 1/4 | PRS | 2.36 | 0.221 | 54.84 | 62/44 | 7/7 |
| 2^16 | 1/4 | PRS* | 2.63 | 0.252 | 51.21 | 62/31 | 7/7 |
| 2^16 | 1/4 | RS | 1.35 | 0.241 | 79.12 | 100/67 | 8/8 |
| 2^16 | 1/16 | ARS | 4.97 | 0.614 | 39.99 | 28/25 | 17/12 |
| 2^16 | 1/16 | PRS | 6.37 | 0.239 | 39.12 | 32/27 | 7/7 |
| 2^16 | 1/16 | PRS* | 7.38 | 0.282 | 37.62 | 32/22 | 7/7 |
| 2^16 | 1/16 | RS | 3.04 | 0.192 | 54.27 | 50/40 | 8/8 |
| 2^20 | 1/4 | ARS | 24.49 | 3.308 | 80.67 | 53/36/28 | 17/16/16 |
| 2^20 | 1/4 | PRS | 23.57 | 0.441 | 85.73 | 62/44/36 | 7/7/7 |
| 2^20 | 1/4 | PRS* | 30.92 | 0.578 | 74.73 | 62/29/21 | 7/7/7 |
| 2^20 | 1/4 | RS | 14.46 | 0.408 | 122.98 | 100/67/50 | 8/8/8 |
| 2^20 | 1/16 | ARS | 80.91 | 14.854 | 62.04 | 28/23/20 | 18/17/17 |
| 2^20 | 1/16 | PRS | 88.20 | 0.498 | 61.04 | 32/27/25 | 7/7/7 |
| 2^20 | 1/16 | PRS* | 110.49 | 0.758 | 56.48 | 32/21/18 | 7/7/7 |
| 2^20 | 1/16 | RS | 45.25 | 0.304 | 84.95 | 50/40/34 | 8/8/8 |
| 2^24 | 1/4 | ARS | 348.69 | 45.102 | 111.03 | 53/36/28/23 | 17/16/18/16 |
| 2^24 | 1/4 | PRS | 390.35 | 0.742 | 120.06 | 62/44/36/31 | 7/7/7/7 |
| 2^24 | 1/4 | PRS* | 485.22 | 1.219 | 100.81 | 62/29/21/18 | 7/7/7/7 |
| 2^24 | 1/4 | RS | 239.77 | 0.577 | 170.94 | 100/67/50/40 | 8/8/8/8 |
| 2^24 | 1/16 | ARS | 1,329.80 | 156.731 | 86.53 | 28/26/24/19 | 17/11/11/15 |
| 2^24 | 1/16 | PRS | 1,777.96 | 0.986 | 86.16 | 32/27/25/23 | 7/7/7/7 |
| 2^24 | 1/16 | PRS* | 1,897.08 | 1.502 | 78.38 | 32/22/18/17 | 7/7/7/7 |
| 2^24 | 1/16 | RS | 905.33 | 0.434 | 118.12 | 50/40/34/29 | 8/8/8/8 |

## PRS* schedules

Each row lists the successive folds from the initial commitment to the terminal message. The [plans](plans/optimized) specify the parameters. The first coefficient in every window is one. The widths in [config.json](../config.json) include this coefficient.

| Symbols | Folds | Rates | Widths | Queries |
|---:|:---|:---|:---|:---|
| 2^16 | 16 → 16 | 1/4 → 1/16 | 13 → 39 | 62 → 31 |
| 2^16 | 16 → 16 | 1/16 → 1/64 | 25 → 50 | 32 → 22 |
| 2^20 | 16 → 16 → 16 | 1/4 → 1/16 → 1/64 | 13 → 64 → 82 | 62 → 29 → 21 |
| 2^20 | 16 → 16 → 16 | 1/16 → 1/64 → 1/256 | 25 → 61 → 67 | 32 → 21 → 18 |
| 2^24 | 16 → 16 → 16 → 16 | 1/4 → 1/16 → 1/64 → 1/256 | 13 → 61 → 61 → 67 | 62 → 29 → 21 → 18 |
| 2^24 | 16 → 16 → 16 → 16 | 1/16 → 1/64 → 1/256 → 1/512 | 25 → 44 → 63 → 73 | 32 → 22 → 18 → 17 |

## Checks

The [projected certificates](lists.csv) use the actual blocklength of each code. The [calculator](finite.py) evaluates the Appendix A.2 recurrence with directed integer bounds. It chooses the least integer agreement A satisfying (L+1)A > n(1+B) over the certified bounds B. The margin is the difference of the two sides times the fixed-point unit. At width 39 the list cap is 38. Each PRS and PRS* stage uses seven OOD points and sends one answer per row for each point.

The [soundness checks](bounds.csv) apply the displayed caps to all 72 stages. The 100-bit round-by-round target assumes good public codes in the interactive protocol. The calculations do not certify a specific setup draw or the Fiat–Shamir transform.

All 360 reported openings verified. The [raw records](raw) contain one warmup and 15 timed trials per case. A standalone verifier checked one exported opening per configuration.

## Implementation details

The four profiles use the same [Rust prover](../../src/pcs/prover.rs) and [verifier](../../src/pcs/verifier.rs). The code family supplies the encoder, its transpose and the routines for evaluating selected coordinates. The [configuration](../config.json) selects the schedule and the implementation options for each run. For replay, we [derive the public weights](../suite.py) deterministically with SHAKE256. The list bounds assume good public parameters.

**Field arithmetic.** A symbol is a 128-bit word. Bit i is the coefficient of x^i in the [polynomial basis](../../vendor/Plonky3/binary-field/src/ghash.rs) modulo x^128 + x^7 + x^2 + x + 1. Addition is XOR. The [C++ kernels](../../native/include/field.hpp) use the ARM PMULL instruction for carryless multiplication of 64-bit polynomials. The elliptic FFTs also use a [native representation](../../native/include/field_extension.hpp) that makes multiplication by subfield elements cheaper.

**Encoding.** The prover encodes 16 messages together. At each codeword position the 16 symbols form one 256-byte leaf. The [RS encoder](../../protocols/rs/encoder.cpp) uses an additive FFT. [ARS](../../protocols/elliptic/encoder.cpp) reads the check windows from the message FFT and evaluates the check polynomial with a shorter FFT. [PRS and PRS*](../../protocols/projected/encoder.cpp) process blocks of elliptic FFT evaluations, retaining the overlap needed for the next windows. They project and hash the completed blocks as they go. The [encoding benchmarks](../encoding/README.md) time these encoders separately with hashing disabled.

**Commitment and challenges.** We use [SHA-256 for the leaves](../../native/hash.cpp) and [BLAKE3 for the internal nodes](../../src/pcs/merkle_hash.rs). The [transcript](../../src/pcs/transcript.rs) uses Keccak-256. It absorbs the root before sampling the OOD points. At a switch it absorbs the child root and OOD replies before sampling the parent queries. Queries are drawn with replacement. The prover opens each distinct position once and shares authentication hashes across openings.

**Out-of-domain evaluations.** The [prover](../../native/ood.cpp) processes a block of the message at all sampled points before moving on. It factors the multilinear weights into high and low coordinates and works on four interleaves at a time. For adjacent entries a,b with weights u,v it uses the identity
\`au + bv = (a + v)(b + u) + ab + uv\`.
The term ab is shared across points and uv across interleaves. This reduces the number of multiplications per point and lets the prover reuse the same block of message data.

**Code switches and verification.** The [prover](../../src/pcs/claims.rs) applies the transpose of the encoder to the query weights and adds the weights for the evaluation claims. Four [binary sumcheck rounds](../../src/pcs/sumcheck.rs) fold this vector and the message together. The verifier checks the inherited claims on the final 256 symbols using the remaining folding challenges. For [PRS](../../protocols/projected/verifier.cpp), the verifier needs only the parent evaluations in the queried windows. For [ARS](../../protocols/elliptic/verifier.cpp), the check contribution can involve windows across the entire domain. The verifier expands the folded message on that domain and combines the window contributions using weights derived from the queries. Some smaller ARS runs also cache the terminal generator matrix during preprocessing.

**Timing.** The [benchmark client](../../cli/benchmark.rs) includes serialization in the commitment and opening timers and deserialization in the verifier timer. The raw field \`parent_encode_ms\` includes leaf hashing and ends before the internal nodes are built. The reported prover time includes every fold. Proof size counts the serialized commitment and opening together.

## Reproduce

Run from `Code/`. To regenerate the published table, fold parameters, Pareto figure and CSV reports from the [archive](raw), use

~~~sh
python3 -B benchmarks/paper/audit.py --quick --out archive-reports
~~~

To run the experiments on Apple silicon and generate the same reports from your own timings, use two new directories.

~~~sh
python3 -B build.py
python3 -B run.py --all-cases --out new-run
python3 -B benchmarks/paper/audit.py --quick --measurements new-run --out new-reports
~~~

The `--measurements` option selects the raw CSVs, logs and metadata. Without it the script reads the archive. The `--out` option selects only the report destination. Both paths use the [same schedules](../config.json), seeds and list certificates. Omit `--quick` to recompute the projected bounds. A fresh report requires all 24 cases with 15 trials each and the standard worker counts and public weights. Its [summary](summary.csv) includes the prover time quartiles.

The published sweep used a separate [load monitor](load-checks.csv) and the first accepted pass for each case. The runner records all trials in one pass without applying that filter. For comparable timings, run on an otherwise idle machine. A new sweep records the host, toolchain, Git revision when available, source and binary hashes, schedules and settings in `manifest.json`. Rebuild with `build.py` to record the compiler settings alongside each binary. Older binaries without build records have an unknown build origin. The original archive lacks a complete build record.
