# Encoding benchmarks

The [summary](rotated/summary.csv) covers the three code parameter tables in the paper. Each time is a median of 15 encodings of a batch of 16 messages with blocklength 262,144 and dimension equal to the rate times the blocklength. All symbols belong to the 128-bit binary field. Public setup, FFT planning, external buffer allocation, hashing, and proof generation are excluded. Each ratio divides the unrounded time by the median for additive RS at the same dimension and blocklength. The same eight-worker budget and 15 seeds are used throughout. The benchmark takes the native PCS layout for each code, including 64 storage strips on PRS. For EC-ARS the stride is the larger of 1 and k/h.

The experiment uses one complete sweep of 900 timed encodings, including six RS baselines. After an excluded warmup, the 10 encoders at each rate take turns processing one shared message at a time. Only one encoder runs at a time. The first encoder advances three places after each message. The code compares every encoded batch against the encoder with leaf hashing enabled outside the reported interval. Warmup also checks the Merkle root. All 60 configurations passed independent scalar checks at 257 positions in two interleaves as well as the original setup checks. The timing variation across groups of five measurements is recorded in [blocks.csv](rotated/blocks.csv). All samples are retained.

For the field representation, ARM instructions and the way each encoder handles its windows, see the [implementation details](../paper/README.md#implementation-details). The [timed call](../../cli/encoding.rs) writes into a preallocated buffer. Outside the timer we compare its contents with the native rows used for the Merkle commitment. We alternate which call runs first.

## Recompute the mathematical parameters

From `Code/`, one command computes all 54 rows of Tables 6–8 and both introductory examples. It uses the Python standard library and requires no Rust build.

~~~sh
python3 -B -m benchmarks.parameters --out parameters --check-paper ../augmented-rs-subspace-designs.tex
~~~

The driver writes `parameters.csv`, `examples.csv` and `certificates.json`. Omit `--check-paper` to run independently of the manuscript. Use `--jobs` to set the number of PRS workers. The [grid](../config.json) fixes rates and window geometry. The driver computes list sizes and radii before reading the manuscript.

- **EC-ARS.** The [Appendix A.1 calculation](augmented.py) bounds the binomial coefficients by entropy, with directed base-two logarithms scaled by `2^44`. It uses the uniform lower bound on rank and optimizes the tilt separately for each dimension. The certificate gives the integer cutoffs at the minimum length and normalized bounds for larger lengths. For length `N`, use `Z_j = min(A_N - j, floor(N * Z_scaled[j-1] / unit))` for `j < min(w-d+1, k_N+1)`. The introductory example uses its stated integer cutoffs and tilt 12,000.
- **PRS.** The [Appendix A.2 recurrence](../paper/finite.py) uses the minimum length 4,096 for the uniform grid. The driver takes the largest multiple of 0.0001 strictly below the threshold, then the smallest list cap attaining it. The certificate records the scaled bounds starting at `B_1` and the strict inequality margin. The introductory example uses width 24 and 128-bit weights at length 65,536.

The dimensions in `parameters.csv` refer to the bound at the minimum length. The timed grid uses length 262,144. To include the timing columns and generate three LaTeX files of table rows, add `--encoding benchmarks/encoding/rotated` for the archive or `--encoding encodings` for a complete fresh run below. Timings are recomputed from the selected raw records. Use a new output directory each time.

## Reproduce the timings

From `Code/` on Apple silicon, run either command with a new destination. The first runs all six rates. The second runs just rate 1/4, including the matching RS baseline. Both build the default executables if missing.

~~~sh
python3 -B run.py --encoding --out encodings
python3 -B run.py --encoding --rate 1/4 --out quarter
~~~

Open `summary.csv` in the new directory for medians in milliseconds and the ratio to RS. The `r4.csv` file contains individual trials at rate 1/4. The logs record the message and public weight digests. For a rebuild after editing Rust or C++, use `python3 -B build.py`.

The [grid runner](grid.py) uses [config.json](../config.json) and the same executables as the PCS. A single encoder stage is validated independently of the PCS schedule. The [benchmark client](../../cli/encoding.rs) times only [Code::encode_interleaved_into](../../src/codes/mod.rs), using a preallocated buffer and no leaf hashing. It compares the encoded rows with the commitment routine outside the timed interval. The partial elliptic FFT handles odd depths at rates 1/2, 1/8 and 1/32 in the shared kernel. The measurements here come from the original 15-message sweep.
