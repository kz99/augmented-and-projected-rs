# Augmented and Projected Reed–Solomon Codes

[Paper](augmented-rs-subspace-designs.pdf) · [Rust examples](Code/README.md#use-a-code-independently) · [PCS benchmarks](Code/benchmarks/paper/README.md) · [Encoding benchmarks](Code/benchmarks/encoding/README.md) · [Reproduce the results](Code/benchmarks/README.md) · [MIT license](LICENSE)

Venkatesan Guruswami and Kai Zhe Zheng · [*Near-Capacity List-Decoding and Polynomial Commitment Schemes via Augmented and Projected Reed-Solomon Codes*](augmented-rs-subspace-designs.pdf)

We give two randomized constructions of codes that are list-decodable near capacity and encodable in $O(n \log n)$ field operations. This repository implements both constructions over $\mathbb{F}_{2^{128}}$. You can use the encoders independently or compare them with ordinary Reed–Solomon codes in the same [Ligerito](https://angeris.github.io/papers/ligerito.pdf) polynomial commitment scheme.

## Proof size and running time

For a message of $2^{24}$ field elements, projected RS with an optimized schedule (PRS\*) at rate 1/4 gives **15% smaller proofs and 46% lower prover time** than ordinary RS at rate 1/16. Verification takes 1.22 ms, compared with 0.43 ms for RS.

| Code | Initial rate | Prover (ms) | Verifier (ms) | Proof (KiB) |
|:--|:--:|--:|--:|--:|
| RS | 1/4 | 239.77 | 0.577 | 170.94 |
| Augmented RS (ARS) | 1/4 | 348.69 | 45.102 | 111.03 |
| Projected RS (PRS) | 1/4 | 390.35 | 0.742 | 120.06 |
| Projected RS (PRS\*) | 1/4 | 485.22 | 1.219 | 100.81 |
| RS | 1/16 | 905.33 | 0.434 | 118.12 |

Each proof opens one multilinear evaluation. PRS\* uses the same initial code as PRS and varies the rates and window widths at later folds to reduce proof size. We report medians over 15 trials on an Apple M2 Pro with eight prover workers and one verifier worker. Proof sizes include the commitment. Timings exclude setup and preprocessing. [See all 24 configurations.](Code/benchmarks/paper/README.md)

> **Research implementation.** We benchmark the [Appendix E.4 variant](augmented-rs-subspace-designs.pdf#page=70) with one batch of out-of-domain samples per commitment and zero agreement loss. The 100-bit round-by-round soundness target applies to the interactive protocol under the stated list bounds. It does not certify the Fiat–Shamir implementation.

## Reproduce the paper

To regenerate the tables and figure from the archived measurements, run the following from the repository root. This requires only Python 3.9 or later and its standard library.

```sh
cd Code
python3 -B reproduce.py --out reports
```

The script writes the PCS tables and Pareto plot to `reports/pcs/` and the code parameters, examples and encoding tables to `reports/encoding/`. Choose a new directory for each run. See the [reproduction guide](Code/benchmarks/README.md) for fresh measurements.

## Try the encoders and PCS

The native implementation requires Apple silicon, Xcode command line tools and a Rust toolchain supporting edition 2024. From `Code/`, run the [standalone example](Code/examples/encoders/src/main.rs).

```sh
cargo run --release --locked -p encoders
```

It encodes one message with all three codes and checks selected coordinates against the full codewords. To build the PCS and open one evaluation with each benchmark configuration at $2^{16}$ symbols and rate 1/4, run

```sh
python3 -B build.py
python3 -B run.py
```

The [implementation guide](Code/README.md) covers the Rust API, setup, standalone verification and tests. Run `python3 -B check.py` to check the implementation and archived measurements without repeating the timings.

## Build and cite the paper

The [LaTeX source](augmented-rs-subspace-designs.tex) includes the bibliography and loads [Figure 1](figures/pcs-pareto-100.tex). From the repository root with a recent TeX Live installation, run

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error augmented-rs-subspace-designs.tex
```

If you use the code or benchmarks in your research, please cite the [paper](augmented-rs-subspace-designs.pdf). [Citation metadata](CITATION.cff) is available for reference managers.

## License

The [MIT license](LICENSE) covers the original software and its documentation in [Code/](Code/). The paper, its LaTeX source and figures are excluded. [Plonky3 and BLAKE3](Code/vendor/README.md) retain their own licenses.
