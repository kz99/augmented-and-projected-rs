# Benchmarks

[config.json](config.json) specifies the 24 PCS configurations, the 128-bit PRS controls, and the encoding grid. The PCS rows give the initial message size, implementation options, and one entry per fold. Each rate is stored as its denominator. PRS* uses the projected encoder with a different rate and width schedule. The encoding grid uses the implementation settings of the specified PCS case.

[The catalog](catalog.py) derives each dimension, blocklength, public weight recipe and v1 schedule from these settings. The TSV files preserve the exact bytes used in the measured transcripts. The runner checks those bytes before replay. [The seeds](seeds.json) fix the warmup and 15 message and evaluation-point pairs at each size.

## Reproduce the paper

From `Code/`, run `python3 -B reproduce.py --out reports` to regenerate the reports from the archive. The script calls two entry points.

- [PCS reports](paper/audit.py) check the recorded list certificates and regenerate Tables 1–5 and Figure 1. The runner and reports share the [fixture checks and timing summaries](suite.py).
- [Code parameters](parameters.py) recompute the bounds for Tables 6–8 and the two introductory examples. The [encoding report](encoding/report.py) supplies the timing columns. Both the PCS and code tables use the [same PRS calculation](paper/finite.py).

The LaTeX files contain table rows and the Pareto plot. The script leaves the manuscript and archived data unchanged. It needs only the Python standard library. Use `--jobs` to set the number of workers for recomputing PRS parameters. This setting has no effect on benchmark timings.

## Run fresh measurements

From `Code/`, run either experiment with a new destination.

~~~sh
python3 -B run.py --all-cases --out results
python3 -B run.py --encoding --out encodings
~~~

After both sweeps, run `python3 -B reproduce.py --measurements results --encoding encodings --out fresh-reports`. If you supply only one sweep, the other reports use the archive. Each fresh sweep records its settings and file hashes in [a manifest](provenance.py). The report checks these before using the measurements.

To check the [PCS results](paper/README.md) without new timings, run `python3 -B benchmarks/paper/audit.py --quick`. Omit `--quick` to recompute the projected list bounds. The [encoding results](encoding/README.md) include six matched RS baselines.

We implement the variant from [Appendix E.4](../../augmented-rs-subspace-designs.pdf#page=70) with one batch of out-of-domain samples per commitment and zero agreement loss. The target is 100 bits of round-by-round soundness, conditional on the code parameters satisfying the list bounds. The numerical checks apply to the interactive protocol. They do not certify individual setup draws or the Fiat–Shamir transform.
