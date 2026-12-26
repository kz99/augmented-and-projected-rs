# Shared benchmark dependencies

## Plonky3

The [root Cargo manifest](../Cargo.toml) pins Plonky3 to version `=0.8.0` from [one local source tree](Plonky3). All three packages inherit the same dependency declarations. Their common [lockfile](../Cargo.lock) also fixes the registry dependencies.

The source tree is based on [upstream commit 0d803737](https://github.com/Plonky3/Plonky3/tree/0d803737b681774186cd283b1fd2d8e493655c82). The upstream revision records provenance. Cargo reads the patched sources directly from this directory. This distribution includes only the 16 crates in the locked dependency graph, with upstream benchmark targets and development dependencies omitted. The following crates carry the local changes used by the paper.

| Crate | Local changes |
|---|---|
| binary-field | Transcript absorption of serialized field elements |
| field | Borrowed byte representations |
| merkle-tree | Batched compression and construction from precomputed layers |
| multilinear-util | Multilinear evaluation and equality polynomial routines |
| sumcheck | Serial commitment option and prover optimizations |
| symmetric | Borrowed byte hashing |

Cargo records local dependencies without checksums in Cargo.lock. The Python build verifies the SHA-256 digest in `workspace.metadata.plonky3` and checks Cargo's resolved crate names, versions and paths. Direct Cargo commands enforce the version and lockfile when run with `--locked`. Use `python3 -B build.py --check` to check the full source digest separately.

When updating the dependency, review the upstream diff and local changes, update the root version constraints and provenance, and calculate the new digest from the project root with `python3 -B -c 'import build; print(build.source_hash())'`. Rebuild and run the archived fixtures for each size and rate before accepting an update.

## BLAKE3

The [BLAKE3 C sources](blake3/c) are shared across the three native builds. Both dependencies include their respective license files.
