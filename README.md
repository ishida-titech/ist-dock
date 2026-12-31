# IST-Dock

**Incremental Scaffold-Templated Docking** — a deterministic molecular docking and virtual-screening engine written in Rust, using an AutoDock Vina–compatible scoring function.

Scores match `vina --score_only` to within `<1e-2`. Runs with the same binary, inputs and seed are **bit-for-bit reproducible**.

> This research branch adds [`augmented`](MANUAL.md#augmented) to `v1.1.7`. The [full manual](MANUAL.md) is in Japanese.

---

## Build

Requires a Rust toolchain (`rust-version = 1.92`, stable).

```sh
cargo build --release        # optimized build
cargo test                   # unit tests
```

The binary is produced at `./target/release/ist-dock`.

When you run Cargo from this repository, x86-64 builds default to **`x86-64-v3`** (including AVX2 and FMA). Other architectures keep their usual defaults. For older x86-64 CPUs, build with `RUSTFLAGS="-C target-cpu=x86-64" cargo build --release`. The v3 binary has no runtime fallback. See `MANUAL.md` §1.1.

---

## Quick start

### 1. Score a fixed pose (no search)

```sh
ist-dock score receptor.pdbqt ligand.pdbqt
```

Reports the Vina-compatible per-term breakdown, the intermolecular energy, and the estimated free energy of binding.

### 2. Dock a single ligand

Docking needs a TOML config with the search box (see below). The config is the **first positional argument**:

```sh
ist-dock dock run.toml receptor.pdbqt ligand.pdbqt --out pose.pdbqt
# redocking: add a reference pose to report per-mode RMSD
ist-dock dock run.toml receptor.pdbqt ligand.pdbqt --native crystal.pdbqt
```

### 3. Screen a cluster library

```sh
ist-dock screen run.toml receptor.pdbqt library.toml --out ranking.tsv
```

`library.toml` lists the ligands. Each entry may be a standalone molecule (a "singleton" cluster = independent full docking) or a scaffold cluster with a seed + children. See `MANUAL.md` §2.3.

For `dock` and `screen`, use `--grid-lut on` to speed up grid construction with a 64 KiB lookup table for the Gaussian terms. Use `--grid-lut off` to restore direct evaluation of those terms (the default). The CLI overrides `[run] grid_lut`. The approximation can change rounding during search. It leaves direct scoring and final refinement unchanged.

### 4. Estimate scores for analog series

Use `augmented` to shortlist compounds with a common ring scaffold. It transfers poses from representative ligands, refines each analog and scores it with the same function as ordinary docking. Prepare a manifest once from Meeko ligand PDBQTs, numeric scaffold IDs, a receptor and a search box. Preparation needs Python 3.10+, RDKit and NumPy. See [MANUAL.md §2.5](MANUAL.md#augmented) for the input schema, search settings and benchmark results.

```sh
export RAYON_NUM_THREADS=20 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/prepare_augmented.py --library library --target receptor --out analogs.tsv --jobs 20
# Two short, independent estimates followed by ordinary docking on the top 5%.
./target/release/ist-dock augmented analogs.tsv --out estimated.tsv \
    --seeds 7,137 --share-reps off --rep-steps 256 \
    --donors 6 --mutations 64 --random-starts 6 --polish-modes 1 \
    --redock-out confirmed.tsv --redock-percent 5 --seed 42
```

`estimated.tsv` ranks every ligand by its lowest score across the two seeds.
The `winner_seed` column identifies the run that supplied its pose. The last
line of the command is optional. It writes the reranked shortlist to
`confirmed.tsv` using seed 42. Add `--poses-out best.pdbqt` to save the top
poses from the confirmed ranking, or from the estimates if you skip confirmation.

- `--share-reps off` (default) docks the same representatives and auxiliaries
  afresh for each seed. Set it to `on` to reuse the first seed's poses and
  fitted starting positions across repeats. This saves time but can reduce
  the number of top compounds recovered.
- Use `--repeats N` for consecutive seeds starting at `--seed`. The default
  is one estimate. The `standard`, `light` and `tiny` presets for `--effort`
  control each child search. Set the representative and auxiliary budgets
  separately with `--rep-steps` and `--aux-steps`.
- Check shortlist recall on a sample of your target library with an independent
  reference run, `./target/release/ist-dock augmented analogs.tsv --full --seed 42 --out reference.tsv`.

### Minimal `run.toml`

```toml
[box]
center = [65.6, 31.1, 117.8]   # binding-site center (Å)
size   = [22.5, 22.5, 22.5]    # search box side lengths (Å)

[run]
seed    = 42
search  = "tpe"                # default search mode
grid_lut = false               # opt in with true or --grid-lut on
scoring = "grid"               # "grid" (precomputed, recommended) or "direct"
```

Everything else has a default, including the pose-retention caps and clustering radii
(`MANUAL.md` §3).

Annotated example configs live in `configs/dock.example.toml` and `configs/screen.example.toml`.

---

## Commands

| Command | Purpose | Positional args |
|---|---|---|
| `score`  | Score a fixed pose (no search) | `<receptor.pdbqt> <ligand.pdbqt>` |
| `dock`   | Dock one ligand, write the best pose | `<config.toml> <receptor.pdbqt> <ligand.pdbqt>` |
| `screen` | Dock a cluster library, write a ranking | `<config.toml> <receptor.pdbqt> <library.toml>` |
| `pack`   | Pack a TOML library into a memmap binary | `<manifest.toml> <out.bin>` |

### Search modes (`--search`, or the config `search` field)

Each mode has its own defaults for `n_runs` (independent search runs) and `n_pool_modes`
(poses kept per run). Values set in `[run]` always win.

| Mode | `n_runs` | `n_pool_modes` | Description |
|---|---|---|---|
| `tpe` *(default)* | **1** | **40** | Shared-observation Tree-structured Parzen Estimator. |
| `drift` | **60** | 20 | Deterministic drift-chain ILS (best-of-60). |
| `vina` | **8** | 20 | Faithful AutoDock Vina Monte-Carlo. |

### Local-search skip (`--skip-local`, or the config `skip_local` field)

Skipping a local optimization whose start point points into an already-known basin
(the QuickVina2 idea) is set separately from the search mode:

| Value | Meaning |
|---|---|
| `false` | Never skip. Default for `drift` and `vina`. |
| `"qvina2"` | Skip on every ligand. Works with any search mode. |
| `"tpe_rigid"` | Skip only on ligands below `tpe_skip_torsdof` free torsions. `tpe` only, and its default. |

See `MANUAL.md` §3 for the three retention caps and every other `[run]` key.

### Final-pose selection (`--ranking`)

`polish` *(default)* clusters the merge candidates, polishes the survivors, and re-ranks by the
exact energy. `vina` polishes every candidate first, then clusters and ranks by the exact
inter + intra (AutoDock Vina's convention); it polishes `n_runs x n_pool_modes` poses instead of
`polish_modes`, so it costs more on modes with a large `n_runs`. Unrelated to `--search vina`.
Available on both `dock` and `screen` (in `screen` it affects the seed docking only).

Each output MODEL carries its scores as `REMARK` lines, including a Vina-compatible
`REMARK VINA RESULT`. See `MANUAL.md` §3.

Inputs and outputs are AutoDock PDBQT; prepare receptors/ligands with the usual tools (e.g. Meeko / AutoDockTools). Parallelism is controlled by `RAYON_NUM_THREADS`.

---

## License

Apache-2.0.
