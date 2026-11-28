# IST-Dock

**Incremental Scaffold-Templated Docking** — a fast, deterministic, ML-free molecular docking and virtual-screening engine written in Rust, designed to scale toward 10-million-compound libraries.

IST-Dock uses only geometry and physicochemical calculation (an AutoDock Vina–compatible scoring function) — no machine-learning model. Its scores match `vina --score_only` to within `<1e-2`, and every run is **bit-for-bit reproducible** for a given seed.

> Status: research software, `v1.0.1`. The detailed manual (`MANUAL.md`) is written in Japanese.

---

## Highlights

- **ML-free & deterministic** — pure geometric/physicochemical docking with a Vina-compatible force field (`gauss1`, `gauss2`, `repulsion`, `hydrophobic`, `hbond` + torsional entropy). Same seed → identical results across CPUs.
- **Fast default search (`tpe`)** — a low-budget preset built on a shared-observation Tree-structured Parzen Estimator with a local refinement chain, local-search skipping, and rigid-ligand lightening.
- **Scaffold-templated screening** — the `screen` mode clusters congeneric ligands by a shared scaffold (MCS core), docks a representative seed once, then places analogs by rigid core overlay + local tuning (CBdock-style), building a shared receptor grid once for the whole library.
- **Vina-faithful modes** available for validation (`qvina2` = faithful QuickVina2, `vina` = faithful AutoDock Vina MC).

### Accuracy / speed (Astex Diverse Set, 85 targets x 3 seeds = 255 runs)

| Engine / mode | top-1 (RMSD < 2 Å) | sampling | CPU time | vs. Vina |
|---|---|---|---|---|
| `tpe` *(default)* | **74.5% (190/255)** | 92.5% (236/255) | **0.156 CPU h** | **1/15.3 the cost** |
| `drift` | 74.9% (191/255) | 94.9% (242/255) | 0.953 CPU h | 1/2.5 |
| `vina` | 74.9% (191/255) | 93.3% (238/255) | 1.688 CPU h | 1/1.4 |
| AutoDock Vina 1.2.7, `exhaustiveness=8` | 76.5% (195/255) | 93.7% (239/255) | 2.389 CPU h | 1 |

The default `tpe` preset is **within 5 runs of AutoDock Vina on top-1** (74.5% vs 76.5%,
McNemar p=0.40 — no significant difference) at **1/15.3 the CPU cost**. Median top-1 RMSD
is lower for IST-Dock (0.730 Å) than for Vina (0.825 Å).

Measurement conditions: `v1.0.1` (`6967b17`), one thread per run (`RAYON_NUM_THREADS=1`),
30 runs in parallel, CPU time from `getrusage(RUSAGE_CHILDREN)`. RMSD is **symmetry-aware**
in-place heavy-atom RMSD (minimised over graph automorphisms); 66 of the 85 ligands have a
non-trivial automorphism group, and index-order RMSD understates success by ~3 points.
`sampling` = best RMSD among the retained output poses, so it depends on how many poses an
engine emits (see `MANUAL.md` §3, "pose retention").

Earlier revisions of this README quoted ≈69% / ≈71% from a different (10-seed) measurement
whose RMSD convention is not recorded; the table above supersedes it.

---

## Build

Requires a Rust toolchain (`rust-version = 1.92`, stable).

```sh
cargo build --release        # optimized build
cargo test                   # unit tests
```

The binary is produced at `./target/release/ist-dock`.

The default build is portable baseline `x86-64` with strict `f64` arithmetic (deterministic, bit-identical across machines). An optional AVX2 build (`-C target-cpu=x86-64-v3`) speeds up the grid path **without changing results**. See `MANUAL.md` §1.1.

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

### Minimal `run.toml`

```toml
[box]
center = [65.6, 31.1, 117.8]   # binding-site center (Å)
size   = [22.5, 22.5, 22.5]    # search box side lengths (Å)

[run]
seed    = 42
search  = "tpe"                # default search mode
scoring = "grid"               # "grid" (precomputed, recommended) or "direct"
```

Everything else has a default, including the pose-retention caps
(`n_pool_modes` / `polish_modes` / `n_output_modes`) and the clustering radii
(`min_rmsd` 1.0 Å within a run, `cluster_rmsd` 2.0 Å at the merge and at the output).
`min_rmsd`, `n_output_modes` (9) and `intra_14_scale` (0.0) match AutoDock Vina's CLI
defaults; the pool caps are deliberately wider than Vina's 9. See `MANUAL.md` §3.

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

Each mode carries its own defaults for `n_runs` (independent search runs) and
`n_pool_modes` (poses kept in each run's pool). Any value you set in `[run]` always wins;
the values a mode supplied are printed as `Mode defaults applied` at startup.

| Mode | `n_runs` | `n_pool_modes` | Description |
|---|---|---|---|
| `tpe` *(default)* | **1** | **40** | Low-budget preset: shared TPE + local chain + local-search skip + rigid lightening. |
| `drift` | **60** | 20 | Deterministic drift-chain ILS (best-of-60). |
| `drift_qvina2` | **60** | 20 | Drift chain + local-search skip (IST-specific). |
| `qvina2` | **8** | 20 | Faithful QuickVina2 (Vina MC + skip, `exhaustiveness=8`). |
| `vina` | **8** | 20 | Faithful AutoDock Vina Monte-Carlo. |

`tpe` needs the wider pool because it runs a single search, so its pool is the only source
feeding the cross-run merge; `drift` and `vina` get 60x and 8x that supply. Widening the
pool raises `sampling` and leaves `top-1` untouched (measured across all three modes).
Full retention reference — three independent caps (`n_pool_modes` / `polish_modes` /
`n_output_modes`), their AutoDock Vina counterparts, and the measurements behind each
default — is in `MANUAL.md` §3.

Inputs and outputs are AutoDock PDBQT; prepare receptors/ligands with the usual tools (e.g. Meeko / AutoDockTools). Parallelism is controlled by `RAYON_NUM_THREADS`.

---

## Repository layout

```
crates/ist-core   atom types, Vina scoring, geometry (pure computation)
crates/ist-io     PDBQT parser, TOML config, cluster library (+ memmap binary)
crates/ist-dock   ligand torsion tree, optimizer (BFGS), search (TPE/MC), energy, screen phases
crates/ist-cli    the `ist-dock` binary (score / dock / screen / pack)
tools/            preprocessing scripts (RDKit / Meeko)
```

---

## Documentation

- **`MANUAL.md`** — full user manual (build, every command and option, config reference, output format). *Written in Japanese.*

## License

Apache-2.0.
