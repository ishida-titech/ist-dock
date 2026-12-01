# IST-Dock

**Incremental Scaffold-Templated Docking** — a fast, deterministic, ML-free molecular docking and virtual-screening engine written in Rust, designed to scale toward 10-million-compound libraries.

IST-Dock uses only geometry and physicochemical calculation (an AutoDock Vina–compatible scoring function) — no machine-learning model. Its scores match `vina --score_only` to within `<1e-2`, and every run is **bit-for-bit reproducible** for a given seed.

> Status: research software, `v1.0.3`. The detailed manual (`MANUAL.md`) is written in Japanese.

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

`tpe` matches AutoDock Vina on top-1 within 5 runs (McNemar p=0.40) at 1/15.3 the CPU
cost. RMSD is symmetry-aware in-place heavy-atom RMSD; `sampling` is the best RMSD among
the retained poses. One thread per run, `v1.0.3`. Details in `MANUAL.md` §3.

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
| `tpe` *(default)* | **1** | **40** | Low-budget preset: shared TPE + local chain + local-search skip + rigid lightening. |
| `drift` | **60** | 20 | Deterministic drift-chain ILS (best-of-60). |
| `drift_qvina2` | **60** | 20 | Drift chain + local-search skip (IST-specific). |
| `qvina2` | **8** | 20 | Faithful QuickVina2 (Vina MC + skip, `exhaustiveness=8`). |
| `vina` | **8** | 20 | Faithful AutoDock Vina Monte-Carlo. |

`tpe` needs the wider pool because a single run feeds the cross-run merge on its own.
See `MANUAL.md` §3 for the three retention caps and the measurements behind each default.

### Final-pose selection (`--ranking`)

`--ranking polish` *(default)* clusters the merge candidates, polishes the survivors, and
re-ranks by the exact energy. `--ranking vina` polishes every candidate first and then clusters
and ranks by the exact inter + intra — AutoDock Vina's convention, where dedup and ordering both
happen on cap-free-minimised coordinates. On tpe, `polish` leads top-1 by 6 runs on Astex
(255 runs, p=0.180) and 18 runs on HOLOGAP tier F (3,249 runs, p=0.151); neither is significant,
so pick `vina` when Vina compatibility matters. `vina` polishes `n_runs x n_pool_modes` poses
(+6.4% CPU on tpe). Unrelated to `--search vina`. Available on both `dock` and `screen` (in
`screen` it affects the seed docking only). Each output MODEL carries its scores as `REMARK`
lines, including a Vina-compatible `REMARK VINA RESULT`. `MANUAL.md` §3 has the details.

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
