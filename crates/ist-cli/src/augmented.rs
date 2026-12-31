//! Structure-only pose transfer. Representatives and optional confirmation use
//! the same unconstrained search and scoring function as singleton screen seeds.
mod manifest;
mod settings;

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use ist_core::atom_types::assign_xs_type;
use ist_core::geometry::Vec3;
use ist_core::scoring::{self, apply_torsion_correction};
use ist_dock::energy::Scorer;
use ist_dock::ligand::{Conformation, LigandModel};
use ist_dock::search::augmented::{Template, refine_many};
use ist_dock::search::{SearchParams, dock};
use ist_io::pdbqt;
use rayon::prelude::*;

use manifest::{Entry, Role};
use settings::Plan;

#[derive(clap::Args)]
pub(super) struct Args {
    /// Score-free manifest produced by tools/prepare_augmented.py.
    #[arg(value_name = "MANIFEST.tsv")]
    manifest: PathBuf,
    /// All compounds ordered by score, lowest first.
    #[arg(short, long, value_name = "RANKING.tsv")]
    out: PathBuf,
    /// Control run: use ordinary docking independently for every compound.
    #[arg(long, conflicts_with_all = ["redock_out", "estimation"])]
    full: bool,
    /// Also perform ordinary docking on the shortlist and write its new ranking.
    #[arg(long, value_name = "SHORTLIST.tsv")]
    redock_out: Option<PathBuf>,
    /// Percentage to confirm (round up), including already docked representatives.
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u8).range(1..=100), requires = "redock_out")]
    redock_percent: u8,
    /// Write the best poses, using the confirmed ranking if --redock-out is set.
    #[arg(long, value_name = "POSES.pdbqt")]
    poses_out: Option<PathBuf>,
    /// Maximum number of poses to write.
    #[arg(long, default_value_t = 100)]
    top: usize,
    /// First search seed and seed for ordinary confirmation or --full.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[command(flatten)]
    estimation: settings::Options,
}

struct Donor {
    source: usize,
    score: f64,
    pose: Conformation,
    modes: Vec<Vec<Vec3>>,
}

struct Row {
    index: usize,
    score: f64,
    pose: Conformation,
    starts: usize,
    seed: u64,
    full: bool,
}

fn ordinary(e: &Entry, scorer: &Scorer, p: &SearchParams, index: usize, modes: usize) -> Result<Donor> {
    let lig = LigandModel::new(&e.mol);
    let (results, _) = dock(&lig, scorer, p);
    let best = results.first().context("no docking modes")?;
    let score = apply_torsion_correction(best.energy, e.mol.num_tors_vina());
    ensure!(score.is_finite(), "nonfinite score for {}", e.id);
    let modes = results.iter().take(modes).map(|r| lig.world_coords(&r.conf)).collect();
    Ok(Donor { source: index, score, pose: best.conf.clone(), modes })
}

// Same heavy-atom distance criterion as Molecule::num_tors_vina.
// These edges are used only to propose starting positions, never to change chemistry.
fn adjacency(mol: &pdbqt::Molecule) -> Vec<Vec<usize>> {
    let mut edges = vec![vec![]; mol.atoms.len()];
    for (i, a) in mol.atoms.iter().enumerate() {
        for (j, b) in mol.atoms[..i].iter().enumerate() {
            let (x, y) = (a.ad.element(), b.ad.element());
            if assign_xs_type(a.ad, false, false).is_some()
                && assign_xs_type(b.ad, false, false).is_some()
                && (a.pos - b.pos).norm() < 1.1 * (x.covalent_radius() + y.covalent_radius())
            {
                edges[i].push(j);
                edges[j].push(i);
            }
        }
    }
    edges
}

fn extend(
    child: &pdbqt::Molecule, donor: &pdbqt::Molecule,
    c: &mut Vec<usize>, d: &mut Vec<usize>,
) {
    let (cs, ds) = (adjacency(child), adjacency(donor));
    let mut k = 0;
    while k < c.len() {
        for &i in &cs[c[k]] {
            if c.contains(&i) { continue; }
            let partner = ds[d[k]].iter().copied()
                .filter(|&j| !d.contains(&j)
                    && child.atoms[i].ad.element() == donor.atoms[j].ad.element())
                .min_by_key(|&j| cs[i].len().abs_diff(ds[j].len()));
            if let Some(j) = partner {
                c.push(i);
                d.push(j);
            }
        }
        k += 1;
    }
}

fn donor_params(params: &SearchParams, seed: u64, steps: usize) -> SearchParams {
    let mut p = params.clone();
    p.seed = seed;
    if steps > 0 {
        p.n_steps = steps;
        p.tpe.rigid_step_scale = 1.0;
    }
    p
}

fn transfer(
    index: usize,
    entries: &[Entry],
    bank: &HashMap<u64, Donor>,
    scorer: &Scorer,
    plan: &Plan,
    seeds: &[u64],
) -> Result<Row> {
    let e = &entries[index];
    if e.role == Role::Representative && plan.rep_steps == 0 {
        let r = &bank[&e.id];
        return row(index, r.score, r.pose.clone(), 0, seeds[0], true);
    }
    let lig = LigandModel::new(&e.mol);
    let mut starts = Vec::new();
    for id in e.donors.iter().take(plan.donors) {
        let r = &bank[id];
        let donor = &entries[r.source];
        let pairs: Vec<_> = e.orders.iter().map(|order| {
            let (mut c, mut d) = (order.clone(), donor.orders[0].clone());
            extend(&e.mol, &donor.mol, &mut c, &mut d);
            (c, d)
        }).collect();
        for coords in &r.modes {
            for (c, d) in &pairs {
                let xyz: Vec<_> = d.iter().map(|&i| coords[i]).collect();
                starts.push((c.clone(), xyz));
            }
        }
    }
    let templates: Vec<_> = starts.iter().map(|(order, xyz)| Template { order, xyz }).collect();
    let poses = refine_many(&lig, scorer, &plan.children, &templates, e.id, seeds, plan.budget);
    let torsions = e.mol.num_tors_vina();
    let mut best = None;
    for (&seed, (pose, energy)) in seeds.iter().zip(poses) {
        let score = apply_torsion_correction(energy, torsions);
        // Shallow donors are also children. Compare to their own docked pose.
        let (score, pose) = if let Some(r) = bank.get(&e.id).filter(|r| r.score < score) {
            (r.score, r.pose.clone())
        } else {
            (score, pose)
        };
        let candidate = row(index, score, pose, starts.len(), seed, false)?;
        if best.as_ref().is_none_or(|old: &Row| candidate.score < old.score) {
            best = Some(candidate);
        }
    }
    best.context("no estimate")
}

/// Build at most one bank at a time. For a shared bank, each child fits its
/// templates once. Independent banks use a fresh set of fits for every seed.
fn estimate(
    entries: &[Entry],
    scorer: &Scorer,
    params: &SearchParams,
    plan: &Plan,
) -> Result<(Vec<Row>, f64)> {
    let mut rows: Vec<Row> = Vec::new();
    let mut bank_seconds = 0.0;
    let width = if plan.share_reps { plan.seeds.len() } else { 1 };
    for seeds in plan.seeds.chunks(width) {
        let started = Instant::now();
        let rep = donor_params(params, seeds[0], plan.rep_steps);
        let aux = donor_params(params, seeds[0], plan.aux_steps);
        let bank: HashMap<_, _> = entries.par_iter().enumerate()
            .filter(|(_, e)| e.role != Role::Child)
            .map(|(i, e)| {
                let p = if e.role == Role::Auxiliary { &aux } else { &rep };
                Ok((e.id, ordinary(e, scorer, p, i, plan.modes)?))
            }).collect::<Result<_>>()?;
        let elapsed = started.elapsed().as_secs_f64();
        bank_seconds += elapsed;
        eprintln!("bank_seed={} passes={} seconds={elapsed:.6}", seeds[0], seeds.len());
        let trial = |i| transfer(i, entries, &bank, scorer, plan, seeds);
        if rows.is_empty() {
            rows = (0..entries.len()).into_par_iter().map(trial).collect::<Result<_>>()?;
        } else {
            rows.par_iter_mut().try_for_each(|best| -> Result<()> {
                let candidate = trial(best.index)?;
                // Match the external min of the six-decimal TSVs, first seed wins ties.
                if candidate.score < best.score {
                    *best = candidate;
                }
                Ok(())
            })?;
        }
    }
    Ok((rows, bank_seconds))
}

// Make the on-disk ranking and the shortlist agree even for ties after rounding.
fn row(index: usize, score: f64, pose: Conformation, starts: usize, seed: u64, full: bool) -> Result<Row> {
    ensure!(score.is_finite(), "nonfinite score for ligand at index {index}");
    let score = format!("{score:.6}").parse()?;
    Ok(Row { index, score, pose, starts, seed, full })
}

fn ranking(entries: &[Entry], rows: &mut [Row], path: &Path, include_seed: bool) -> Result<()> {
    rows.sort_unstable_by(|a, b| {
        a.score.partial_cmp(&b.score).expect("finite scores")
            .then(entries[a.index].id.cmp(&entries[b.index].id))
    });
    let mut out = BufWriter::new(File::create(path).with_context(|| format!("creating {}", path.display()))?);
    let suffix = if include_seed { "\twinner_seed" } else { "" };
    writeln!(out, "rank\tcid\tgroup\trole\tscore\tfull\tstarts{suffix}")?;
    for (i, r) in rows.iter().enumerate() {
        let e = &entries[r.index];
        write!(out, "{}\t{}\t{}\t{}\t{:.6}\t{}\t{}", i + 1, e.id, e.group, e.role as u8,
            r.score, u8::from(r.full), r.starts)?;
        if include_seed {
            write!(out, "\t{}", r.seed)?;
        }
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}

fn poses(entries: &[Entry], rows: &[Row], path: &Path, top: usize) -> Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    for (i, r) in rows.iter().take(top).enumerate() {
        let e = &entries[r.index];
        let xyz = LigandModel::new(&e.mol).world_coords(&r.pose);
        let body = pdbqt::write_pose(&fs::read_to_string(&e.path)?, &xyz)?;
        writeln!(out, "MODEL {}\nREMARK Compound {}\nREMARK Score {:.6}\n{}ENDMDL",
            i + 1, e.id, r.score, body)?;
    }
    out.flush()?;
    Ok(())
}

pub(super) fn run(args: Args) -> Result<()> {
    let start = Instant::now();
    let lib = manifest::load(&args.manifest, args.seed)?;
    let entries = lib.entries;
    let outputs: HashSet<_> = [Some(&args.out), args.poses_out.as_ref(), args.redock_out.as_ref()]
        .into_iter().flatten().collect();
    ensure!(outputs.len() == 1 + usize::from(args.poses_out.is_some()) + usize::from(args.redock_out.is_some()),
        "output paths must be distinct");
    ensure!(!outputs.contains(&args.manifest) && !outputs.contains(&lib.receptor)
        && !entries.iter().any(|e| outputs.contains(&e.path)), "output overlaps an input");

    let run = lib.cfg.run;
    let center = Vec3::from(lib.cfg.r#box.center);
    let size = Vec3::from(lib.cfg.r#box.size);
    let params = super::build_search_params(&run, center, size, run.search, None, None, true, None);
    let plan = args.estimation.plan(&params)?;
    scoring::set_metal_radii(run.metal_radii.resolve(run.metal_coord_radius));
    scoring::set_metal_hbond(run.metal_hbond);
    scoring::set_metal_hbond_all(run.metal_hbond_all);
    let receptor = pdbqt::parse_file(&lib.receptor)?.scored_atoms();
    ensure!(!receptor.is_empty(), "empty receptor");
    let types: HashSet<_> = entries.iter().flat_map(|e| e.mol.scored_atoms()).map(|a| a.xs).collect();
    let scorer = Scorer::new_grid_with_lut(&receptor, center, size, &types.into_iter().collect::<Vec<_>>(),
        run.grid_margin, run.grid_lut);
    let setup = start.elapsed().as_secs_f64();
    super::print_header("augmented: shared-scaffold screening");
    eprintln!("threads={} n={} seed={} full={} setup={setup:.6}s",
        rayon::current_num_threads(), entries.len(), params.seed, args.full);

    let full = |i: usize| -> Result<Row> {
        let r = ordinary(&entries[i], &scorer, &params, i, 0)?;
        row(i, r.score, r.pose, 0, params.seed, true)
    };
    let (mut rows, bank_seconds) = if args.full {
        let all = (0..entries.len()).into_par_iter().map(full).collect::<Result<_>>()?;
        (all, 0.0)
    } else {
        plan.log();
        estimate(&entries, &scorer, &params, &plan)?
    };
    let reps = entries.iter().filter(|e| !args.full && e.role == Role::Representative).count();
    let shallow = entries.iter().filter(|e| !args.full && e.role == Role::Auxiliary).count();
    eprintln!("reps={reps} auxiliary={shallow} bank={bank_seconds:.6}s");
    ranking(&entries, &mut rows, &args.out, plan.seeds.len() > 1)?;
    let first = start.elapsed().as_secs_f64();
    eprintln!("search_and_output={:.6}s initial={first:.6}s", first - setup - bank_seconds);

    if let Some(path) = args.redock_out {
        rows.truncate((rows.len() * usize::from(args.redock_percent)).div_ceil(100));
        // A representative from a different seed or a shortened search must
        // also be rerun so confirmation agrees with --full at --seed.
        let needs_docking = |r: &Row| !r.full || r.seed != params.seed;
        let count = rows.iter().filter(|r| needs_docking(r)).count();
        rows.par_iter_mut().try_for_each(|r| -> Result<()> {
            if needs_docking(r) {
                *r = full(r.index)?;
            }
            Ok(())
        })?;
        ranking(&entries, &mut rows, &path, false)?;
        eprintln!("selected={} redocked={count} extra={:.6}s", rows.len(), start.elapsed().as_secs_f64() - first);
    }
    if let Some(path) = args.poses_out {
        poses(&entries, &rows, &path, args.top)?;
    }
    Ok(())
}
