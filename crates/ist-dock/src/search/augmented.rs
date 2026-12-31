//! All-DOF local search starting from a bank of structurally related poses.
//! Only the initial fit is restrained. No target scores enter the search.
use super::{
    EvalScratch, MutationStyle, SearchParams, apply_mutation, cluster_insert, cluster_merge, eval_value_grad,
};
use crate::energy::Scorer;
use crate::ligand::{Conformation, LigandModel};
use crate::optimizer::{minimize_free, rigid_and_torsions};
use ist_core::geometry::{Vec3, superpose};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;
use std::collections::HashSet;

/// A correspondence between child heavy atoms and a docked core (in world coordinates).
pub struct Template<'a> {
    pub order: &'a [usize],
    pub xyz: &'a [Vec3],
}

/// Fit a flexible core by minimizing the sum of squared displacements. The force
/// array passed to dof_gradient_into is indexed by *scored*, not PDBQT, atom.
fn fit(
    lig: &LigandModel,
    template: &Template<'_>,
    core_dofs: &[usize],
    scored_index: &[usize],
) -> Conformation {
    let Template { order, xyz } = template;
    assert_eq!(order.len(), xyz.len());
    let source: Vec<_> = order.iter().map(|&i| lig.ref_coords()[i]).collect();
    let (rot, t) = superpose(&source, xyz);
    let pivot = lig.root_pivot();
    let start = Conformation {
        position: t + rot * pivot - pivot,
        orientation: rot,
        torsions: vec![0.0; lig.n_torsions()],
    };
    if core_dofs.len() == 6 {
        return start;
    }
    let scratch = RefCell::new(EvalScratch::default());
    let value_grad = |c: &Conformation, grad: &mut Vec<f64>| {
        let s = &mut *scratch.borrow_mut();
        lig.world_coords_frames_into(
            c, &mut s.pos, &mut s.ref_axis, &mut s.ref_pivot, &mut s.world_axis, &mut s.world_pivot,
        );
        s.force.clear();
        s.force.resize(lig.n_scored(), Vec3::zeros());
        let mut loss = 0.0;
        for (&i, p) in order.iter().zip(xyz.iter()) {
            let d = s.pos[i] - p;
            s.force[scored_index[i]] = -2.0 * d;
            loss += d.norm_squared();
        }
        lig.dof_gradient_into(c, &s.pos, &s.world_axis, &s.world_pivot, &s.force, grad);
        loss
    };
    minimize_free(start, &value_grad, 30, core_dofs).conf
}

/// Per-child search settings. Mutations are scaled by the active torsion count.
#[derive(Clone, Copy, Debug)]
pub struct RefinementBudget {
    pub mutations: usize,
    pub random_starts: usize,
    pub polish_modes: usize,
}

impl Default for RefinementBudget {
    fn default() -> Self {
        Self { mutations: 128, random_starts: 12, polish_modes: 4 }
    }
}

/// Return the best pose and exact intermolecular energy before torsion correction.
/// This is the original single-search protocol.
pub fn refine(
    lig: &LigandModel,
    scorer: &Scorer,
    params: &SearchParams,
    templates: &[Template<'_>],
    compound_id: u64,
) -> (Conformation, f64) {
    refine_many(lig, scorer, params, templates, compound_id, &[params.seed], RefinementBudget::default())
        .pop().unwrap()
}

/// Fit each transferred starting pose once, then run one local search per seed.
/// Only the deterministic starting points are shared. Each search gets fresh
/// basins and proposals and performs its own final exact refinement. Results
/// are in seed order, independent of thread scheduling. Each template must
/// refer to distinct scored atoms with matching coordinates.
pub fn refine_many(
    lig: &LigandModel,
    scorer: &Scorer,
    params: &SearchParams,
    templates: &[Template<'_>],
    compound_id: u64,
    seeds: &[u64],
    budget: RefinementBudget,
) -> Vec<(Conformation, f64)> {
    assert!(!seeds.is_empty() && budget.polish_modes > 0);
    assert!(!templates.is_empty() || budget.random_starts > 0);
    let free = lig.active_torsions();
    let dofs = rigid_and_torsions(&free);
    let mut scored_index = vec![usize::MAX; lig.n_atoms()];
    for (k, i) in lig.scored_all_indices().into_iter().enumerate() {
        scored_index[i] = k;
    }
    let core: HashSet<_> = templates.iter().flat_map(|t| t.order.iter().copied()).collect();
    assert!(core.iter().all(|&i| scored_index[i] != usize::MAX), "unscored template atom");
    // Fit only the active torsions whose subtrees intersect at least one template.
    let sidechains = lig.rgroup_torsions(&core);
    let movers: Vec<_> = free.iter().copied().filter(|k| !sidechains.contains(k)).collect();
    let core_dofs = rigid_and_torsions(&movers);
    let scratch = RefCell::new(EvalScratch::default());
    let grid = |c: &Conformation, g: &mut Vec<f64>| {
        eval_value_grad(lig, scorer, &mut scratch.borrow_mut(), c, false, params.hunt_cap, g)
    };
    let local = |start| {
        let r = minimize_free(start, &grid, params.chain_iters, &dofs);
        (r.conf, scratch.borrow().search_key, 0)
    };
    let exact = |c: &Conformation, g: &mut Vec<f64>| {
        eval_value_grad(lig, scorer, &mut scratch.borrow_mut(), c, true, f64::INFINITY, g)
    };
    let mut initial: Vec<_> = templates.iter().map(|t| {
        local(fit(lig, t, &core_dofs, &scored_index))
    }).collect();
    let mut results = Vec::with_capacity(seeds.len());
    for (pass, seed) in seeds.iter().enumerate() {
        let mut rng = ChaCha8Rng::seed_from_u64(compound_id ^ seed.rotate_left(32));
        let mut pool = if pass + 1 == seeds.len() {
            std::mem::take(&mut initial)
        } else {
            initial.clone()
        };
        for _ in 0..budget.random_starts {
            pool.push(local(lig.random_in_box(&mut rng, params.center, params.size)));
        }
        // Mutate one DOF at a time, alternating exploitation of the best basin
        // with moves from another low-energy basin. Never freeze the core.
        pool.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut basins = Vec::new();
        for (c, e, _) in &pool {
            cluster_insert(&mut basins, c.clone(), *e, lig.scored_positions(c), 1.25, 6);
        }
        let mut delta = Vec::new();
        let mutations = budget.mutations * free.len().clamp(2, 14) / 6;
        for i in 0..mutations {
            let mut c = if i % 2 == 0 {
                pool[0].0.clone()
            } else {
                basins[rng.gen_range(0..basins.len())].0.clone()
            };
            apply_mutation(&mut c, &mut rng, &free, MutationStyle::Refine { scale: 0.9 }, &mut delta);
            let trial = local(c);
            let xyz = scratch.borrow().atoms.iter().map(|a| a.pos).collect();
            cluster_insert(&mut basins, trial.0.clone(), trial.1, xyz, 1.25, 6);
            let j = pool.partition_point(|p| p.1 < trial.1);
            pool.insert(j, trial);
        }
        let best = cluster_merge(lig, pool, 1.25, budget.polish_modes).into_iter().map(|p| {
            let r = lig.minimize_final(p.conf, &dofs, |start, free| {
                minimize_free(start, &exact, params.polish_iters, free)
            });
            let e = scorer.intermolecular(&lig.scored_atoms(&r.conf));
            (r.conf, e)
        }).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        results.push(best);
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use ist_core::{atom_types::XsType, geometry::rmsd, scoring::ScoredAtom};
    use ist_io::pdbqt;
    use nalgebra::UnitQuaternion;

    // A hydrogen between scored atoms makes an off-by-one scored index visible.
    const INPUT: &str = "\
ROOT
ATOM      1  N   LIG A   1       0.000   0.000   0.000  0.00  0.00    +0.000 N
ATOM      2  H   LIG A   1      -0.900   0.000   0.000  0.00  0.00    +0.000 HD
ATOM      3  C   LIG A   1       1.500   0.000   0.000  0.00  0.00    +0.000 C
ATOM      4  C   LIG A   1       0.000   1.500   0.000  0.00  0.00    +0.000 C
ENDROOT
BRANCH   3   5
ATOM      5  C   LIG A   1       2.200   1.300   0.000  0.00  0.00    +0.000 C
ATOM      6  C   LIG A   1       3.700   1.300   0.000  0.00  0.00    +0.000 C
ENDBRANCH   3   5
TORSDOF 1
";

    #[test]
    fn fit_recovers_twisted_core_with_interleaved_hydrogen() {
        let lig = LigandModel::new(&pdbqt::parse_str(INPUT).unwrap());
        let order = [4, 3, 0, 2, 5];
        let goal = Conformation {
            position: Vec3::new(2.0, 3.0, -1.0),
            orientation: UnitQuaternion::from_scaled_axis(Vec3::new(0.2, -1.1, 0.5)),
            torsions: vec![1.9],
        };
        let xyz = lig.world_coords(&goal);
        let target: Vec<_> = order.iter().map(|&i| xyz[i]).collect();
        let tpl = Template { order: &order, xyz: &target };
        let c = fit(&lig, &tpl, &rigid_and_torsions(&[0]), &[0, usize::MAX, 1, 2, 3, 4]);
        assert!(rmsd(&lig.world_coords(&c), &xyz) < 1e-3);
    }

    #[test]
    fn deterministic_with_exact_rescoring() {
        let lig = LigandModel::new(&pdbqt::parse_str(INPUT).unwrap());
        let p = SearchParams::default();
        let receptor = [ScoredAtom { pos: Vec3::new(3.0, 3.0, 2.5), xs: XsType::CarbonH }];
        let scorer = Scorer::new(&receptor, p.center, p.size);
        let order = [0, 2, 3, 4, 5];
        let xyz: Vec<_> = order.iter().map(|&i| lig.ref_coords()[i]).collect();
        let t = [Template { order: &order, xyz: &xyz }];
        let (c, e) = refine(&lig, &scorer, &p, &t, 123);
        let (_, e2) = refine(&lig, &scorer, &p, &t, 123);
        assert_eq!(e, e2);
        assert_eq!(e, scorer.intermolecular(&lig.scored_atoms(&c)));
    }

    #[test]
    fn sharing_fitted_starts_keeps_every_seed_independent() {
        let lig = LigandModel::new(&pdbqt::parse_str(INPUT).unwrap());
        let mut p = SearchParams::default();
        let receptor = [ScoredAtom { pos: Vec3::new(3.0, 3.0, 2.5), xs: XsType::CarbonH }];
        let scorer = Scorer::new(&receptor, p.center, p.size);
        let order = [0, 2, 3, 4, 5];
        let xyz: Vec<_> = order.iter().map(|&i| lig.ref_coords()[i]).collect();
        let templates = [Template { order: &order, xyz: &xyz }];
        let seeds = [7, 137, 2027];
        let budget = RefinementBudget { mutations: 24, random_starts: 2, polish_modes: 2 };
        let together = refine_many(&lig, &scorer, &p, &templates, 123, &seeds, budget);
        for (&seed, (pose, energy)) in seeds.iter().zip(together) {
            p.seed = seed;
            let (independent, e) = refine_many(&lig, &scorer, &p, &templates, 123, &[seed], budget)
                .pop().unwrap();
            assert_eq!(energy, e);
            assert_eq!(lig.world_coords(&pose), lig.world_coords(&independent));
            assert_eq!(energy, scorer.intermolecular(&lig.scored_atoms(&pose)));
        }
    }

    #[test]
    fn macrocycle_remains_closed_after_polish() {
        let mol = pdbqt::parse_str(include_str!("../../tests/data/ring.pdbqt")).unwrap();
        let lig = LigandModel::new(&mol);
        let p = SearchParams::default();
        let scorer = Scorer::new(&[], p.center, p.size);
        let order = lig.scored_all_indices();
        let mut open = Conformation::identity(lig.n_torsions());
        open.torsions[2] = 0.9;
        let coords = lig.scored_positions(&open);
        let tpl = Template { order: &order, xyz: &coords };
        let (conf, _) = refine(&lig, &scorer, &p, &[tpl], 456);
        let pos = lig.world_coords(&conf);
        for &(carbon, dummy) in &mol.glue_pairs {
            assert!((pos[carbon] - pos[dummy]).norm() <= pdbqt::GLUE_TOLERANCE);
        }
    }
}
