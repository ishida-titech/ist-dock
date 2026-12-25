//! Meeko のマクロ環を閉じる。G は非結合項・RMSD には含めず、対応先の CG と
//! G の距離だけを拘束する。切断の両方向を拘束すると結合長と両端の結合角が保たれる。

use ist_core::geometry::Vec3;
use ist_io::pdbqt::GLUE_TOLERANCE;

use crate::ligand::{Conformation, LigandModel};
use crate::optimizer::LocalResult;

/// 遠方では線形、原点では滑らかで勾配ゼロ。単位は kcal/mol/Å と Å。
/// 非結合項の距離カットオフや hunt_cap は適用しない。
const SLOPE: f64 = 50.0;
const WIDTH: f64 = 0.05;

#[derive(Debug, Clone)]
pub(crate) struct GluePair {
    carbon: usize,
    dummy: usize,
    /// 片方だけを回す (fragment, 動く原子)。両方が回ると距離は不変。
    rotations: Vec<(usize, usize)>,
}

impl GluePair {
    pub(crate) fn new((carbon, dummy): (usize, usize), subtree: &[Vec<usize>]) -> Self {
        let rotations = subtree
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(
                |(f, atoms)| match (atoms.contains(&carbon), atoms.contains(&dummy)) {
                    (true, false) => Some((f, carbon)),
                    (false, true) => Some((f, dummy)),
                    _ => None,
                },
            )
            .collect();
        Self {
            carbon,
            dummy,
            rotations,
        }
    }

    fn distance2(&self, pos: &[Vec3]) -> f64 {
        (pos[self.carbon] - pos[self.dummy]).norm_squared()
    }

    fn potential(&self, pos: &[Vec3]) -> (f64, f64) {
        let r = (self.distance2(pos) + WIDTH * WIDTH).sqrt();
        (SLOPE * (r - WIDTH), SLOPE / r)
    }
}

impl LigandModel {
    /// 全原子座標から閉環拘束のエネルギーだけを計算する。
    pub fn closure_energy(&self, pos: &[Vec3]) -> f64 {
        self.glue.iter().map(|pair| pair.potential(pos).0).sum()
    }

    /// G は通常の力配列に存在しないので、CG と G の両側を直接 DOF に射影する。
    /// 分子全体の並進・回転には寄与しない。
    pub(crate) fn closure_value_grad(
        &self,
        pos: &[Vec3],
        axis: &[Vec3],
        pivot: &[Vec3],
        grad: &mut [f64],
    ) -> f64 {
        let mut energy = 0.0;
        for pair in &self.glue {
            let (e, scale) = pair.potential(pos);
            energy += e;
            let dc = (pos[pair.carbon] - pos[pair.dummy]) * scale;
            for &(f, i) in &pair.rotations {
                let g = if i == pair.carbon { dc } else { -dc };
                grad[6 + f - 1] += axis[f].dot(&(pos[i] - pivot[f]).cross(&g));
            }
        }
        energy
    }

    /// 最終最適化で閉じなかった場合だけ、環を開くねじれを入力値に固定して再最適化。
    /// 剛体配置・側鎖は再探索できる。出力座標とエネルギーは必ず同じ配座に由来する。
    pub fn minimize_final(
        &self,
        start: Conformation,
        free: &[usize],
        minimize: impl Fn(Conformation, &[usize]) -> LocalResult,
    ) -> LocalResult {
        let result = minimize(start, free);
        if self.glue.is_empty() {
            return result;
        }
        let pos = self.world_coords(&result.conf);
        if self
            .glue
            .iter()
            .all(|pair| pair.distance2(&pos) <= GLUE_TOLERANCE.powi(2))
        {
            return result;
        }

        let mut retry = result.conf;
        let mut remaining = free.to_vec();
        for pair in &self.glue {
            for &(f, _) in &pair.rotations {
                retry.torsions[f - 1] = 0.0;
                remaining.retain(|&i| i != 6 + f - 1);
            }
        }
        minimize(retry, &remaining)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::energy::Scorer;
    use crate::optimizer::{minimize_free, torsions_only};
    use crate::search::{SearchKind, SearchParams, dock};
    use ist_io::config::Ranking;
    use ist_io::pdbqt;

    const RING: &str = include_str!("../tests/data/ring.pdbqt");

    fn ring() -> LigandModel {
        let mol = pdbqt::parse_str(RING).unwrap();
        assert_eq!(mol.glue_pairs, [(6, 13), (12, 7)]);
        let lig = LigandModel::new(&mol);
        assert_eq!(lig.n_scored(), 12);
        // 各腕の末端は G だけが軸から外れている。
        assert_eq!(lig.active_torsions().len(), 10);
        lig
    }

    #[test]
    fn gradient_includes_both_arms_and_dummy_only_torsions() {
        let lig = ring();
        let mut conf = Conformation::identity(10);
        let mut grad = vec![0.0; conf.dim()];
        let (pos, axes, pivots) = lig.world_coords_frames(&conf);
        assert_eq!(lig.closure_value_grad(&pos, &axes, &pivots, &mut grad), 0.0);
        assert!(grad.iter().all(|&v| v == 0.0));

        conf.torsions[0] = 1.3;
        conf.torsions[6] = -0.4;
        conf.apply_delta(&[1.0, -3.0, 2.0, 0.2, -0.1, 0.6]);
        let (pos, axes, pivots) = lig.world_coords_frames(&conf);
        let energy = lig.closure_value_grad(&pos, &axes, &pivots, &mut grad);
        assert_eq!(energy, lig.closure_energy(&pos));
        assert!(grad[10].abs() > 1e-3 && grad[15].abs() > 1e-3);
        for (k, &analytic) in grad.iter().enumerate() {
            let at = |step| {
                let mut moved = conf.clone();
                let mut d = vec![0.0; conf.dim()];
                d[k] = step;
                moved.apply_delta(&d);
                lig.closure_energy(&lig.world_coords(&moved))
            };
            let numeric = (at(1e-6) - at(-1e-6)) / 2e-6;
            assert!(
                (analytic - numeric).abs() < 1e-5,
                "DOF {k}: {analytic} vs {numeric}"
            );
        }
    }

    #[test]
    fn flexible_minimization_repairs_short_and_long_bonds_without_fallback() {
        let lig = ring();
        let length = |p: &[Vec3]| (p[6] - p[12]).norm();
        let reference = length(lig.ref_coords());
        let mut errors = Vec::new();
        for angle in [-0.25, 0.25] {
            let mut start = Conformation::identity(10);
            start.torsions[1] = angle;
            errors.push(length(&lig.world_coords(&start)) - reference);
            let result = minimize_free(
                start,
                &|c, grad| {
                    let (pos, axis, pivot) = lig.world_coords_frames(c);
                    grad.fill(0.0);
                    grad.resize(c.dim(), 0.0);
                    lig.closure_value_grad(&pos, &axis, &pivot, grad)
                },
                80,
                &torsions_only(&lig.active_torsions()),
            );
            assert!(result.energy < 1e-6, "{}", result.energy);
            assert!((length(&lig.world_coords(&result.conf)) - reference).abs() < 1e-4);
        }
        assert!(errors[0] * errors[1] < 0.0, "{errors:?}");
    }

    #[test]
    fn final_retry_locks_only_ring_torsions_and_rescores() {
        let lig = ring();
        let mut start = Conformation::identity(10);
        start.torsions[0] = 2.5;
        start.position.x = 1.0;
        let result = lig.minimize_final(start, &[0, 6], |conf, dofs| {
            let energy = lig.closure_energy(&lig.world_coords(&conf));
            if energy == 0.0 {
                assert_eq!(dofs, &[0]);
            } else {
                assert_eq!(dofs, &[0, 6]);
            }
            LocalResult { conf, energy }
        });
        assert_eq!(result.energy, 0.0);
        assert_eq!(result.conf.position.x, 1.0);
    }

    #[test]
    fn all_output_modes_preserve_cut_length_and_angles() {
        let lig = ring();
        let scorer = Scorer::new(&[], Vec3::zeros(), Vec3::repeat(20.0));
        let geometry = |p: &[Vec3]| {
            let bond = p[12] - p[6];
            [
                bond.norm(),
                bond.angle(&(p[5] - p[6])),
                (-bond).angle(&(p[11] - p[12])),
            ]
        };
        let reference = geometry(lig.ref_coords());
        for (kind, ranking) in [
            (SearchKind::Drift, Ranking::Polish),
            (SearchKind::Tpe, Ranking::Vina),
        ] {
            let params = SearchParams {
                kind,
                ranking,
                n_runs: 1,
                n_steps: 3,
                ..Default::default()
            };
            let (modes, _) = dock(&lig, &scorer, &params);
            assert!(!modes.is_empty());
            for mode in modes {
                let pos = lig.world_coords(&mode.conf);
                let written = pdbqt::write_pose(RING, &pos).unwrap();
                let output = pdbqt::parse_str(&written).unwrap();
                let p: Vec<_> = output.atoms.iter().map(|a| a.pos).collect();
                let actual = geometry(&p);
                let [dl, da, db] = std::array::from_fn(|i| (actual[i] - reference[i]).abs());
                assert!(dl < 0.052 && da.to_degrees() < 2.1 && db.to_degrees() < 2.1);
                let intra = lig.intramolecular(&lig.scored_atoms_at(&pos), f64::INFINITY);
                assert_eq!(mode.features.exact_intra, intra + lig.closure_energy(&pos));
            }
        }
    }
}
