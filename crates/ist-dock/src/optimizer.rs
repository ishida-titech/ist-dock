//! 局所最適化（M2 / 高速化）。
//!
//! 目的関数（リガンドポーズのエネルギー）に対し **BFGS（逆ヘシアン近似）＋ バックトラッキング
//! 直線探索**で局所最小化する。状態は Conformation の局所増分（並進3＋回転3＋torsion n）。
//!
//! 勾配は **解析的勾配**（`value_grad` クロージャ）を使う。解析的勾配を持たない呼び出し側
//! （Phase 3 の Δエネルギー等）向けに有限差分版 `minimize_free_fd` も用意する。
//! `free` は最適化する **全 DOF インデックス**（並進=0..3, 回転=3..6, torsion k=6+k）の部分集合。

use ist_core::geometry::sqrt_below;
use nalgebra::{DMatrix, DVector};

use crate::ligand::Conformation;

/// 有限差分の刻み幅（Å / rad）。
const GRAD_EPS: f64 = 1e-4;
/// Armijo 条件の係数。
const ARMIJO_C1: f64 = 1e-4;

/// 直線探索の初期ステップで許す **1 反復あたりの最大並進**（Å）。
///
/// 初期ステップは生の勾配単位なので、初回の方向（最急降下 p = −grad）では試行変位が
/// `step · ‖grad‖` になる。激突配置（勾配ノルム 100 超）では一歩が数十 Å・数十 rad に
/// なる。降下法としては正しいが、**摂動の大きさが移動の大きさを決めていない制御外の
/// 大域拡散**であり、激突回避が初期歩幅の単位の副作用として働いていた。
/// そこで初期ステップを自由度ブロックごとに切る。
///
/// 動機づけの元になった別測定（**本リポジトリでは再現していない**）では、探索段の
/// 局所最適化の 5–17% が初手で 5 Å 以上並進し、最大 20.3 Å（箱の一辺は 10.5–16.5 Å）、
/// 回転は最大 96 rad と報告されている。本リポジトリで確認したのは効果の測定
/// （MANUAL.md §3「局所最適化の初期ステップの上限」）のみである。
const MAX_TRANS_STEP: f64 = 2.0;
/// 同、**1 反復あたりの最大角度**（rad）。回転ベクトル（3 次元）と全ねじれに別々に適用する。
const MAX_ANGLE_STEP: f64 = 0.6;

/// 局所最適化の結果。
pub struct LocalResult {
    pub conf: Conformation,
    pub energy: f64,
}

/// 全 DOF（並進3＋回転3＋torsion n）のインデックス。
pub fn all_dofs(dim: usize) -> Vec<usize> {
    (0..dim).collect()
}

/// 剛体 6 自由度 ＋ 指定 R 基 torsion の DOF インデックス（Phase 1 の Scaffold 固定探索用）。
pub fn rigid_and_torsions(free_torsions: &[usize]) -> Vec<usize> {
    let mut v: Vec<usize> = (0..6).collect();
    v.extend(free_torsions.iter().map(|&t| 6 + t));
    v
}

/// 指定 torsion のみの DOF インデックス（Phase 3 の R 基最適化用）。
pub fn torsions_only(free_torsions: &[usize]) -> Vec<usize> {
    free_torsions.iter().map(|&t| 6 + t).collect()
}

/// 融合クロージャ `value_grad`（値を返し、全 DOF＝長さ dim の勾配を渡されたバッファへ書き込む）を用いて、
/// `free` で指定した DOF 部分空間のみ BFGS 局所最小化する。勾配は本関数が `free` に射影する。
///
/// **Vina 型 fused line search**: 直線探索の各試行で `value_grad` を呼び（値＋勾配を一括計算）、Armijo 判定
/// には値のみ使う。採択試行の勾配をバッファに残して BFGS 更新へ再利用し、採択後の別 `value_grad` 評価を
/// 省く（1 反復の full-objective 評価パスを value~2.1＋value_grad 1 = 3.1 から ~2.1 へ削減）。
///
/// 不変条件（呼び出し側のバッファ再利用に利用）: `free` が非空のとき、**最後に評価する `value_grad` は
/// 返却する `conf` 上で呼ばれる**（収束 break・直線探索失敗 break・通常更新のいずれでも成立）。これにより
/// `value_grad` 側スクラッチは返却 conf の中間量を保持する。
pub fn minimize_free<F>(
    start: Conformation,
    value_grad: &F,
    max_iter: usize,
    free: &[usize],
) -> LocalResult
where
    F: Fn(&Conformation, &mut Vec<f64>) -> f64,
{
    let n = free.len();
    let mut gbuf: Vec<f64> = Vec::new();
    if n == 0 {
        let energy = value_grad(&start, &mut gbuf);
        return LocalResult {
            conf: start,
            energy,
        };
    }

    let dim = start.dim();
    let project = |gfull: &[f64]| -> DVector<f64> {
        DVector::from_iterator(n, free.iter().map(|&i| gfull[i]))
    };
    // `to_full` の毎試行アロク（`vec![0.0; dim]`, 直線探索で最大 40×/反復）を避ける再利用バッファ。
    let mut delta_full = vec![0.0; dim];

    let mut conf = start;
    let mut energy = value_grad(&conf, &mut gbuf);
    let mut grad = project(&gbuf);
    let mut hinv = DMatrix::<f64>::identity(n, n);
    // BFGS 逆ヘシアン更新の作業行列（反復毎の n×n `DMatrix` 5–7 枚確保を回避）。
    let mut ws = BfgsWorkspace::new(n);
    // 直線探索の初期ステップをウォームスタート: 生の勾配単位で 1.0 は過大になりやすく毎反復多数の
    // 後退を招く。前回採択ステップを起点（×2, 上限 1.0）にして後退回数を減らす（Newton 域では 1.0 に復帰）。
    let mut step_init: f64 = 1.0;

    for _ in 0..max_iter {
        if sqrt_below(grad.norm_squared(), 1e-4).is_some() {
            break;
        }
        // 探索方向 p = -Hinv * grad。降下方向でなければ最急降下へフォールバック。
        let mut p = -(&hinv * &grad);
        if p.dot(&grad) >= 0.0 {
            p = -grad.clone();
            set_identity(&mut hinv);
        }

        // バックトラッキング直線探索（Armijo）。各試行で value+gradient を一括評価し、Armijo 判定には
        // 値のみ使う。採択試行の勾配は gbuf に残り BFGS 更新へ再利用される。初期ステップはウォームスタート値。
        let g_dot_p = grad.dot(&p);
        // 初期ステップを自由度ブロックごとに切る: 並進 ‖Δ‖ <= MAX_TRANS_STEP Å、
        // 回転ベクトル ‖Δ‖ <= MAX_ANGLE_STEP rad、全ねじれ ‖Δ‖ <= MAX_ANGLE_STEP rad。
        // ノルム 0 のブロックは飛ばす。上限より小さい歩幅には触らない（min のみ）。
        // 後退（×0.5）・Armijo 判定・ウォームスタートは従来どおり。
        let (mut sq_tr, mut sq_rot, mut sq_tor) = (0.0, 0.0, 0.0);
        for (j, &idx) in free.iter().enumerate() {
            let v = p[j] * p[j];
            if idx < 3 {
                sq_tr += v;
            } else if idx < 6 {
                sq_rot += v;
            } else {
                sq_tor += v;
            }
        }
        let mut step = step_init;
        for (sq, cap) in [
            (sq_tr, MAX_TRANS_STEP),
            (sq_rot, MAX_ANGLE_STEP),
            (sq_tor, MAX_ANGLE_STEP),
        ] {
            if sq > 0.0 {
                step = step.min(cap / sq.sqrt());
            }
        }
        let mut accepted = false;
        let mut new_conf = conf.clone();
        let mut new_energy = energy;
        for _ in 0..40 {
            let s = step * &p;
            let mut trial = conf.clone();
            fill_full(&mut delta_full, &s, free);
            trial.apply_delta(&delta_full);
            let e = value_grad(&trial, &mut gbuf);
            if e <= energy + ARMIJO_C1 * step * g_dot_p {
                new_conf = trial;
                new_energy = e;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            // 直線探索失敗（収束近傍）。不変条件（返却 conf 上で最後の value_grad が呼ばれる）を保つため、
            // 返却する conf 上で value_grad を再評価してスクラッチ／gbuf を復旧する。
            value_grad(&conf, &mut gbuf);
            break;
        }
        // 次反復のウォームスタート: 採択ステップを ×2（上限 1.0）。
        step_init = (step * 2.0).min(1.0);

        let s = step * &p;
        // gbuf は採択試行（=new_conf）の全 DOF 勾配を保持。
        let new_grad = project(&gbuf);
        let y = &new_grad - &grad;
        let sy = s.dot(&y);
        if sy > 1e-10 {
            bfgs_inverse_update(&mut hinv, &s, &y, sy, &mut ws);
        }
        conf = new_conf;
        energy = new_energy;
        grad = new_grad;
    }

    LocalResult { conf, energy }
}

/// `free` DOF 部分空間のベクトル `r` を全 DOF 長（非 free は 0）へ書き戻す（再利用バッファ版 `to_full`）。
#[inline]
fn fill_full(full: &mut [f64], r: &DVector<f64>, free: &[usize]) {
    full.iter_mut().for_each(|v| *v = 0.0);
    for (j, &idx) in free.iter().enumerate() {
        full[idx] = r[j];
    }
}

/// 既存 n×n 行列を単位行列に上書き（`DMatrix::identity` の再確保を避ける）。
#[inline]
fn set_identity(m: &mut DMatrix<f64>) {
    m.fill(0.0);
    m.fill_diagonal(1.0);
}

/// BFGS 逆ヘシアン更新の作業ベクトル（Hy=Hinv·y）。反復間で再利用しアロクを避ける。
struct BfgsWorkspace {
    hy: DVector<f64>,
}

impl BfgsWorkspace {
    fn new(n: usize) -> Self {
        BfgsWorkspace { hy: DVector::zeros(n) }
    }
}

/// 解析的勾配を持たない呼び出し側向け: 値クロージャだけから有限差分勾配を作って最小化する。
pub fn minimize_free_fd<V>(
    start: Conformation,
    value: &V,
    max_iter: usize,
    free: &[usize],
) -> LocalResult
where
    V: Fn(&Conformation) -> f64,
{
    let value_grad = |c: &Conformation, g: &mut Vec<f64>| -> f64 {
        let v = value(c);
        *g = fd_grad(value, c, free);
        v
    };
    minimize_free(start, &value_grad, max_iter, free)
}

/// `free` の DOF のみ中心差分で勾配を求める（全 DOF 長、非 free は 0）。
fn fd_grad<V: Fn(&Conformation) -> f64>(value: &V, conf: &Conformation, free: &[usize]) -> Vec<f64> {
    let dim = conf.dim();
    let mut g = vec![0.0; dim];
    let mut d = vec![0.0; dim];
    for &idx in free {
        d[idx] = GRAD_EPS;
        let mut cp = conf.clone();
        cp.apply_delta(&d);
        let fp = value(&cp);
        d[idx] = -GRAD_EPS;
        let mut cm = conf.clone();
        cm.apply_delta(&d);
        let fm = value(&cm);
        d[idx] = 0.0;
        g[idx] = (fp - fm) / (2.0 * GRAD_EPS);
    }
    g
}

/// BFGS 逆ヘシアン更新（rank-2 形, O(n²)）: Hinv ← Hinv − ρ(s·Hyᵀ + Hy·sᵀ) + ρ(1 + ρ·yHy)·s·sᵀ
/// （Hy=Hinv·y, yHy=yᵀHy, ρ=1/sy）。積形 (I−ρsyᵀ)Hinv(I−ρysᵀ)+ρssᵀ と数学的に等価だが n×n 密行列積
/// （O(n³)×2）を matvec 1 回＋外積 2 本（O(n²)）に置き換える（AutoDock Vina と同形）。アロク回避のため
/// 作業ベクトル `ws.hy` を再利用する。Hinv は対称（単位行列始点＋rank-2 更新が対称保存）。
fn bfgs_inverse_update(
    hinv: &mut DMatrix<f64>,
    s: &DVector<f64>,
    y: &DVector<f64>,
    sy: f64,
    ws: &mut BfgsWorkspace,
) {
    // 逆ヘシアンの rank-2 更新（O(n²)）:
    //   Hy = Hinv·y,  yHy = yᵀHy,  ρ = 1/sy
    //   Hinv ← Hinv − ρ(s·Hyᵀ + Hy·sᵀ) + ρ(1 + ρ·yHy)·s·sᵀ
    // 積形 (I−ρsyᵀ)Hinv(I−ρysᵀ)+ρssᵀ と数学的に等価だが密行列積(O(n³)×2)を避ける（Vina と同形）。
    // Hinv は対称（単位行列始点＋各 rank-2 更新が対称保存）なので yᵀHinv=(Hinv·y)ᵀ を使える。
    let rho = 1.0 / sy;
    let n = s.len();
    hinv.mul_to(y, &mut ws.hy); // Hy = Hinv·y（O(n²)）
    let coeff = rho * (1.0 + rho * y.dot(&ws.hy));
    let hy = &ws.hy;
    for i in 0..n {
        let (si, hyi) = (s[i], hy[i]);
        for j in 0..n {
            hinv[(i, j)] += coeff * si * s[j] - rho * (si * hy[j] + hyi * s[j]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ist_core::geometry::Vec3;

    // 並進のみの二次関数で BFGS が最小（原点）へ収束するか（有限差分版）。
    #[test]
    fn minimizes_quadratic_translation() {
        let start = Conformation {
            position: Vec3::new(3.0, -2.0, 1.0),
            orientation: nalgebra::UnitQuaternion::identity(),
            torsions: vec![],
        };
        let f = |c: &Conformation| c.position.norm_squared();
        let res = minimize_free_fd(start.clone(), &f, 50, &all_dofs(start.dim()));
        assert!(res.energy < 1e-6, "energy {}", res.energy);
        assert!(res.conf.position.norm() < 1e-3);
    }

    // 初期ステップの上限: 勾配ノルムの大きい二次関数を 1 反復だけ回し、変位が上限以内か。
    // 上限が無ければ p = −grad で 1 反復に 20 Å 進む（勾配ノルム 20）。
    #[test]
    fn caps_first_step_displacement() {
        let start = Conformation {
            position: Vec3::new(10.0, 0.0, 0.0),
            orientation: nalgebra::UnitQuaternion::identity(),
            torsions: vec![],
        };
        // f = |x|^2 → grad = 2x、開始点の勾配ノルムは 20。
        let f = |c: &Conformation| c.position.norm_squared();
        let res = minimize_free_fd(start.clone(), &f, 1, &all_dofs(start.dim()));
        let moved = (res.conf.position - start.position).norm();
        assert!(
            moved <= MAX_TRANS_STEP + 1e-6,
            "1 反復の並進 {moved} が上限 {MAX_TRANS_STEP} を超えた"
        );
        // 上限が効いてもなお降下していること（Armijo 採択）。
        assert!(res.energy < start.position.norm_squared() - 1e-9);
        // 反復を重ねれば収束する（上限は収束性を壊さない）。
        let res50 = minimize_free_fd(start.clone(), &f, 50, &all_dofs(start.dim()));
        assert!(res50.conf.position.norm() < 1e-3, "pos {}", res50.conf.position.norm());
    }

    // 角度側の上限: ねじれのみの自由度で 1 反復の変位が上限以内か。
    #[test]
    fn caps_first_step_torsion() {
        let start = Conformation {
            position: Vec3::new(0.0, 0.0, 0.0),
            orientation: nalgebra::UnitQuaternion::identity(),
            torsions: vec![5.0, -5.0],
        };
        // grad = 2θ → 勾配ノルムは 2·‖(5,−5)‖ ≈ 14.14。
        let f = |c: &Conformation| c.torsions.iter().map(|t| t * t).sum::<f64>();
        let res = minimize_free_fd(start.clone(), &f, 1, &torsions_only(&[0, 1]));
        let moved = ((res.conf.torsions[0] - start.torsions[0]).powi(2)
            + (res.conf.torsions[1] - start.torsions[1]).powi(2))
        .sqrt();
        assert!(
            moved <= MAX_ANGLE_STEP + 1e-6,
            "1 反復のねじれ変位 {moved} が上限 {MAX_ANGLE_STEP} を超えた"
        );
    }

    // torsion 限定最適化は torsion のみ動かし、並進・回転（コア）は固定したまま。
    #[test]
    fn minimize_torsions_locks_rigid_dofs() {
        let start = Conformation {
            position: Vec3::new(3.0, -2.0, 1.0),
            orientation: nalgebra::UnitQuaternion::identity(),
            torsions: vec![0.0],
        };
        let f = |c: &Conformation| (c.torsions[0] - 0.5).powi(2) + c.position.norm_squared();
        let res = minimize_free_fd(start.clone(), &f, 50, &torsions_only(&[0]));
        assert!((res.conf.torsions[0] - 0.5).abs() < 1e-3, "torsion {}", res.conf.torsions[0]);
        assert!((res.conf.position - start.position).norm() < 1e-12);
    }
}
