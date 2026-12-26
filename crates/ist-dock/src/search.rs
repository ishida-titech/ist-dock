//! グローバル探索（M2）。
//!
//! Vina 流の反復局所探索（Monte Carlo）: ランダム初期配置から「摂動 → 局所最適化 →
//! Metropolis 受理」を繰り返し、複数の独立 run で最良ポーズを探す。`rand_chacha` の
//! 固定シードで完全に決定論的。

use std::cell::RefCell;

use ist_core::geometry::{rmsd_below, Vec3};
use ist_core::scoring::ScoredAtom;
use ist_io::config::{RankKey, Ranking, SkipLocal};
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::energy::Scorer;
use crate::ligand::{Conformation, LigandModel};
use crate::optimizer::{minimize_free, rigid_and_torsions};
use crate::qvina::{dof_vector, project_grad, HistoryBuffer, QVinaParams};
use crate::tpe::{self, TpeParams};

/// ポーズ評価の再利用バッファ（ゼロアロケーション探索用）。run ごと（または polish ループごと）に
/// 1 つ確保し、毎ステップ・直線探索試行で使い回す。`minimize_free` は per-run で逐次のため、
/// `RefCell` 経由の内部可変で `Fn` クロージャから安全に再利用できる（スレッド間共有しない）。
#[derive(Default)]
struct EvalScratch {
    pos: Vec<Vec3>,
    ref_axis: Vec<Vec3>,
    ref_pivot: Vec<Vec3>,
    world_axis: Vec<Vec3>,
    world_pivot: Vec<Vec3>,
    atoms: Vec<ScoredAtom>,
    force: Vec<Vec3>,
    /// 直近に評価した conformation の scored 原子 world 座標（RMSD クラスタリングの再計算回避用）。
    scored_pos: Vec<Vec3>,
    /// 候補保持用。既定は分子間項（箱の罰則込み）＋閉環拘束。
    /// rank_by_objective なら MC 受理・BFGS と同じ全目的関数。
    search_key: f64,
    /// このバッファで行ったエネルギー評価回数（value/value_grad 呼び出し数）。探索アルゴリズムの
    /// 仕事量を計測し drift/vina モードを比較するための診断カウンタ。
    evals: u64,
}

/// 分子内項に渡す hunt_cap: polish（exact）は cap 無し＝authentic、探索（`!exact`）は `cap`。
#[inline]
fn intra_cap(exact: bool, cap: f64) -> f64 {
    if exact {
        f64::INFINITY
    } else {
        cap
    }
}

/// 値＋解析的勾配（全 DOF）。`exact=true` で厳密 f64 表面（polish 用）、false で探索バックエンド。
/// 勾配は渡された `out`（dim 長へリサイズ）へ書き込み、値を返す（Vec を毎回確保しない＝直線探索の
/// 各試行で融合評価してもアロクしない）。その他（world 座標・原子・力）もバッファ再利用。
fn eval_value_grad(
    lig: &LigandModel,
    scorer: &Scorer,
    s: &mut EvalScratch,
    c: &Conformation,
    exact: bool,
    cap: f64,
    out: &mut Vec<f64>,
) -> f64 {
    s.evals += 1;
    lig.world_coords_frames_into(
        c, &mut s.pos, &mut s.ref_axis, &mut s.ref_pivot, &mut s.world_axis, &mut s.world_pivot,
    );
    lig.scored_atoms_into(&s.pos, &mut s.atoms);
    // scored 原子 world 座標を控える（cluster_insert の RMSD 用。world_coords 再計算を避ける）。
    s.scored_pos.clear();
    s.scored_pos.extend(s.atoms.iter().map(|a| a.pos));
    s.force.clear();
    s.force.resize(s.atoms.len(), Vec3::zeros());
    let mut e = if exact {
        scorer.exact_value_and_force(&s.atoms, &mut s.force)
    } else {
        scorer.value_and_force(&s.atoms, &mut s.force, cap)
    };
    s.search_key = e; // 順位付け用に分子間項を控える（intra 加算前。箱内 box=0）。
    let intra_cap = intra_cap(exact, cap);
    // 探索（!exact）は LUT 版、polish（exact）は厳密版（出力の厳密性を保つ）。
    e += if exact {
        lig.intramolecular_value_grad(&s.atoms, &mut s.force, intra_cap)
    } else {
        lig.intramolecular_fast_value_grad(&s.atoms, &mut s.force, intra_cap)
    };
    lig.dof_gradient_into(c, &s.pos, &s.world_axis, &s.world_pivot, &s.force, out);
    // 閉環は通常の分子内項と異なり、inter 基準の候補保持でも開環を優遇しない。
    if !lig.glue.is_empty() {
        let closure = lig.closure_value_grad(&s.pos, &s.world_axis, &s.world_pivot, out);
        e += closure;
        s.search_key += closure;
    }
    // ねじれポテンシャル（A-2）。原子座標を経由しないので、**DOF 勾配が出来た後**に
    // torsion 成分（`out[6 + k]`）へ直接足す。係数 0（既定）なら何もしない。
    // `torsion_polish_only` のときは大域探索（`!exact`）では足さず、polish（`exact`）だけで足す。
    if exact || !lig.torsion_polish_only() {
        e += lig.torsional_value_grad(c, out);
    }
    // 順位キーを全目的関数にする設定（段 101）。各 run の候補保持（`cluster_insert`）は
    // `s.search_key` を読むので、ここで全目的関数に置き換える。
    if lig.rank_by_objective() {
        s.search_key = e;
    }
    e
}

/// 探索パラメータ。
#[derive(Debug, Clone)]
pub struct SearchParams {
    pub center: Vec3,
    pub size: Vec3,
    pub seed: u64,
    /// 独立 run 数（探索の網羅性）。
    pub n_runs: usize,
    /// 各 run の MC ステップ数。
    pub n_steps: usize,
    /// ILS 鎖の各ステップの局所最適化反復（浅く保ち、鎖を基底間でドリフトさせ広く探索する）。
    pub chain_iters: usize,
    /// 代表ポーズの最終精密化の反復（厳密 f64 表面で厚く収束）。
    pub polish_iters: usize,
    /// **run 間のマージと最終出力**のポーズ RMSD クラスタリング閾値（Å）。これ未満を同一モードとみなす。
    /// run 内のプールには使わない（そちらは `min_rmsd`）。AutoDock Vina も 2 段で別の基準を使う。
    pub cluster_rmsd: f64,
    /// **run 内のプール**に保持するポーズを区別する RMSD 閾値（Å）。これ未満は同一とみなし、
    /// エネルギーの良い側だけを残す。AutoDock Vina の `min_rmsd` に対応し、既定も同じ 1.0。
    /// `cluster_rmsd`（run 間のマージ）と分けているのは、Vina が 2 段で別の基準を使うためである。
    pub min_rmsd: f64,
    /// **最終候補の選び方**。既定 `Vina` は探索時のキーを保ち、polish は座標の精密化だけに
    /// 使う（AutoDock Vina と同じ規約）。`Polish` は polish 後の厳密値で付け直す。
    pub ranking: Ranking,
    /// **最終順位**（出力モードの並べ替え）に使うエネルギー。既定は `Inter`（分子間のみ）。
    /// `InterIntra` は AutoDock Vina の `poses.sort()` と同じ組み合わせ。
    /// run 内プールの保持キーは変えない（そちらは `LigandModel::rank_by_objective`）。
    pub rank_key: RankKey,
    /// **最終出力**する最大モード数。精密化後の再クラスタ（`cluster_poses` 2 回目）の上限で、
    /// ここだけに効く。`n_pool_modes` / `polish_modes` とは独立。AutoDock Vina の `--num_modes`
    /// に対応し、既定も同じ 9。
    pub n_output_modes: usize,
    /// **run 内のプール**に保持する最大ポーズ数（`cluster_insert` の上限）。AutoDock Vina の
    /// `num_saved_mins`（= `n_poses`）に対応する枠。**Vina の CLI 既定は 9** なので既定 20 は
    /// Vina より広い。`n_output_modes` とは独立で、
    /// 広く取ると稀に訪れた near-native がマージ段まで残る。
    pub n_pool_modes: usize,
    /// **run 間のマージ**で残す代表モード数（`cluster_poses` 1 回目の上限）。残った代表は全件が
    /// 厳密 f64 で精密化されるので、精密化にかける件数でもある。`n_output_modes` とは独立。
    pub polish_modes: usize,
    /// 早期停止の patience（新規モードも代表改善も無いステップ数の上限）。0 で無効（フル n_steps）。
    /// 収束した易標的の過剰計算を抑える。進展があるハード標的は停止しない。
    pub early_stop_patience: usize,
    /// 焼きなまし Metropolis 温度の初期値（kcal/mol。高温で誤基を脱出し広く探索）。
    pub temp_init: f64,
    /// 焼きなまし温度の終値（低温で収束）。run 内で temp_init→temp_final へ幾何冷却。
    pub temp_final: f64,
    /// 初期配置を一様ランダムにする（接触棄却を省く）。グリッドで勾配場が滑らかなとき有効。
    pub uniform_start: bool,
    /// 探索アルゴリズムの種類（`Drift`＝ドリフト鎖 ILS／`Vina`＝Vina 忠実 MC／`Tpe`）。
    /// 局所探索スキップは種類ではなく `skip_local` が持つ。
    pub kind: SearchKind,
    /// **局所探索スキップの方式**（既定 `Off`）。`Qvina2` は全リガンド、`TpeRigid` は
    /// 剛直リガンドのみ（`tpe` 専用）。判定の閾値は `skip_cos`。
    pub skip_local: SkipLocal,
    /// QuickVina2 の勾配方向一致閾値（cos）。近傍の勾配と cos>これで局所探索をスキップ。
    /// 高いほど保守的（スキップ少・速度↓精度↑）、低いほど攻める（スキップ多・速度↑精度↓）。既定 0.90。
    pub skip_cos: f64,
    /// 探索中の正エネルギー上限（Vina hunt_cap, 既定 10.0）。激突の暴走を抑え深い極小へ抜けやすくする。
    /// polish は常に cap 無し（authentic）。`f64::INFINITY` で無効化。
    pub hunt_cap: f64,
    /// 分子内エネルギーで 1-4 ペア（結合グラフ距離 3）に掛ける係数。**既定 0.0 ＝ AutoDock Vina 互換。**
    /// `LigandModel::set_intra_14_scale` に渡すための運搬用（screen 経路で子リガンドに伝える）。
    pub intra_14_scale: f64,
    /// `LigandModel::set_intra_15_scale` に渡すための運搬用。**既定 1.0 ＝ Vina と同じ。**
    pub intra_15_scale: f64,
    /// ねじれポテンシャル（A-2）の係数。`LigandModel::set_torsion_scale` への運搬用。**既定 0.0 ＝ 無効。**
    pub torsion_scale: f64,
    /// 1-4 の反発だけの項（B-1）の係数。`LigandModel::set_intra_14_repulsion_scale` への運搬用。
    pub intra_14_repulsion_scale: f64,
    /// sp2–sp3 のねじれ規則を使うか（運搬用、既定 true）。
    pub torsion_sp2_sp3: bool,
    /// ねじれ項を最終の polish だけで使うか（運搬用、既定 false）。
    pub torsion_polish_only: bool,
    /// 順位キーを全目的関数にするか（運搬用、既定 false）。
    pub rank_by_objective: bool,
    /// TPE モード（`kind == Tpe`）のハイパーパラメータ。他モードでは未使用。
    pub tpe: TpeParams,
    /// 診断用: 設定すると TPE 共有モード探索の**全ステップのトレース**を TSV でこのパスへ書き出す
    /// （各提案の生成源[warmup/model/coverage]と生成点＋BFGS 最適化点の位置/回転/torsion/エネルギー）。
    /// `None` で無効（既定・ホットパス無コスト）。単一 dock 診断用（screen では未設定）。
    pub trace_path: Option<std::path::PathBuf>,
}

impl Default for SearchParams {
    fn default() -> Self {
        SearchParams {
            center: Vec3::zeros(),
            size: Vec3::new(20.0, 20.0, 20.0),
            seed: 42,
            n_runs: 60,
            n_steps: 0, // 0 = 可動原子数から自動スケール（auto_n_steps）
            // 浅い per-step BFGS は、各ステップが decoy 基へ底打ちするのを避け、受理小移動を基底間で
            // ドリフト蓄積させて別基(native)へ届かせる（Vina 流）。単独の浅化は収束を損ねるため、
            // 多 step（auto_n_steps 増）と最終深 polish（polish_iters/polish_modes）とセットで用いる。
            // 直線探索 warm-start と併せて 35 が既定（RMSD/エネルギー中立で高速化。config と一致）。
            chain_iters: 35,
            polish_iters: 20,
            cluster_rmsd: 2.0,
            // AutoDock Vina の min_rmsd と同じ既定。run 内のプールは run 間のマージより細かく刻む。
            min_rmsd: 1.0,
            ranking: Ranking::Polish,
            rank_key: RankKey::Inter,
            // AutoDock Vina の --num_modes と同じ既定。
            n_output_modes: 9,
            // run 内プールの上限。**Vina の CLI 既定は 9 で、20 はそれより広い**（根拠は実測）。
            // 広げても探索評価回数は不変で（1.0006x, measured）、増分は保持処理のみ（+0.6%）。
            n_pool_modes: 20,
            // 粗い near-native 代表が精密化で勝ちモードへ昇格する機会を増やすため、出力数より広く
            // polish。Vina の run 間マージ上限も CLI 既定 9 なので、これも Vina より広い。
            // CPU 増分 +0.4%（measured）。
            polish_modes: 20,
            // 早期停止は既定 OFF（0）。収束ベースの停止はドリフト鎖のハード標的を退行させうるため
            // （native へ終盤に跳ぶ標的を切ってしまう, measured）、opt-in に留める。
            early_stop_patience: 0,
            // 既定は固定温度（temp_init==temp_final）。焼きなまし（temp_init>temp_final）は
            // 誤基脱出に効く反面、探索が発散し exploitation 主体の標的を不安定化するため opt-in。
            temp_init: 1.0,
            temp_final: 1.0,
            uniform_start: false,
            kind: SearchKind::Drift,
            skip_local: SkipLocal::Off,
            skip_cos: 0.90,
            hunt_cap: 10.0,
            intra_14_scale: 0.0,
            intra_15_scale: 1.0,
            torsion_scale: 0.0,
            intra_14_repulsion_scale: 0.0,
            torsion_sp2_sp3: true,
            torsion_polish_only: false,
            rank_by_objective: false,
            tpe: TpeParams::default(),
            trace_path: None,
        }
    }
}

/// **最終候補の選択に使える特徴量**。`Ranking` の各手法はこの構造体だけを見てキーを作る。
///
/// 新しい観点（例: 占有体積、受容体との接触数）を足すときは、ここにフィールドを足し、
/// 作る場所（`search` の polish 段と最終クラスタ段）で埋め、`Ranking::keys` に式を書く。
/// エネルギー以外の量も同じ枠で扱えるようにしてある。
#[derive(Debug, Clone, Copy, Default)]
pub struct PoseFeatures {
    /// **探索時**の順位キー（閉環拘束を含む）。polish 前の値。
    pub search_key: f64,
    /// polish 後の**厳密** inter（分子間項、cap 無し）。
    pub exact_inter: f64,
    /// polish 後の**厳密** intra（分子内項、cap 無し）。
    pub exact_intra: f64,
    /// polish の目的関数値（inter + 箱の罰則 + 水 + intra + ねじれ）。
    pub objective: f64,
    /// この代表に畳み込まれた候補の数。同じ run が何度も訪れた重複も数える。
    pub cluster_size: usize,
    /// この代表に寄与した**独立 run の数**（重複を数えない）。`n_runs`=1 なら常に 1。
    pub n_runs_hit: usize,
}

/// 順位キー。**昇順＝上位**。主キーが同点のとき副キーで決める。
///
/// 「大きいほど上位」の量（クラスタの大きさなど）は符号を反転して入れる。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoseKey(pub f64, pub f64);

impl PoseKey {
    /// 昇順比較。NaN は等価扱い（キーに NaN が来るのは異常なので順序を崩さないことだけ保証する）。
    fn cmp_asc(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .partial_cmp(&other.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| self.1.partial_cmp(&other.1).unwrap_or(std::cmp::Ordering::Equal))
    }
}

/// `Ranking` の各手法が特徴量からキーを作る。
pub trait RankingKeys {
    /// **最終順位**のキー（昇順＝上位）。
    fn keys(&self, f: &PoseFeatures, rank_key: RankKey) -> PoseKey;
    /// **クラスタの代表を選ぶ**ときのキー（昇順＝代表になる）。
    ///
    /// 最終順位と分ける理由: クラスタの大きさは畳み込みが済むまで分からないので、
    /// 代表の選抜にはエネルギーを使う必要がある。エネルギー系の手法では最終順位と同じ値。
    fn cluster_key(&self, f: &PoseFeatures, rank_key: RankKey) -> f64;
    /// この手法が**クラスタの統計**（`cluster_size` / `n_runs_hit`）を順位に使うか。
    ///
    /// 出力の REMARK に統計を書くかの判定に使う。エネルギーだけで決める手法では
    /// 順位の根拠にならないので書かない。大きさを使う手法を足したら `true` を返す。
    fn uses_cluster_stats(&self) -> bool;
    /// **run 間マージの前に polish するか**。`true` なら候補すべてを厳密面（cap 無し）で
    /// 精密化してから畳み込む（AutoDock Vina の規約）。`false` なら畳み込んだ代表だけを
    /// polish する（既定、polish 回数が `polish_modes` 件に収まる）。
    fn polishes_before_merge(&self) -> bool;
}

impl RankingKeys for Ranking {
    fn keys(&self, f: &PoseFeatures, rank_key: RankKey) -> PoseKey {
        match self {
            // polish 後の厳密値で決める。同点なら探索時キー。
            Ranking::Polish => PoseKey(polish_key(f, rank_key), f.search_key),
            // Vina の sort キーそのもの（polish 後の厳密 inter + intra）。同点なら厳密 inter。
            // `rank_key` は見ない（Vina の規約が inter+intra に固定だから）。
            Ranking::Vina => PoseKey(f.exact_inter + f.exact_intra, f.exact_inter),
        }
    }

    fn cluster_key(&self, f: &PoseFeatures, rank_key: RankKey) -> f64 {
        match self {
            Ranking::Polish => polish_key(f, rank_key),
            Ranking::Vina => f.exact_inter + f.exact_intra,
        }
    }

    fn uses_cluster_stats(&self) -> bool {
        match self {
            // どちらもエネルギーだけで決めるので、統計は順位の根拠にならない。
            Ranking::Polish | Ranking::Vina => false,
        }
    }

    fn polishes_before_merge(&self) -> bool {
        match self {
            Ranking::Polish => false,
            Ranking::Vina => true,
        }
    }
}

/// `Ranking::Polish` が使う polish 後のエネルギー（`rank_key` で項を選ぶ）。
fn polish_key(f: &PoseFeatures, rank_key: RankKey) -> f64 {
    match rank_key {
        RankKey::Inter => f.exact_inter,
        RankKey::InterIntra => f.exact_inter + f.exact_intra,
        RankKey::Objective => f.objective,
    }
}

/// ドッキング結果。
pub struct DockResult {
    pub conf: Conformation,
    /// 順位キー = **exact intermolecular energy（= Vina affinity 基準, kcal/mol）**。モードは昇順（[0]=最良）。
    /// full objective(inter+intra) ではない（大リガンドで intra 歪みが affinity 良好な near-native を捨てないため）。
    pub energy: f64,
    /// このモードの特徴量。順位の根拠を呼び出し側（出力の REMARK 行など）で再現できる。
    pub features: PoseFeatures,
}

/// per-run の MC ステップ数を自動算出する。`SearchParams.n_steps == 0` のとき使う。
///
/// 基本は可動原子数スケール（`30 * n_scored`）だが、**探索難度は原子数でなく自由度（torsion）で決まる**
/// ため、原子数を torsion 由来の上限 `8 + 5*tors` で**頭打ち**にする。これにより 1 torsion の剛性大
/// リガンド（例 1gpk: 18 原子で 540→390）の過剰計算だけを削り、**高 torsion 標的の予算は不変**に保つ
/// （1iep 7tor: min(37,43)=37→1110, 1y6b 9tor→1020, 1eby 17tor→不変）＝ハード標的を退行させない。
pub fn auto_n_steps(n_scored_atoms: usize, n_torsions: usize) -> usize {
    let eff = n_scored_atoms.min(8 + 5 * n_torsions);
    (30 * eff).max(300)
}

/// vina-mode（毎ステップ収束 BFGS）の per-run ステップ数。**AutoDock Vina 1.x の per-run MC
/// ステップ数ヒューリスティック（`main.cpp`）に一致**させる（vina-mode を AutoDock Vina 相当の
/// 探索予算にする）:
///   `dof = num_torsions + 6`（単一リガンド: 3 平行移動 + 3 回転 + torsion; Vina `conf_size::num_degrees_of_freedom`）
///   `heuristic = num_movable_atoms + 10 * dof`
///   `num_steps = 70*3*(50 + heuristic)/2 = 105*(50 + heuristic)`
/// `num_movable_atoms` は重原子数（`n_scored_atoms`）で近似（Vina は極性 H も数えるが本エンジンは
/// 重原子スコア）。exhaustiveness は `n_runs` に対応（Vina 既定 8。vina-mode は n_runs 未指定時の
/// 既定を 8 にしてある＝`config::default_n_runs_for(Vina)`）。
/// 較正用に `n_steps` を明示すれば上書きされる。
pub fn auto_n_steps_vina(n_scored_atoms: usize, n_torsions: usize) -> usize {
    let dof = n_torsions + 6;
    let heuristic = n_scored_atoms + 10 * dof;
    105 * (50 + heuristic)
}

/// TPE モードの per-run 提案数。**TPEvina 既定に忠実**: 1 run = TPEvina の 1 task とみなし、per-task
/// steps = `num_steps/15`（`num_steps` は vina と同じ Vina ヒューリスティック `auto_n_steps_vina`）。
/// 既定 `n_runs=8`（=num_tasks）と組で **AutoDock Vina 相当の総探索量**（`n_runs × steps ≈ num_steps·8/15`）
/// になる。各提案が BFGS 局所最適化を伴うため「少数・深い run」。小リガンドは floor 200 で warmup を確保。
/// `step_ratio` は auto_n_steps_vina に掛ける係数（`TpeParams.step_ratio`, 既定 1/15＝TPEvina の num_steps/15）。
/// **大きいほど深い**。（`docs/results.202607090951`: 60 浅 run→8 深 run で redocking 改善）
pub fn auto_n_steps_tpe(n_scored_atoms: usize, n_torsions: usize, step_ratio: f64) -> usize {
    ((auto_n_steps_vina(n_scored_atoms, n_torsions) as f64 * step_ratio) as usize).max(200)
}

/// 探索モードに応じた per-run ステップ数（`SearchParams.n_steps == 0` のとき使う）。
/// vina は「少数・高コスト」ステップ（`auto_n_steps_vina`）、drift は通常スケール
/// （`auto_n_steps`）。dock・screen・CLI ログで共通利用し一元化する。
/// 局所探索のスキップ（`skip_local`）はステップ数に影響しない。
/// `tpe_step_ratio` は tpe-mode のみで使う（`TpeParams.step_ratio` を渡す。他モードでは無視）。
pub fn auto_n_steps_for(
    kind: SearchKind,
    n_scored_atoms: usize,
    n_torsions: usize,
    tpe_step_ratio: f64,
) -> usize {
    match kind {
        // vina は「少数・高コスト」ステップ。drift は通常スケール。
        SearchKind::Vina => auto_n_steps_vina(n_scored_atoms, n_torsions),
        SearchKind::Tpe => auto_n_steps_tpe(n_scored_atoms, n_torsions, tpe_step_ratio),
        _ => auto_n_steps(n_scored_atoms, n_torsions),
    }
}

/// vina-mode の Metropolis 温度（AutoDock Vina の `monte_carlo::temperature`）。
const VINA_TEMP: f64 = 1.2;
/// vina-mode の変異振幅（AutoDock Vina の `monte_carlo::mutation_amplitude`, Å）。
const VINA_AMPLITUDE: f64 = 2.0;

/// 単位球内の一様乱点（棄却サンプリング）。Vina の `random_inside_sphere` 相当。
fn random_in_unit_sphere<R: Rng>(rng: &mut R) -> (f64, f64, f64) {
    loop {
        let x = rng.gen_range(-1.0..1.0);
        let y = rng.gen_range(-1.0..1.0);
        let z = rng.gen_range(-1.0..1.0);
        if x * x + y * y + z * z <= 1.0 {
            return (x, y, z);
        }
    }
}

/// scored 原子の重心まわり慣性半径（gyration radius）。Vina は配向変異をこれで割って
/// 「大きい分子ほど回転を小さく」スケールする。参照配座から 1 度だけ計算する。
fn gyration_radius(ref_pos: &[Vec3]) -> f64 {
    if ref_pos.is_empty() {
        return 1.0;
    }
    let n = ref_pos.len() as f64;
    let mut cx = 0.0;
    let mut cy = 0.0;
    let mut cz = 0.0;
    for p in ref_pos {
        cx += p.x;
        cy += p.y;
        cz += p.z;
    }
    let (cx, cy, cz) = (cx / n, cy / n, cz / n);
    let mut s = 0.0;
    for p in ref_pos {
        s += (p.x - cx).powi(2) + (p.y - cy).powi(2) + (p.z - cz).powi(2);
    }
    (s / n).sqrt()
}

/// 変異の振幅スタイル。`Drift`＝従来のドリフト鎖（成分ごとの立方体）、`Vina`＝Vina 一致
/// （球内乱点・配向は gyration スケール）。entity 選択・torsion 摂動・apply は共通（[`apply_mutation`]）。
#[derive(Debug, Clone, Copy)]
enum MutationStyle {
    Drift,
    Vina { gyration: f64 },
    /// 局所チェーン精密化用: Drift の変異幅を一律 `scale` 倍に縮小（並進 ±2·scale Å・回転 ±scale rad・
    /// torsion ±π·scale）。`scale=1.0` は Drift とビット一致（bounds が同一で RNG 消費も不変）。
    /// 小さいほど基内 dwelling（refine）寄りで basin-hop（歩き去り）を抑える。
    Refine { scale: f64 },
}

/// 探索アルゴリズムの種類。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SearchKind {
    /// ドリフト鎖 ILS（既定）: 各ステップ浅い局所最適化（`chain_iters`）で広く探索。
    #[default]
    Drift,
    /// Vina 忠実 MC: 各ステップ Vina の per-step 局所探索上限・Vina の変異/温度。
    Vina,
    /// TPE（Tree-structured Parzen Estimator）: TPEvina 由来の Parzen サンプリング探索（opt-in）。
    Tpe,
}

/// リガンドを受容体ボックスへドッキングし、**RMSD クラスタリングした上位モード**を
/// エネルギー昇順で返す（[0]=最良。全 torsion 自由）。返り値は `(モード, 総エネルギー評価回数)`。
pub fn dock(lig: &LigandModel, scorer: &Scorer, params: &SearchParams) -> (Vec<DockResult>, u64) {
    // A-4: 採点対象の重原子を動かさない torsion（末端の -OH・-NH2 など）は探索空間から外す。
    // 水素は全項から除外されているので、その自由度を回しても目的関数は一切変わらない。
    let free: Vec<usize> = lig.active_torsions();
    dock_constrained(lig, scorer, params, &free)
}

/// Scaffold 固定ドッキング: `free_torsions` の torsion と剛体自由度のみを動かし、その他の
/// torsion（コアを動かすもの）は参照値 0 に固定したまま探索する。Phase 1 で seed のコアを
/// 剛体のまま位置・配向・R 基だけ大域探索するのに使う。
/// 返り値は `(上位モード, 総エネルギー評価回数)`。評価回数は探索の仕事量を比較する診断用。
pub fn dock_constrained(
    lig: &LigandModel,
    scorer: &Scorer,
    params: &SearchParams,
    free_torsions: &[usize],
) -> (Vec<DockResult>, u64) {
    // 各 run の seed を親 rng から順に生成する（実行順非依存・再現可能）。これにより run を
    // rayon で並列化しても結果が決定的になる。
    let mut seed_rng = ChaCha8Rng::seed_from_u64(params.seed);
    let run_seeds: Vec<u64> = (0..params.n_runs).map(|_| seed_rng.next_u64()).collect();

    // per-run ステップ数: n_steps==0 なら自動スケール（モード別、auto_n_steps_for に一元化）。
    let n_steps = if params.n_steps == 0 {
        auto_n_steps_for(
            params.kind,
            lig.n_scored(),
            free_torsions.len(),
            params.tpe.step_ratio,
        )
    } else {
        params.n_steps
    };

    // 最適化する全 DOF（剛体6 ＋ R 基 torsion）。コアを動かす torsion は除外される。
    let free_dofs = rigid_and_torsions(free_torsions);

    // 独立 run を並列実行。各 run は RMSD クラスタした代表ポーズ群を返す。collect で run 順保持＝決定的。
    // 評価バッファは per-run で確保（スレッドごとに独立）。TPE モードは専用ドライバへ分岐。
    // TPE 共有観測モード（tpe_shared）は独立 run をやめ、総予算 n_runs×n_steps を単一の逐次共有探索で回す。
    // trace 有効時は各 run が自前のトレースを返す（run 順保持＝決定的, par_iter でも順序不変）。
    let trace = params.trace_path.is_some();
    let per_run: Vec<(Vec<(Conformation, f64)>, u64, Vec<TraceRecord>)> =
        if params.kind == SearchKind::Tpe && params.tpe.shared {
            let seed = run_seeds.first().copied().unwrap_or(params.seed);
            vec![single_search_tpe_shared(
                lig, scorer, params, n_steps, free_torsions, &free_dofs, seed, 0, trace,
            )]
        } else {
            run_seeds
                .par_iter()
                .enumerate()
                .map(|(run_id, &seed)| {
                    if params.kind == SearchKind::Tpe {
                        single_run_tpe(lig, scorer, params, n_steps, free_torsions, &free_dofs, seed, run_id, trace)
                    } else {
                        single_run(lig, scorer, params, n_steps, free_torsions, &free_dofs, seed, run_id, trace)
                    }
                })
                .collect()
        };

    // トレース書き出し（run 順・step 順で連結）。探索結果には無影響。
    if let Some(path) = &params.trace_path {
        let all_trace: Vec<TraceRecord> =
            per_run.iter().flat_map(|(_, _, t)| t.iter().cloned()).collect();
        // torsion 列 → ligand.pdbqt の回転結合(BRANCH) 対応をヘッダに載せる（外部ツールでの構造再生用）。
        let torsion_header = lig.torsion_trace_header(free_torsions);
        write_trace(path, &all_trace, params.center, params.size, &torsion_header);
    }

    // 全 run の代表を集約し、大域 RMSD クラスタリングで上位 polish_modes モードへ絞る。
    // polish_modes は n_output_modes から独立（整合は CLI 層が警告する）。
    // 代表のキーは inter（=affinity 基準）＝affinity の良い near-native を精密化候補へ確実に残す。
    let mut total_evals: u64 = per_run.iter().map(|(_, e, _)| e).sum();
    // 候補に run 番号を付ける（クラスタの寄与 run 数を数えるため）。
    let all: Vec<(Conformation, f64, usize)> = per_run
        .into_iter()
        .enumerate()
        .flat_map(|(run_idx, (r, _, _))| {
            r.into_iter().map(move |(c, e)| (c, e, run_idx))
        })
        .collect();
    let polish_cap = params.polish_modes;

    // 各代表を **厳密 f64 表面**で厚く精密化（grid/f32 の平滑化ズレを補正）。**最適化目標は full objective
    // (inter+intra)**（ポーズを物理的に妥当に保つ, Vina と同一）。順位付けは `params.ranking` が決める。
    let polish_scratch = RefCell::new(EvalScratch::default());
    // polish は厳密 f64・cap 無し（authentic）。融合 value_grad（値＋勾配をバッファに書く）。
    let exact_value_grad = |c: &Conformation, g: &mut Vec<f64>| {
        eval_value_grad(lig, scorer, &mut polish_scratch.borrow_mut(), c, true, f64::INFINITY, g)
    };
    // `polishes_before_merge()` が真なら**畳み込みの前に**全候補を polish する（Vina の規約。
    // 重複排除と順位をどちらも cap 無し最適化後の座標で決める）。偽なら従来どおり
    // 先に畳み込み、代表だけを polish する（polish 回数が `polish_modes` に収まる）。
    let reps: Vec<ClusterRep> = if params.ranking.polishes_before_merge() {
        // 畳み込まずに全候補を代表として渡す。畳み込みは polish 後の `select_modes` が
        // `cluster_rmsd` で行う。`polish_modes` の上限はここでは効かない
        // （polish 費用を抑えるための上限なので、全件 polish する経路では意味を持たない）。
        all.into_iter()
            .map(|(conf, key, _run)| ClusterRep { conf, key, size: 1, runs: 1 })
            .collect()
    } else {
        cluster_merge(lig, all, params.cluster_rmsd, polish_cap)
    };

    // polish 後に特徴量を全部そろえる。どの `ranking` でも同じ特徴量から選ぶので、
    // 手法を足しても探索側には手を入れずに済む。
    let polished: Vec<(Conformation, PoseFeatures)> = reps
        .into_iter()
        .map(|rep| {
            let r = lig.minimize_final(rep.conf, &free_dofs, |start, free| {
                minimize_free(start, &exact_value_grad, params.polish_iters, free)
            });
            let pos = lig.world_coords(&r.conf);
            let atoms = lig.scored_atoms_at(&pos);
            let f = PoseFeatures {
                search_key: rep.key,
                exact_inter: scorer.intermolecular(&atoms),
                exact_intra: lig.intramolecular(&atoms, f64::INFINITY) + lig.closure_energy(&pos),
                objective: r.energy,
                cluster_size: rep.size,
                n_runs_hit: rep.runs,
            };
            (r.conf, f)
        })
        .collect();
    total_evals += polish_scratch.borrow().evals;

    // 精密化でポーズが寄りうるので再クラスタ（大きさと寄与 run 数はここで合算される）、
    // そのあと `params.ranking` のキーで並べて上位 n_output_modes を出す。
    // **クラスタリングと選抜を分けている**のは、クラスタの大きさが畳み込み後にしか
    // 分からないため。エネルギー系の手法では代表選抜キーと最終順位キーが一致するので、
    // 分けても結果は変わらない。
    let modes = select_modes(
        lig,
        polished,
        params.cluster_rmsd,
        params.n_output_modes,
        params.ranking,
        params.rank_key,
    );
    (modes, total_evals)
}

/// ランクキー昇順の greedy RMSD クラスタリング。候補をキー昇順で処理し、既存代表と RMSD<threshold なら
/// 同一モード（キーの低い方＝先に来る方が代表）、無ければ新代表。代表＝区別される最低キーのポーズ群
/// （最大 cap 個）。決定論的（安定ソート＋入力順）。**キーは inter（=Vina affinity 基準）**（呼び出し側が
/// そう渡す）＝affinity の良い near-native を低歪み decoy に負けて捨てない。
/// クラスタの代表と、その代表に畳み込まれた候補の統計。
struct ClusterRep {
    conf: Conformation,
    /// 代表のキー（この段では探索時 inter）。
    key: f64,
    /// 畳み込まれた候補数（重複を含む）。
    size: usize,
    /// 寄与した独立 run の数（重複を数えない）。
    runs: usize,
}

/// **run 間マージ**。キー昇順の greedy RMSD クラスタリングで代表を選び、各代表に
/// 畳み込まれた候補数と寄与 run 数を数える。候補をキー昇順で処理するので、代表は
/// 各クラスタ内で最低キーのポーズになる。`cap` 件に達したら打ち切る。
///
/// 統計（`size` / `runs`）は `Ranking::ClusterSize` / `RunHits` が使う。**打ち切り後の
/// 候補も既存代表への帰属だけは数える**（打ち切ったからといって大きさを取りこぼさない）。
fn cluster_merge(
    lig: &LigandModel,
    mut cands: Vec<(Conformation, f64, usize)>,
    threshold: f64,
    cap: usize,
) -> Vec<ClusterRep> {
    cands.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    // (代表 conf, キー, 代表の scored 座標, 畳み込み数, 寄与 run 集合)
    let mut reps: Vec<(Conformation, f64, Vec<Vec3>, usize, Vec<usize>)> = Vec::new();
    for (conf, e, run_idx) in cands {
        let pos = lig.scored_positions(&conf);
        if let Some(r) = reps.iter_mut().find(|(_, _, rpos, _, _)| rmsd_below(&pos, rpos, threshold)) {
            // 既存モードに支配される（より高エネルギー）。帰属だけ数える。
            r.3 += 1;
            if !r.4.contains(&run_idx) {
                r.4.push(run_idx);
            }
            continue;
        }
        if reps.len() >= cap {
            // 代表の枠は尽きたが、以降の候補も既存代表に帰属しうるので走査は続ける
            // （上の `find` で数えられる）。新しい代表は作らない。
            continue;
        }
        reps.push((conf, e, pos, 1, vec![run_idx]));
    }
    reps.into_iter()
        .map(|(conf, key, _, size, runs)| ClusterRep { conf, key, size, runs: runs.len() })
        .collect()
}

/// **最終出力の選抜**。polish 後のポーズを再クラスタして大きさと寄与 run 数を合算し、
/// `ranking` のキーで並べて上位 `cap` 件を返す。
///
/// クラスタの代表は `Ranking::cluster_key`（エネルギー系）で選び、並べ替えは
/// `Ranking::keys` で行う。この 2 段に分けているので、クラスタの大きさのように
/// 畳み込み後にしか決まらない量でも選抜に使える。
fn select_modes(
    lig: &LigandModel,
    mut cands: Vec<(Conformation, PoseFeatures)>,
    threshold: f64,
    cap: usize,
    ranking: Ranking,
    rank_key: RankKey,
) -> Vec<DockResult> {
    // 代表選抜キーの昇順に処理する（各クラスタの代表がそのキーで最良になる）。
    cands.sort_by(|a, b| {
        ranking
            .cluster_key(&a.1, rank_key)
            .partial_cmp(&ranking.cluster_key(&b.1, rank_key))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut reps: Vec<(Conformation, PoseFeatures, Vec<Vec3>, Vec<usize>)> = Vec::new();
    for (conf, f) in cands {
        let pos = lig.scored_positions(&conf);
        if let Some(r) = reps.iter_mut().find(|(_, _, rpos, _)| rmsd_below(&pos, rpos, threshold)) {
            // 同じモードに畳み込む。大きさは足し、寄与 run は重複を除いて足す。
            r.1.cluster_size += f.cluster_size;
            r.3.push(f.n_runs_hit);
            continue;
        }
        reps.push((conf, f, pos, vec![f.n_runs_hit]));
    }
    // 寄与 run 数は厳密な和集合を取れない（run 番号を polish 後まで持ち回していない）ので、
    // 畳み込まれた代表の最大値を使う。**過小評価になりうる**ことを明記しておく。
    let mut out: Vec<(Conformation, PoseFeatures)> = reps
        .into_iter()
        .map(|(conf, mut f, _, runs)| {
            f.n_runs_hit = runs.into_iter().max().unwrap_or(f.n_runs_hit);
            (conf, f)
        })
        .collect();
    out.sort_by(|a, b| {
        ranking
            .keys(&a.1, rank_key)
            .cmp_asc(&ranking.keys(&b.1, rank_key))
    });
    out.truncate(cap);
    out.into_iter()
        .map(|(conf, features)| DockResult { conf, energy: features.exact_inter, features })
        .collect()
}

/// 局所最小を per-run プールへクラスタ挿入（近傍代表より `rank` が低ければ置換、無ければ追加、cap 超過で
/// 最悪退避）。`rank` は **inter（分子間項＝Vina affinity 基準）**＝保持キー（objective ではない。affinity の
/// 良い near-native を低歪み decoy に負けて捨てないため）。`pos` は `conf` の scored 原子 world 座標
/// （呼び出し側が評価時に算出済みのものを渡す＝再計算回避）。
fn cluster_insert(
    pool: &mut Vec<(Conformation, f64, Vec<Vec3>)>,
    conf: Conformation,
    rank: f64,
    pos: Vec<Vec3>,
    threshold: f64,
    cap: usize,
) {
    for rep in pool.iter_mut() {
        if rmsd_below(&pos, &rep.2, threshold) {
            if rank < rep.1 {
                *rep = (conf, rank, pos);
            }
            return;
        }
    }
    pool.push((conf, rank, pos));
    if pool.len() > cap {
        // 最大 rank（=最悪 affinity）の代表を退避（タイは最初）。
        let worst = (0..pool.len())
            .max_by(|&i, &j| pool[i].1.partial_cmp(&pool[j].1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        pool.remove(worst);
    }
}

/// 1 つの独立 run（接触開始 → ILS）を実行し、その run で見つけた **区別されるモードの代表群**
/// （RMSD クラスタ済み, エネルギー昇順）を返す。鎖は浅い `chain_iters` で広く探索する。
#[allow(clippy::too_many_arguments)]
fn single_run(
    lig: &LigandModel,
    scorer: &Scorer,
    params: &SearchParams,
    n_steps: usize,
    free_torsions: &[usize],
    free_dofs: &[usize],
    seed: u64,
    run_id: usize,
    trace: bool,
) -> (Vec<(Conformation, f64)>, u64, Vec<TraceRecord>) {
    // 各ステップの局所最適化反復: drift は浅い `chain_iters`、vina は **AutoDock Vina の
    // per-step 局所探索上限**に一致させる（`max_steps = ssd_par.evals = (25 + num_movable_atoms)/3`,
    // main.cpp）。num_movable_atoms は重原子数で近似。Vina は収束させず浅くキャップするので、
    // これで per-step コストも Vina 相当になる（多ステップ×浅局所＝Vina の探索形）。
    // Vina 基盤（忠実 MC）か。
    let is_vina = params.kind == SearchKind::Vina;
    let step_iters = if is_vina {
        ((25 + lig.n_scored()) / 3).max(1)
    } else {
        params.chain_iters
    };
    // 変異スタイル。vina-mode は配向を gyration でスケールするため参照配座から 1 度だけ計算（Vina 流）。
    let mut_style = if is_vina {
        MutationStyle::Vina { gyration: gyration_radius(&lig.reference_scored_positions()) }
    } else {
        MutationStyle::Drift
    };
    // この run 専用の評価バッファ（スレッドローカル）。融合直線探索では採択試行が最後の value_grad 呼び出し
    // となるため、`minimize_free` 返却後に `scratch_g.scored_pos` が **返却 conf の scored 座標**を保持する。
    // cluster_insert はこの座標を再利用でき world_coords 再計算を避けられる。
    let scratch_g = RefCell::new(EvalScratch::default());
    // 探索は hunt_cap で激突エネルギーを上限化（params.hunt_cap、無効化は INFINITY）。
    let cap = params.hunt_cap;
    let value_grad =
        |c: &Conformation, g: &mut Vec<f64>| eval_value_grad(lig, scorer, &mut scratch_g.borrow_mut(), c, false, cap, g);

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    // 初期配置（grid 時は一様、direct 時は接触棄却）。固定 torsion は 0 に保つ。
    let start = contact_start(
        lig,
        scorer,
        &mut rng,
        params.center,
        params.size,
        free_torsions,
        params.uniform_start,
        cap,
    );
    let mut cur = minimize_free(start, &value_grad, step_iters, free_dofs);

    // 訪れた局所最小をクラスタ保持（受理/非受理を問わず）＝探索の幅を保持。上限は n_pool_modes
    // （Vina の num_saved_mins 相当）で、出力数とは独立。出力数より広く
    // 残し、ドリフトで稀に訪れた near-native モードを大域 polish 候補へ確実に渡す。
    let pool_cap = params.n_pool_modes;
    // pool の第2要素は **inter（分子間項＝Vina affinity 基準）**＝保持・順位のキー。MC 力学とは分離。
    let mut pool: Vec<(Conformation, f64, Vec<Vec3>)> = Vec::new();
    let (cur_pos, cur_inter) = {
        let g = scratch_g.borrow();
        (g.scored_pos.clone(), g.search_key)
    };
    cluster_insert(&mut pool, cur.conf.clone(), cur_inter, cur_pos, params.min_rmsd, pool_cap);

    // 診断トレース（trace 有効時のみ）。生成点のエネルギーは主カウンタを汚さない別 scratch で評価。
    let root_pivot = lig.root_pivot();
    let mut trace_rec: Vec<TraceRecord> = Vec::new();
    let trace_scratch = RefCell::new(EvalScratch::default());
    let mut trace_grad: Vec<f64> = Vec::new();
    if trace {
        let (pos, rot, tors) = conf_generic(&cur.conf, root_pivot, free_torsions);
        trace_rec.push(TraceRecord {
            run: run_id, step: 0, energy: cur.energy, pos, rot, tors,
            phase: "start", greater: -1, accepted: 1,
        });
    }

    // 早期停止（任意・既定 OFF）: best エネルギーが patience ステップ改善しなければ打ち切る。
    // 注意: ドリフト鎖のハード標的（1iep/1y6b 等）は **decoy 基で best が長く停滞してから終盤に native へ
    // 跳ぶ** ため、収束ベースの早期停止は native 到達前に切ってしまい退行させうる（measured）。よって
    // 既定は patience==0（無効＝フル n_steps）。収束が明確な易標的のみ短縮したい場合の opt-in。
    let patience = params.early_stop_patience;
    let mut best_e = cur.energy;
    let mut stale = 0usize;

    // QuickVina2: 変異後の試行点が「新しい井戸」でなければ局所探索をスキップ（per-run 履歴＝決定論）。
    // drift・vina のどちらの基盤でも効く。MC 系で有効なのは `Qvina2`（全リガンド）だけで、
    // `TpeRigid` は tpe 専用なので CLI 層で弾く。
    let mut history = (params.skip_local == SkipLocal::Qvina2)
        .then(|| HistoryBuffer::new(QVinaParams::for_dofs(free_dofs.len(), params.skip_cos)));

    // 反復局所探索（ILS）＋焼きなまし: 毎ステップ 1 自由度変異 → 浅い局所最適化 → Metropolis 受理。
    let mut mut_delta: Vec<f64> = Vec::new();
    let mut qvina_grad: Vec<f64> = Vec::new(); // QVina2 スキップ判定の勾配バッファ（再利用）。
    for k in 0..n_steps {
        let mut trial = cur.conf.clone();
        apply_mutation(&mut trial, &mut rng, free_torsions, mut_style, &mut mut_delta);

        // トレース: 変異試行点（BFGS 前）のエネルギー（別 scratch, 主カウンタ不変）。
        let trial_energy = if trace {
            eval_value_grad(lig, scorer, &mut trace_scratch.borrow_mut(), &trial, false, cap, &mut trace_grad)
        } else {
            0.0
        };

        // QuickVina2 スキップ判定: 安価な勾配 1 回で「既知の斜面」と判定したら local 探索を省く。
        if let Some(hist) = history.as_mut() {
            value_grad(&trial, &mut qvina_grad);
            let dof = dof_vector(&trial, free_dofs);
            let g = project_grad(&qvina_grad, free_dofs);
            let significant = hist.is_new_well(&dof, &g);
            hist.push(dof, g);
            if !significant {
                if trace {
                    let (pos, rot, tors) = conf_generic(&trial, root_pivot, free_torsions);
                    trace_rec.push(TraceRecord {
                        run: run_id, step: k, energy: trial_energy, pos, rot, tors,
                        phase: "skip", greater: -1, accepted: -1,
                    });
                }
                continue; // 局所探索をスキップ（cur 不変＝棄却扱い）
            }
        }

        if trace {
            let (pos, rot, tors) = conf_generic(&trial, root_pivot, free_torsions);
            trace_rec.push(TraceRecord {
                run: run_id, step: k, energy: trial_energy, pos, rot, tors,
                phase: "mutate", greater: -1, accepted: -1,
            });
        }

        let res = minimize_free(trial, &value_grad, step_iters, free_dofs);
        let (res_pos, res_inter) = {
            let g = scratch_g.borrow();
            (g.scored_pos.clone(), g.search_key)
        };
        cluster_insert(&mut pool, res.conf.clone(), res_inter, res_pos, params.min_rmsd, pool_cap);
        if patience > 0 {
            if res.energy < best_e - 1e-3 {
                best_e = res.energy;
                stale = 0;
            } else {
                stale += 1;
                if stale >= patience {
                    break;
                }
            }
        }

        // vina-mode は Vina と同じ固定温度（VINA_TEMP）。drift は params の焼きなまし（既定 1.0 一定）。
        let temp = if is_vina {
            VINA_TEMP
        } else {
            let frac = if n_steps > 1 {
                k as f64 / (n_steps - 1) as f64
            } else {
                1.0
            };
            params.temp_init * (params.temp_final / params.temp_init).powf(frac)
        };
        let accept = res.energy < cur.energy
            || rng.r#gen::<f64>() < (-(res.energy - cur.energy) / temp).exp();
        if trace {
            let (pos, rot, tors) = conf_generic(&res.conf, root_pivot, free_torsions);
            trace_rec.push(TraceRecord {
                run: run_id, step: k, energy: res.energy, pos, rot, tors,
                phase: "bfgs", greater: -1, accepted: accept as i8,
            });
        }
        if accept {
            cur = res;
        }
    }

    let mut reps: Vec<(Conformation, f64)> = pool.into_iter().map(|(c, e, _)| (c, e)).collect();
    reps.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let evals = scratch_g.borrow().evals;
    (reps, evals, trace_rec)
}

/// TPE（Tree-structured Parzen Estimator）の 1 run。`single_run` と同型の返り値
/// `(RMSD クラスタ済み代表群, 評価回数)` を返し、`dock_constrained` から同じ集約・polish に載る。
///
/// 流れ: `contact_start` で参照配座を得る → 前半 `warmup` 提案は一様ランダム、後半は良観測から
/// 構築した Parzen モデルでサンプル → 各提案を `minimize_free`（BFGS）で局所最適化 → 観測へ記録し
/// pool へクラスタ挿入。局所最適化・スコア・決定論（seeded `ChaCha8Rng`）は他モードと同一機構を再利用。
#[allow(clippy::too_many_arguments)]
fn single_run_tpe(
    lig: &LigandModel,
    scorer: &Scorer,
    params: &SearchParams,
    n_steps: usize,
    free_torsions: &[usize],
    free_dofs: &[usize],
    seed: u64,
    run_id: usize,
    trace: bool,
) -> (Vec<(Conformation, f64)>, u64, Vec<TraceRecord>) {
    let scratch_g = RefCell::new(EvalScratch::default());
    let cap = params.hunt_cap;
    let value_grad =
        |c: &Conformation, g: &mut Vec<f64>| eval_value_grad(lig, scorer, &mut scratch_g.borrow_mut(), c, false, cap, g);
    let mut trace_rec: Vec<TraceRecord> = Vec::new();
    let trace_scratch = RefCell::new(EvalScratch::default());
    let mut trace_grad: Vec<f64> = Vec::new();

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    // 参照配座（固定 torsion は 0 に保つ）。TPE のモデル空間は「この参照からの差」で定義。
    let reference = contact_start(
        lig, scorer, &mut rng, params.center, params.size, free_torsions, params.uniform_start, cap,
    );
    let (l_limit, g_limit) = tpe::bounds(params.center, params.size, free_torsions.len());
    let tp = params.tpe;
    let local_iters = if tp.local_iters > 0 { tp.local_iters } else { params.chain_iters };

    let pool_cap = params.n_pool_modes;
    let mut pool: Vec<(Conformation, f64, Vec<Vec3>)> = Vec::new();
    let mut obs: Vec<tpe::Obs> = Vec::new();

    let warmup = ((n_steps as f64 * tp.startup_ratio) as usize).max(1);
    let freq = (n_steps.saturating_sub(warmup) / tp.density_reuse.max(1)).max(1);
    let mut model: Option<tpe::TpeModel> = None;
    let mut since_rebuild = 0usize;

    // リガンド root 重心の絶対位置 = root_pivot + conf.position（`Conformation.position` は変位）。
    let root_pivot = lig.root_pivot();
    let half = params.size * 0.5;
    let in_box = |conf: &Conformation| -> bool {
        let abs = conf.position + root_pivot;
        (abs.x - params.center.x).abs() <= half.x
            && (abs.y - params.center.y).abs() <= half.y
            && (abs.z - params.center.z).abs() <= half.z
    };

    for p in 0..n_steps {
        // 提案ベクトル: 前半ウォームアップは一様、後半は Parzen モデル（観測不足時は一様へフォールバック）。
        let (v, phase, greater) = if p < warmup {
            (tpe::warmup_sample(&mut rng, &l_limit, &g_limit), "warmup", -1i8)
        } else {
            if model.is_none() || since_rebuild >= freq {
                model = tpe::TpeModel::build(&obs, &tp, p, &l_limit, &g_limit);
                since_rebuild = 0;
            }
            since_rebuild += 1;
            let ga = model.as_ref().map(|m| m.greater_active()).unwrap_or(false);
            let sv = match &model {
                Some(m) => m.sample(&mut rng, &tp, &l_limit, &g_limit),
                None => tpe::warmup_sample(&mut rng, &l_limit, &g_limit),
            };
            (sv, "model", ga as i8)
        };

        // 提案を配座へ写し BFGS 局所最適化。
        let start = tpe::conf_from_vec(&reference, free_torsions, root_pivot, &v);
        // トレース: 生成点（BFGS 前）を記録（別 scratch で評価, 主カウンタ不変）。
        if trace {
            let se = eval_value_grad(
                lig, scorer, &mut trace_scratch.borrow_mut(), &start, false, cap, &mut trace_grad,
            );
            let (pos, rot, tors) = conf_generic(&start, root_pivot, free_torsions);
            trace_rec.push(TraceRecord {
                run: run_id, step: p, energy: se, pos, rot, tors, phase, greater, accepted: -1,
            });
        }
        let res = minimize_free(start, &value_grad, local_iters, free_dofs);
        // pool 保持は inter キー、TPE 観測（下）は objective（探索地形の学習元）＝分離。
        let (res_pos, res_inter) = {
            let g = scratch_g.borrow();
            (g.scored_pos.clone(), g.search_key)
        };
        cluster_insert(&mut pool, res.conf.clone(), res_inter, res_pos, params.min_rmsd, pool_cap);
        if trace {
            let (pos, rot, tors) = conf_generic(&res.conf, root_pivot, free_torsions);
            trace_rec.push(TraceRecord {
                run: run_id, step: p, energy: res.energy, pos, rot, tors,
                phase: "bfgs", greater: -1, accepted: -1,
            });
        }

        // ボックス内なら観測へ記録（Parzen モデルの更新元）。
        if in_box(&res.conf) {
            obs.push(tpe::Obs {
                v: tpe::vec_from_conf(&reference, free_torsions, root_pivot, &res.conf),
                score: res.energy,
            });
        }
    }

    // 代表は (conf, inter) で返す。inter 昇順（=affinity 良い順）。
    let mut reps: Vec<(Conformation, f64)> = pool.into_iter().map(|(c, e, _)| (c, e)).collect();
    reps.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let evals = scratch_g.borrow().evals;
    (reps, evals, trace_rec)
}

/// 探索トレース 1 行（**全探索モード共通**, 診断用, `SearchParams.trace_path` 有効時のみ収集）。
/// 列は**汎用情報（run/step/energy/pos/rot/torsions）を先**に、**アルゴリズム依存情報（phase/greater/accepted）
/// を後**に置く（`write_trace` 参照）。座標は**絶対値**（pos=root 重心の絶対Å, rot=絶対配向 scaled-axis rad,
/// torsion=絶対角 rad）でモード横断比較を可能にする。
#[derive(Clone)]
struct TraceRecord {
    /// 独立 run のインデックス（共有 TPE は 0）。
    run: usize,
    /// run 内のステップ/提案インデックス。
    step: usize,
    /// その点の探索目的値（inter+intra, hunt_cap 付き, kcal/mol）。
    energy: f64,
    /// リガンド root 重心の絶対座標（Å）。
    pos: Vec3,
    /// 絶対配向（scaled-axis, rad）。
    rot: [f64; 3],
    /// free torsion の絶対角（rad）。
    tors: Vec<f64>,
    /// 生成源（アルゴリズム依存）: MC=`start`/`mutate`/`skip`/`bfgs`, TPE=`warmup`/`model`/`coverage`/`bfgs`。
    phase: &'static str,
    /// TPE `model` 行のみ g(x) 活性 0/1（27 観測以上で 1＝exploration 有効）。他は -1（=`-`）。
    greater: i8,
    /// MC `bfgs` 行のみ Metropolis 受理 0/1。他は -1（=`-`）。
    accepted: i8,
}

/// `Conformation` を**絶対**の (pos, rot[scaled-axis], free torsion 角) へ写す（トレースのモード横断表現）。
fn conf_generic(conf: &Conformation, root_pivot: Vec3, free_torsions: &[usize]) -> (Vec3, [f64; 3], Vec<f64>) {
    let pos = conf.position + root_pivot;
    let sa = conf.orientation.scaled_axis();
    let tors = free_torsions.iter().map(|&t| conf.torsions[t]).collect();
    (pos, [sa.x, sa.y, sa.z], tors)
}

/// トレースを TSV で書き出す（失敗しても探索結果には影響させず警告のみ）。汎用列→アルゴリズム依存列の順。
fn write_trace(
    path: &std::path::Path,
    records: &[TraceRecord],
    center: Vec3,
    size: Vec3,
    torsion_header: &[String],
) {
    use std::fmt::Write as _;
    let mut s = String::new();
    s.push_str("# search trace (all modes): per-step proposal and BFGS-optimized points. Coordinates are absolute.\n");
    // 探索ボックス（config [box] と同義）: center=中心, size=各辺長(Å)。絶対座標の pos_* はこの箱内が探索範囲。
    let _ = writeln!(
        s,
        "# BOX center {:.4} {:.4} {:.4} size {:.4} {:.4} {:.4}",
        center.x, center.y, center.z, size.x, size.y, size.z
    );
    s.push_str("# phase: MC=start/mutate/skip/bfgs, TPE=warmup/model/coverage/bfgs. energy=search objective (inter+intra, capped).\n");
    s.push_str("# greater_active=TPE model g(x) active (0/1), accepted=MC Metropolis accept (0/1), N/A is -.\n");
    // `torsions` 列（; 区切り）の各値が ligand.pdbqt のどの回転結合(BRANCH)に対応するか。順番は列と一致。
    // `serials A-B` は BRANCH 行の 2 原子 serial、`atoms` はその原子名。角度は参照ポーズからの絶対 torsion(rad)。
    s.push_str("# torsions column order maps to these ligand.pdbqt rotatable bonds:\n");
    for line in torsion_header {
        s.push_str(line);
        s.push('\n');
    }
    s.push_str("run\tstep\tenergy\tpos_x\tpos_y\tpos_z\trot_x\trot_y\trot_z\ttorsions\tphase\tgreater_active\taccepted\n");
    let flag = |v: i8| match v {
        0 => "0",
        1 => "1",
        _ => "-",
    };
    for r in records {
        let tors: Vec<String> = r.tors.iter().map(|x| format!("{x:.4}")).collect();
        let _ = writeln!(
            s,
            "{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}",
            r.run, r.step, r.energy,
            r.pos.x, r.pos.y, r.pos.z, r.rot[0], r.rot[1], r.rot[2],
            tors.join(";"), r.phase, flag(r.greater), flag(r.accepted),
        );
    }
    match std::fs::write(path, s) {
        Ok(()) => eprintln!("search trace written: {} ({} rows)", path.display(), records.len()),
        Err(e) => eprintln!("warning: failed to write search trace ({}): {e}", path.display()),
    }
}

/// **共有観測 TPE**（opt-in, `tpe_shared=true`）。独立 `n_runs` run の代わりに、総予算
/// `budget = n_runs × n_steps` を **1 本の共有観測プール・単一 Parzen モデル**で逐次探索する。
/// warmup は先頭 1 回のみ。周期 `reanchor_period` ごとに **未踏域カバレッジ加重の探索的スタート**を注入して
/// 多始点の頑健性を保つ（観測・モデルはリセットしない＝前回結果を再利用）。返り値・下流集約は他モードと同型。
///
/// 座標系の注意: `conf_from_vec`/`vec_from_conf` の rot・torsion 次元は **reference 相対**のため、観測を
/// 共有するには**単一の固定 global 参照**で全エンコードする必要がある。本関数は先頭 `contact_start` を
/// global 参照として固定し、以降の探索的スタートもこの参照でエンコードして同一モデル空間に載せる。
#[allow(clippy::too_many_arguments)]
fn single_search_tpe_shared(
    lig: &LigandModel,
    scorer: &Scorer,
    params: &SearchParams,
    n_steps: usize,
    free_torsions: &[usize],
    free_dofs: &[usize],
    seed: u64,
    run_id: usize,
    trace: bool,
) -> (Vec<(Conformation, f64)>, u64, Vec<TraceRecord>) {
    let scratch_g = RefCell::new(EvalScratch::default());
    let cap = params.hunt_cap;
    let value_grad =
        |c: &Conformation, g: &mut Vec<f64>| eval_value_grad(lig, scorer, &mut scratch_g.borrow_mut(), c, false, cap, g);

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    // 固定 global 参照（全観測・全サンプルのエンコード基準）。以降アンカーを変えても参照は不変。
    let reference = contact_start(
        lig, scorer, &mut rng, params.center, params.size, free_torsions, params.uniform_start, cap,
    );
    let (l_limit, g_limit) = tpe::bounds(params.center, params.size, free_torsions.len());
    let tp = params.tpe;
    let local_iters = if tp.local_iters > 0 { tp.local_iters } else { params.chain_iters };
    let root_pivot = lig.root_pivot();
    // カバレッジ距離の角度スケール（rad→Å 換算）。1 rad の回転 ≈ 回転半径 Å の変位。
    let ang_scale = gyration_radius(&lig.reference_scored_positions()).max(1.0);

    // 複雑さ連動の n_steps 縮小（軽量化）: 提案数を自由度 T=free_torsions.len() に単調連動して削る。低自由度ほど
    // n=1 で収束済みゆえ削れる（`HANDOFF.regularization.md` §5.1）。段階スケール（多段階）:
    //   step_scale(T) = min(1.0, rigid_step_scale + rigid_step_per_tors·T)
    // 最剛直(T=0)=rigid_step_scale、T が増すごと per_tors ずつ増え、T≥(1−scale)/per_tors で 1.0（=full, 高自由度は
    // 最適化不足ゆえ削らない）。rigid_step_scale>=1.0 で全 T が 1.0＝ビット不変。budget 縮小で warmup/freq も比例縮小。
    let step_scale = if tp.rigid_step_scale >= 1.0 {
        1.0
    } else {
        (tp.rigid_step_scale + tp.rigid_step_per_tors * free_torsions.len() as f64).min(1.0)
    };
    let n_steps_eff = if step_scale < 1.0 {
        ((n_steps as f64 * step_scale) as usize).max(tp.rigid_step_floor)
    } else {
        n_steps
    };
    let budget = params.n_runs.max(1) * n_steps_eff.max(1);
    let warmup = ((budget as f64 * tp.startup_ratio) as usize).max(1);
    let freq = (budget.saturating_sub(warmup) / tp.density_reuse.max(1)).max(1);
    // リアンカー周期: 0=周期リアンカーなし（単一アンカーの共有探索, 推奨）。>0 で N 提案ごとに探索的 restart。
    // Astex では有無で精度ほぼ不変（利得源は共有観測プール自体）＝既定 0 で単一アンカー。
    let reanchor_period = tp.reanchor_period;

    let pool_cap = params.n_pool_modes;
    let mut pool: Vec<(Conformation, f64, Vec<Vec3>)> = Vec::new();
    let mut obs: Vec<tpe::Obs> = Vec::new();
    let mut model: Option<tpe::TpeModel> = None;
    let mut since_rebuild = 0usize;

    // 局所チェーン（chain_len>0 で有効）: competitive 提案を Drift MC で精密化して MC の持続滞在を移植。
    // best_e は「これまでの全提案の最良 energy」（ゲート基準）。既定 0 なら rng 消費ゼロ＝現行とビット一致。
    // TORSDOF 条件付き抑制: 剛直リガンド（free torsion 数 < rigid_torsdof）はチェーン歩数を rigid_local_chain へ
    // 切替える（剛直デコイの偽陽性深極小の掘りすぎを抑え EF1% を守る, `HANDOFF.ef1_diagnosis.md`）。rigid_torsdof=0
    // なら n<0 が常に偽＝抑制なし＝現行とビット一致。free_torsions は per-call 固定なので先頭で確定。
    let chain_len = if free_torsions.len() < tp.rigid_torsdof {
        tp.rigid_local_chain
    } else {
        tp.local_chain
    };
    let mut best_e = f64::INFINITY;
    let mut chain_delta: Vec<f64> = Vec::new();
    let chain_temp = params.temp_init;

    // 局所探索スキップ（QuickVina2 相当, tp.skip_local で有効）: 非 warmup 提案の start を勾配1回で判定し、
    // 近傍の既知斜面と勾配方向が一致する（同一 basin へ向かう）なら高価な初期 BFGS を省く。RNG 不使用＝決定論。
    // TORSDOF ゲート: skip_torsdof>0 のとき柔軟リガンド（free torsion 数 ≥ 閾値）ではスキップを無効化する
    // （スキップの精度コストは高DOF に集中, `docs/findings.202607141756`）。0 では全リガンドに適用＝バイト不変。
    // スキップは RNG 不使用ゆえ、無効化しても search の RNG ストリームは不変＝skip OFF と決定論的に一致。
    let skip_active = match params.skip_local {
        SkipLocal::Off => false,
        // 全リガンドに適用（QuickVina2 と同じ適用範囲）。
        SkipLocal::Qvina2 => true,
        // 剛直リガンドに限定（自由 torsion 数 < tpe_skip_torsdof。0 ならゲート無し）。
        SkipLocal::TpeRigid => tp.skip_torsdof == 0 || free_torsions.len() < tp.skip_torsdof,
    };
    let mut skip_history = skip_active
        .then(|| HistoryBuffer::new(QVinaParams::for_dofs(free_dofs.len(), tp.skip_cos)));
    // 局所チェーン margin の skip 対象別分離: skip 有効側は `local_chain_margin`（狭・過剰発火抑制）、skip 無効側は
    // `nonskip_local_chain_margin`（>0.0 で広・柔軟の精度回収）。0.0（既定）なら分離せず全リガンド local_chain_margin
    // ＝ビット不変。margin はゲート閾値のみでゲート内は同一処理ゆえ RNG 消費に影響しない（skip OFF 側は決定論一致）。
    let chain_margin = if tp.nonskip_local_chain_margin > 0.0 && !skip_active {
        tp.nonskip_local_chain_margin
    } else {
        tp.local_chain_margin
    };
    let mut skip_grad: Vec<f64> = Vec::new();

    // 診断トレース（trace 有効時のみ）。生成点のエネルギーは主カウンタを汚さない別 scratch で評価。
    let mut trace_rec: Vec<TraceRecord> = Vec::new();
    let trace_scratch = RefCell::new(EvalScratch::default());
    let mut trace_grad: Vec<f64> = Vec::new();

    let half = params.size * 0.5;
    let in_box = |conf: &Conformation| -> bool {
        let abs = conf.position + root_pivot;
        (abs.x - params.center.x).abs() <= half.x
            && (abs.y - params.center.y).abs() <= half.y
            && (abs.z - params.center.z).abs() <= half.z
    };

    for p in 0..budget {
        // スタート配座の決め方: warmup=一様、周期境界=探索的カバレッジスタート、それ以外=共有モデル。
        // phase/greater はトレース用（生成源と g(x) 活性）。
        let at_boundary = p > 0 && reanchor_period > 0 && p % reanchor_period == 0;
        let (start, phase, greater): (Conformation, &'static str, i8) = if p < warmup {
            let v = tpe::warmup_sample(&mut rng, &l_limit, &g_limit);
            (tpe::conf_from_vec(&reference, free_torsions, root_pivot, &v), "warmup", -1)
        } else if at_boundary {
            // 未踏域カバレッジ加重の探索的スタート（coverage_weight=0 なら従来のエネルギー基準）。
            let c = coverage_start(
                lig, scorer, &mut rng, params.center, params.size, free_torsions,
                params.uniform_start, cap, &reference, root_pivot, &obs, ang_scale,
                tp.coverage_weight,
            );
            (c, "coverage", -1)
        } else {
            if model.is_none() || since_rebuild >= freq {
                model = tpe::TpeModel::build(&obs, &tp, p, &l_limit, &g_limit);
                since_rebuild = 0;
            }
            since_rebuild += 1;
            let ga = model.as_ref().map(|m| m.greater_active()).unwrap_or(false);
            let v = match &model {
                Some(m) => m.sample(&mut rng, &tp, &l_limit, &g_limit),
                None => tpe::warmup_sample(&mut rng, &l_limit, &g_limit),
            };
            (tpe::conf_from_vec(&reference, free_torsions, root_pivot, &v), "model", ga as i8)
        };

        // トレース: 生成点（BFGS 前）を記録。エネルギーは別 scratch で評価（主 eval カウンタ不変）。
        if trace {
            let se = eval_value_grad(
                lig, scorer, &mut trace_scratch.borrow_mut(), &start, false, cap, &mut trace_grad,
            );
            let (pos, rot, tors) = conf_generic(&start, root_pivot, free_torsions);
            trace_rec.push(TraceRecord {
                run: run_id, step: p, energy: se, pos, rot, tors, phase, greater, accepted: -1,
            });
        }

        // 局所探索スキップ（QuickVina2 相当）: 非 warmup 提案の start を勾配1回で判定。近傍の既知斜面と方向一致
        // （同一 basin）なら初期 BFGS・チェーン・pool 挿入・obs 追加をすべて省いて次提案へ（既知 basin の極小は
        // 既に pool/obs に在る）。判定用 value_grad は主スコアラで評価＝実 eval に計上（安価な BFGS 代替）。
        if let Some(hist) = skip_history.as_mut() {
            if phase != "warmup" {
                let se = value_grad(&start, &mut skip_grad);
                let dof = dof_vector(&start, free_dofs);
                let g = project_grad(&skip_grad, free_dofs);
                let significant = hist.is_new_well(&dof, &g);
                hist.push(dof, g);
                if !significant {
                    if trace {
                        let (pos, rot, tors) = conf_generic(&start, root_pivot, free_torsions);
                        trace_rec.push(TraceRecord {
                            run: run_id, step: p, energy: se, pos, rot, tors,
                            phase: "skip", greater: -1, accepted: -1,
                        });
                    }
                    continue;
                }
            }
        }

        let res = minimize_free(start, &value_grad, local_iters, free_dofs);

        // トレース: BFGS 最適化点（同 step）を記録。
        if trace {
            let (pos, rot, tors) = conf_generic(&res.conf, root_pivot, free_torsions);
            trace_rec.push(TraceRecord {
                run: run_id, step: p, energy: res.energy, pos, rot, tors,
                phase: "bfgs", greater: -1, accepted: -1,
            });
        }
        let (res_pos, res_inter) = {
            let g = scratch_g.borrow();
            (g.scored_pos.clone(), g.search_key)
        };
        cluster_insert(&mut pool, res.conf.clone(), res_inter, res_pos, params.min_rmsd, pool_cap);

        // 局所チェーン: 非 warmup かつ competitive（初期 BFGS が best_so_far+margin 以下）な提案を Drift MC で
        // 精密化。チェーンの最良ポーズを観測に採用し、各局所最小は pool へ。best_e は起動判定に前提案までの値を使う。
        let mut obs_conf = res.conf.clone();
        let mut obs_e = res.energy;
        if chain_len > 0 && phase != "warmup" && res.energy <= best_e + chain_margin {
            let mut cur_conf = res.conf.clone();
            let mut cur_e = res.energy;
            for _ in 0..chain_len {
                let mut trial = cur_conf.clone();
                apply_mutation(
                    &mut trial, &mut rng, free_torsions,
                    MutationStyle::Refine { scale: tp.local_chain_scale }, &mut chain_delta,
                );
                let cres = minimize_free(trial, &value_grad, local_iters, free_dofs);
                let (c_pos, c_inter) = {
                    let g = scratch_g.borrow();
                    (g.scored_pos.clone(), g.search_key)
                };
                cluster_insert(&mut pool, cres.conf.clone(), c_inter, c_pos, params.min_rmsd, pool_cap);
                let accept = cres.energy < cur_e
                    || rng.r#gen::<f64>() < (-(cres.energy - cur_e) / chain_temp).exp();
                if trace {
                    let (pos, rot, tors) = conf_generic(&cres.conf, root_pivot, free_torsions);
                    trace_rec.push(TraceRecord {
                        run: run_id, step: p, energy: cres.energy, pos, rot, tors,
                        phase: "chain", greater: -1, accepted: accept as i8,
                    });
                }
                if cres.energy < obs_e {
                    obs_e = cres.energy;
                    obs_conf = cres.conf.clone();
                }
                if accept {
                    cur_conf = cres.conf;
                    cur_e = cres.energy;
                }
            }
        }
        best_e = best_e.min(obs_e);

        if in_box(&obs_conf) {
            obs.push(tpe::Obs {
                v: tpe::vec_from_conf(&reference, free_torsions, root_pivot, &obs_conf),
                score: obs_e,
            });
        }
    }

    let mut reps: Vec<(Conformation, f64)> = pool.into_iter().map(|(c, e, _)| (c, e)).collect();
    reps.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let evals = scratch_g.borrow().evals;
    (reps, evals, trace_rec)
}

fn start_score(lig: &LigandModel, scorer: &Scorer, c: &Conformation, cap: f64) -> f64 {
    let pos = lig.world_coords(c);
    scorer.search_score(&lig.scored_atoms_at(&pos), cap) + lig.closure_energy(&pos)
}

/// 共有 TPE の探索的スタート: `contact_start` 同様に複数試行から選ぶが、選択基準に**未踏域カバレッジ**を
/// 加える。`coverage_weight=0` なら純エネルギー基準（`contact_start` と同等）。>0 のとき
/// `energy − coverage_weight × novelty`（novelty=既存観測への最小距離）を最小化する候補を選ぶ＝低エネルギーかつ
/// 未探索な launch を優先。決定論は呼び出し側 rng で担保。
#[allow(clippy::too_many_arguments)]
fn coverage_start<R: Rng>(
    lig: &LigandModel,
    scorer: &Scorer,
    rng: &mut R,
    center: Vec3,
    size: Vec3,
    free_torsions: &[usize],
    uniform: bool,
    cap: f64,
    reference: &Conformation,
    root_pivot: Vec3,
    obs: &[tpe::Obs],
    ang_scale: f64,
    coverage_weight: f64,
) -> Conformation {
    let n_tries = if uniform { 20 } else { 60 };
    let sample = |rng: &mut R| -> Conformation {
        let mut c = lig.random_in_box(rng, center, size);
        lock_torsions(&mut c, free_torsions);
        c
    };
    let metric = |c: &Conformation| -> f64 {
        let e = start_score(lig, scorer, c, cap);
        if coverage_weight > 0.0 && !obs.is_empty() {
            let v = tpe::vec_from_conf(reference, free_torsions, root_pivot, c);
            let nov = tpe::min_dist_to_obs(&v, obs, ang_scale);
            e - coverage_weight * nov
        } else {
            e
        }
    };
    let mut best_c = sample(rng);
    let mut best_m = metric(&best_c);
    for _ in 1..n_tries {
        let c = sample(rng);
        let m = metric(&c);
        if m < best_m {
            best_m = m;
            best_c = c;
        }
    }
    best_c
}

/// 受容体と好ましく接触する初期配置を**複数試行から best を選ぶ**（Vina の randomize 流＝各 run に
/// productive な launch を与える）。位置・配向・torsion は random_in_box で完全ランダム化済み。
/// 選択エネルギーは hunt_cap 付き search_score（激突を上限化して過剰な棄却を避ける）。
/// 浮遊（E≈0, 勾配≈0 で局所最適化が無効）や激突開始を避け、深い基へ届きやすくする。
#[allow(clippy::too_many_arguments)]
fn contact_start<R: Rng>(
    lig: &LigandModel,
    scorer: &Scorer,
    rng: &mut R,
    center: Vec3,
    size: Vec3,
    free_torsions: &[usize],
    uniform: bool,
    cap: f64,
) -> Conformation {
    // 固定 torsion を 0（参照＝コア剛体）に戻した初期配置を作る。
    let sample = |rng: &mut R| -> Conformation {
        let mut c = lig.random_in_box(rng, center, size);
        lock_torsions(&mut c, free_torsions);
        c
    };
    // grid は勾配場が滑らかなため少なめの試行で十分。direct は接触棄却が要るので多め。
    let n_tries = if uniform { 20 } else { 60 };
    let energy = |c: &Conformation| start_score(lig, scorer, c, cap);
    let mut best_c = sample(rng);
    let mut best_e = energy(&best_c);
    for _ in 1..n_tries {
        // 好ましい接触（負エネルギー）に達したら早期終了（決定論・RNG 消費は seed 依存で再現）。
        if best_e < -1.0 {
            break;
        }
        let c = sample(rng);
        let e = energy(&c);
        if e < best_e {
            best_e = e;
            best_c = c;
        }
    }
    best_c
}

/// `free_torsions` に含まれない torsion を 0（参照）に固定する。
/// `free_torsions` は小さいため線形 `contains` で十分（HashSet 確保を避け contact_start の毎試行アロクを除去）。
fn lock_torsions(conf: &mut Conformation, free_torsions: &[usize]) {
    for (k, t) in conf.torsions.iter_mut().enumerate() {
        if !free_torsions.contains(&k) {
            *t = 0.0;
        }
    }
}

/// 1 自由度変異: 並進・配向・**自由** torsion のうち 1 つだけを動かす（固定 torsion は不動）。
/// entity 選択・torsion 摂動（±π）・apply は共通で、並進/配向の**振幅のみ `style` で分岐**する。
/// 乱数消費はスタイルごとに従来 `mutate`/`mutate_vina` と一致（決定論維持）。
fn apply_mutation<R: Rng>(
    conf: &mut Conformation,
    rng: &mut R,
    free_torsions: &[usize],
    style: MutationStyle,
    delta: &mut Vec<f64>,
) {
    use std::f64::consts::PI;
    // entity: 0=並進, 1=配向, 2..=自由 torsion
    let k = rng.gen_range(0..(2 + free_torsions.len()));
    // 再利用バッファをゼロ初期化（毎ステップの `vec![0.0; dim]` 確保を回避）。RNG 消費順は不変。
    delta.clear();
    delta.resize(conf.dim(), 0.0);
    let d = delta;
    match k {
        0 => match style {
            // drift: 各成分 ±2 Å。vina: amplitude · 単位球内乱点。
            MutationStyle::Drift => {
                for v in d.iter_mut().take(3) {
                    *v = rng.gen_range(-2.0..2.0);
                }
            }
            // refine: Drift を scale 倍に縮小（scale=1.0 で -2..2 と同一＝ビット一致）。
            MutationStyle::Refine { scale } => {
                for v in d.iter_mut().take(3) {
                    *v = rng.gen_range(-2.0 * scale..2.0 * scale);
                }
            }
            MutationStyle::Vina { .. } => {
                let (x, y, z) = random_in_unit_sphere(rng);
                d[0] = VINA_AMPLITUDE * x;
                d[1] = VINA_AMPLITUDE * y;
                d[2] = VINA_AMPLITUDE * z;
            }
        },
        1 => match style {
            // drift: 回転ベクトル各成分 ±1.0 rad。vina: (amplitude/gyration) · 単位球内乱点。
            MutationStyle::Drift => {
                for v in d.iter_mut().take(6).skip(3) {
                    *v = rng.gen_range(-1.0..1.0);
                }
            }
            // refine: Drift を scale 倍に縮小（scale=1.0 で -1..1 と同一＝ビット一致）。
            MutationStyle::Refine { scale } => {
                for v in d.iter_mut().take(6).skip(3) {
                    *v = rng.gen_range(-1.0 * scale..1.0 * scale);
                }
            }
            MutationStyle::Vina { gyration } => {
                let s = if gyration > 1e-6 {
                    VINA_AMPLITUDE / gyration
                } else {
                    VINA_AMPLITUDE
                };
                let (x, y, z) = random_in_unit_sphere(rng);
                d[3] = s * x;
                d[4] = s * y;
                d[5] = s * z;
            }
        },
        _ => {
            // 1 つの自由 torsion を摂動。Drift/Vina は ±π（全再サンプリング）、Refine は ±π·scale（局所化）。
            let t = free_torsions[k - 2];
            let amp = match style {
                MutationStyle::Refine { scale } => PI * scale,
                _ => PI,
            };
            d[6 + t] = rng.gen_range(-amp..amp);
        }
    }
    conf.apply_delta(d);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ligand::LigandModel;
    use ist_io::pdbqt;

    const LIG: &str = "\
ROOT
ATOM      1  C   LIG A   1       0.000   0.000   0.000  0.00  0.00    +0.000 C
ATOM      2  C   LIG A   1       1.500   0.000   0.000  0.00  0.00    +0.000 C
ATOM      3  O   LIG A   1       0.000   1.500   0.000  0.00  0.00    -0.300 OA
ENDROOT
TORSDOF 0
";

    #[test]
    fn macrocycle_restraint_affects_search_pool_and_polish_even_when_only_g_moves() {
        let mol = pdbqt::parse_str(include_str!("../tests/data/ring.pdbqt")).unwrap();
        let lig = LigandModel::new(&mol);
        let scorer = Scorer::new(&[], Vec3::zeros(), Vec3::repeat(20.0));
        let closed = Conformation::identity(lig.n_torsions());
        let mut open = closed.clone();
        open.torsions[4] = 0.8; // 切断端の CG は軸上。結合長を変えずに角度だけ壊す。
        assert_eq!(lig.scored_positions(&open), lig.scored_positions(&closed));
        let penalty = lig.closure_energy(&lig.world_coords(&open));
        assert!(penalty > 10.0);
        for exact in [false, true] {
            let mut s = EvalScratch::default();
            let mut grad = Vec::new();
            let base = eval_value_grad(&lig, &scorer, &mut s, &closed, exact, 1.0, &mut grad);
            let e = eval_value_grad(&lig, &scorer, &mut s, &open, exact, 1.0, &mut grad);
            assert!((e - base - penalty).abs() < 1e-9);
            assert_eq!(s.search_key, penalty);
            assert!(grad[6 + 4] > 0.0);
        }
    }

    fn translated(base: &Conformation, dx: f64) -> Conformation {
        let mut c = base.clone();
        c.apply_delta(&[dx, 0.0, 0.0, 0.0, 0.0, 0.0]);
        c
    }

    /// `polishes_before_merge` は `Vina` だけ真。段の順序を決めるのはこの述語
    /// 1 つなので、手法を足したときに畳み込みの前後を選べることを固定する。
    #[test]
    fn only_vina_polishes_before_merge() {
        assert!(!Ranking::Polish.polishes_before_merge());
        assert!(Ranking::Vina.polishes_before_merge());
    }

    /// `Vina` の順位キーは polish 後の厳密 `inter + intra`（Vina の sort キー）。
    /// `rank_key` には従わない（Vina の規約が inter+intra 固定だから）。
    #[test]
    fn vina_ranks_by_exact_inter_plus_intra() {
        let f = PoseFeatures {
            search_key: -1.0,
            exact_inter: -8.0,
            exact_intra: 0.5,
            objective: -7.5,
            cluster_size: 3,
            n_runs_hit: 2,
        };
        for rk in [RankKey::Inter, RankKey::InterIntra, RankKey::Objective] {
            assert_eq!(
                Ranking::Vina.keys(&f, rk),
                PoseKey(-7.5, -8.0),
                "rank_key に依存しない: {rk:?}"
            );
            assert_eq!(Ranking::Vina.cluster_key(&f, rk), -7.5);
        }
    }

    #[test]
    fn cluster_merge_separates_modes_and_keeps_lowest() {
        let mol = pdbqt::parse_str(LIG).unwrap();
        let lig = LigandModel::new(&mol);
        let id = Conformation::identity(lig.n_torsions());

        // モード A: 原点近傍に 2 ポーズ（0Å e=-5 run0, 0.5Å e=-6 run1）→ 同一クラスタ、代表は -6。
        // モード B: 10Å 離れ e=-4 run0 → 別クラスタ。
        let cands = vec![
            (id.clone(), -5.0, 0usize),
            (translated(&id, 0.5), -6.0, 1usize),
            (translated(&id, 10.0), -4.0, 0usize),
        ];
        let reps = cluster_merge(&lig, cands, 2.0, 9);
        assert_eq!(reps.len(), 2, "2 distinct modes expected");
        // 昇順: [0]=モードA代表(-6), [1]=モードB(-4)。
        assert!((reps[0].key - (-6.0)).abs() < 1e-9, "lowest-energy rep of mode A");
        assert!((reps[1].key - (-4.0)).abs() < 1e-9, "mode B");
        // 代表 A は 0.5Å 側（低エネルギー）であること。
        let p0 = lig.scored_positions(&reps[0].conf);
        assert!((p0[0].x - 0.5).abs() < 1e-9);
        // 統計: モード A は 2 候補・2 run、モード B は 1 候補・1 run。
        assert_eq!((reps[0].size, reps[0].runs), (2, 2), "A の畳み込み数と寄与 run");
        assert_eq!((reps[1].size, reps[1].runs), (1, 1), "B の畳み込み数と寄与 run");
    }

    #[test]
    fn cluster_merge_respects_cap() {
        let mol = pdbqt::parse_str(LIG).unwrap();
        let lig = LigandModel::new(&mol);
        let id = Conformation::identity(lig.n_torsions());
        // 5 個の十分離れたモード、cap=3 → 3 個（最低エネルギー側）。
        let cands: Vec<(Conformation, f64, usize)> = (0..5)
            .map(|i| (translated(&id, 10.0 * i as f64), -(i as f64), 0usize))
            .collect();
        let reps = cluster_merge(&lig, cands, 2.0, 3);
        assert_eq!(reps.len(), 3);
    }

    /// **代表の枠が尽きた後も帰属は数える。** 打ち切りで大きさを取りこぼさないこと。
    #[test]
    fn cluster_merge_counts_members_after_cap() {
        let mol = pdbqt::parse_str(LIG).unwrap();
        let lig = LigandModel::new(&mol);
        let id = Conformation::identity(lig.n_torsions());
        // cap=1。原点クラスタに 3 件（うち 2 件は cap 到達後に来る）＋ 10Å 離れた 1 件。
        let cands = vec![
            (id.clone(), -9.0, 0usize),          // 代表になる
            (translated(&id, 10.0), -8.0, 1usize), // cap 到達後。新代表にはならない
            (translated(&id, 0.3), -7.0, 2usize),  // 原点クラスタに帰属
            (translated(&id, 0.6), -6.0, 2usize),  // 同じ run なので runs は増えない
        ];
        let reps = cluster_merge(&lig, cands, 2.0, 1);
        assert_eq!(reps.len(), 1, "代表は cap=1 件");
        assert_eq!(reps[0].size, 3, "原点クラスタに 3 件帰属（10Å 側は別クラスタなので除く）");
        assert_eq!(reps[0].runs, 2, "寄与 run は run0 と run2 の 2 本（run2 の重複は数えない）");
    }

    /// run 内のプールの閾値 `min_rmsd` は run 間のマージの `cluster_rmsd` と別の既定値を持つ。
    /// AutoDock Vina が 2 段で別の基準を使うのに合わせている。
    #[test]
    fn min_rmsd_defaults_to_one_angstrom_and_is_separate_from_cluster_rmsd() {
        let p = SearchParams::default();
        assert_eq!(p.min_rmsd, 1.0);
        assert_eq!(p.cluster_rmsd, 2.0);
    }

    /// `Ranking` のキーは `PoseFeatures` だけから決まる。新しい手法を足すときに
    /// 既存の手法の順序が変わらないことを押さえる。
    #[test]
    fn ranking_keys_use_only_features() {
        // 厳密 inter は a が良いが、intra を足すと b が良くなる候補の組。
        let a = PoseFeatures {
            search_key: -10.0, exact_inter: -9.0, exact_intra: 2.0, objective: -7.0,
            cluster_size: 5, n_runs_hit: 2,
        };
        let b = PoseFeatures {
            search_key: -9.0, exact_inter: -8.5, exact_intra: 0.0, objective: -8.5,
            cluster_size: 50, n_runs_hit: 20,
        };
        let rk = RankKey::Inter;
        // Vina: inter + intra（a は -7.0、b は -8.5）で b が上位
        assert!(Ranking::Vina.keys(&b, rk).cmp_asc(&Ranking::Vina.keys(&a, rk)).is_lt());
        // Polish: 厳密 inter（rank_key=Inter）で a が上位
        assert!(Ranking::Polish.keys(&a, rk).cmp_asc(&Ranking::Polish.keys(&b, rk)).is_lt());
    }

    /// 代表選抜キーと最終順位の主キーの関係。エネルギー系では一致する。
    /// 畳み込み後にしか決まらない量（クラスタの大きさなど）を足すときは、代表選抜を
    /// エネルギーに固定したまま `keys` だけ差し替えられるように分けてある。
    #[test]
    fn cluster_key_matches_primary_key_for_energy_rankings() {
        let f = PoseFeatures {
            search_key: -10.0, exact_inter: -8.0, exact_intra: 1.0, objective: -7.0,
            cluster_size: 5, n_runs_hit: 2,
        };
        let rk = RankKey::Inter;
        assert_eq!(Ranking::Vina.cluster_key(&f, rk), f.exact_inter + f.exact_intra);
        assert_eq!(Ranking::Vina.keys(&f, rk).0, f.exact_inter + f.exact_intra);
        assert_eq!(Ranking::Polish.cluster_key(&f, rk), f.exact_inter);
        assert_eq!(Ranking::Polish.keys(&f, rk).0, f.exact_inter);
    }

    /// 現在の手法はどちらもエネルギーだけで決めるので、クラスタ統計は順位の根拠にならない。
    /// 大きさを使う手法を足したら、この判定を true にして出力にも載せる。
    #[test]
    fn energy_rankings_do_not_use_cluster_stats() {
        assert!(!Ranking::Vina.uses_cluster_stats());
        assert!(!Ranking::Polish.uses_cluster_stats());
    }

    /// `rank_key` は `Polish` のときだけ効く。
    #[test]
    fn rank_key_only_affects_polish_ranking() {
        let f = PoseFeatures {
            search_key: -10.0, exact_inter: -8.0, exact_intra: 2.0, objective: -5.0,
            cluster_size: 1, n_runs_hit: 1,
        };
        assert_eq!(Ranking::Polish.keys(&f, RankKey::Inter).0, -8.0);
        assert_eq!(Ranking::Polish.keys(&f, RankKey::InterIntra).0, -6.0);
        assert_eq!(Ranking::Polish.keys(&f, RankKey::Objective).0, -5.0);
        // Vina は rank_key に依らず、常に厳密 inter + intra（-8.0 + 2.0）
        for rk in [RankKey::Inter, RankKey::InterIntra, RankKey::Objective] {
            assert_eq!(Ranking::Vina.keys(&f, rk).0, -6.0);
        }
    }

    /// 主キーが同点なら副キーで決まる。
    #[test]
    fn pose_key_breaks_ties_with_secondary() {
        let a = PoseKey(-5.0, -9.0);
        let b = PoseKey(-5.0, -8.0);
        assert!(a.cmp_asc(&b).is_lt(), "同点なら副キーの小さい方が上位");
    }

    /// 最終候補の選び方の既定は `Polish`（畳み込み後に polish し、厳密値で付け直す）。
    /// `rank_key` は `Polish` のときだけ効く。
    #[test]
    fn ranking_defaults_to_polish_in_search_params() {
        let p = SearchParams::default();
        assert_eq!(p.ranking, Ranking::Polish);
        assert_eq!(p.rank_key, RankKey::Inter);
    }

    /// ポーズ保持 3 段の上限は `SearchParams` でも別フィールドで、既定はすべて 9。
    /// 以前は run 内プールとマージ段が `max(polish_modes, n_modes)` を共有していたため、
    /// 出力数を変えるとプールの広さも動いてしまっていた。
    #[test]
    fn retention_caps_are_separate_fields_in_search_params() {
        let p = SearchParams::default();
        // AutoDock Vina に合わせた既定: プール 20 / マージ 20 / 出力 9
        assert_eq!(p.n_pool_modes, 20);
        assert_eq!(p.polish_modes, 20);
        assert_eq!(p.n_output_modes, 9);

        // 出力数だけ動かしてもプールとマージ段は動かない。
        let q = SearchParams { n_output_modes: 30, ..SearchParams::default() };
        assert_eq!(q.n_pool_modes, 20);
        assert_eq!(q.polish_modes, 20);
    }

    /// `cluster_insert`（run 内のプール）は与えた閾値で刻みの細かさが変わる。
    /// 1.5 Å 離れた 2 ポーズは、閾値 1.0 では別、閾値 2.0 では同一になる。
    #[test]
    fn cluster_insert_granularity_follows_its_threshold() {
        let mol = pdbqt::parse_str(LIG).unwrap();
        let lig = LigandModel::new(&mol);
        let conf = Conformation::identity(lig.n_torsions());
        let a = vec![Vec3::new(0.0, 0.0, 0.0)];
        let b = vec![Vec3::new(1.5, 0.0, 0.0)];

        let mut pool: Vec<(Conformation, f64, Vec<Vec3>)> = Vec::new();
        cluster_insert(&mut pool, conf.clone(), -5.0, a.clone(), 1.0, 10);
        cluster_insert(&mut pool, conf.clone(), -4.0, b.clone(), 1.0, 10);
        assert_eq!(pool.len(), 2, "閾値 1.0 Å では 1.5 Å 離れた 2 ポーズは別のモード");

        let mut pool2: Vec<(Conformation, f64, Vec<Vec3>)> = Vec::new();
        cluster_insert(&mut pool2, conf.clone(), -5.0, a, 2.0, 10);
        cluster_insert(&mut pool2, conf, -4.0, b, 2.0, 10);
        assert_eq!(pool2.len(), 1, "閾値 2.0 Å では同一のモードにまとめられる");
        assert_eq!(pool2[0].1, -5.0, "同一とみなした場合はエネルギーの良い側が残る");
    }
}
