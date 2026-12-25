//! TOML 実行設定（M2〜）。
//!
//! 探索ボックス（中心・サイズ）と実行パラメータ（シード・探索網羅性）を `serde` で受ける。
//! 例:
//! ```toml
//! [box]
//! center = [-1.99, 14.25, 16.24]
//! size = [20.0, 20.0, 20.0]
//!
//! [run]
//! seed = 42
//! n_runs = 20
//! n_steps = 40
//! ```

use std::path::Path;

use serde::Deserialize;

use crate::IoError;

/// 実行設定全体。
#[derive(Debug, Clone, Deserialize)]
pub struct RunConfig {
    /// 受容体指定（任意。CLI 引数で渡す場合は不要）。
    #[serde(default)]
    pub receptor: Option<ReceptorConfig>,
    #[serde(rename = "box")]
    pub r#box: BoxConfig,
    #[serde(default)]
    pub run: RunOpts,
    /// スクリーニング（M3 `screen`）用パラメータ。
    #[serde(default)]
    pub screen: ScreenOpts,
    /// [`parse_with_mode`] がモード別既定として注入したキーの一覧（`"key = value"` 形式）。
    /// 設定ファイルには無い項目なので serde では読まない。表示・記録用。
    #[serde(skip)]
    pub mode_defaults_applied: Vec<String>,
    /// [`parse_with_mode`] が解決した実効モード。`load`（モード別既定なし）では None。
    #[serde(skip)]
    pub effective_search: Option<SearchMode>,
}

/// `screen` 用パラメータ（既定値あり）。
#[derive(Debug, Clone, Deserialize)]
pub struct ScreenOpts {
    /// 一括棄却の閾値: seed のドッキング目的関数値が これを上回るクラスタは子を全スキップ。
    #[serde(default = "default_prune_threshold")]
    pub prune_threshold: f64,
    /// 子分子の R 基 torsion 局所最適化の最大反復。
    #[serde(default = "default_child_local_iters")]
    pub local_iters: usize,
    /// 子配置に使う seed の保持ポーズ数（RMSD クラスタ済み上位 N）。1=最良のみ（従来）、>1 で各子を
    /// 複数 seed ポーズへ配置し最良を採用＝剛体コア固定の拘束劣化を緩和（子コストは N 倍）。
    #[serde(default = "default_seed_poses")]
    pub seed_poses: usize,
}

impl Default for ScreenOpts {
    fn default() -> Self {
        ScreenOpts {
            prune_threshold: default_prune_threshold(),
            local_iters: default_child_local_iters(),
            seed_poses: default_seed_poses(),
        }
    }
}

fn default_prune_threshold() -> f64 {
    // 好ましい結合が無い（目的関数が非負）クラスタを棄却。標的に応じ調整可。
    0.0
}
fn default_child_local_iters() -> usize {
    120
}
fn default_seed_poses() -> usize {
    1
}

#[derive(Debug, Clone, Deserialize)]
pub struct ReceptorConfig {
    pub pdbqt: String,
}

/// 探索ボックス。
#[derive(Debug, Clone, Deserialize)]
pub struct BoxConfig {
    pub center: [f64; 3],
    pub size: [f64; 3],
}

/// **最終候補の選び方**（どの時点のエネルギーで順位を決めるか）。
///
/// polish（代表ポーズの厳密 f64 精密化）は座標を動かすので、順位を polish の**後**に
/// 付け直すか、polish の**前**（探索時）のキーを保つかで選ばれるポーズが変わる。
///
/// - `Vina`（**既定**）: 探索時のキーを保ち、polish は座標の精密化だけに使う。
///   AutoDock Vina はこの規約である（`poses.sort()` は再スコアの**前**の `e` で行い、
///   その後に `poses[i].e` を入れ替えても再ソートしない）。
/// - `Polish`: polish 後の厳密エネルギーで順位を付け直す。Vina スコア関数の大域極小に
///   忠実になるが、**深い誤極小も忠実に選ぶ**。
///
/// Astex 85 複合体での実測（`vina --score_only` で全モードを再採点し、厳密 argmax が
/// 自前の 1 位と食い違う割合）: ist-dock（`Polish` 相当）1.2% (1/84)、AutoDock Vina
/// 10.6% (9/85)、GWOvina 17.6% (15/85)。ist-dock だけが厳密 argmax に張り付いており、
/// 争点となった複合体では Vina/GWOvina も同一ポーズを生成しながら 2〜6 位に置いていた。
/// 新しい手法を足すときは **(1)** ここにバリアントを 1 つ、**(2)** `ist_dock::search::PoseFeatures`
/// に足りない特徴量があればそれを、**(3)** `Ranking::keys` に式を書く——の 3 箇所で済む。
/// エネルギー以外の観点（クラスタの大きさ、寄与した run 数など）も同じ枠で扱える。
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Ranking {
    /// **既定**。polish 後の厳密エネルギーで順位を付け直す。`rank_key` はこの選択のときだけ効く。
    ///
    /// run 間マージ（`cluster_rmsd`）は **polish 前**の探索面座標で行い、生き残った
    /// `polish_modes` 件だけを polish する。polish 回数が上限で抑えられるので安い。
    ///
    /// 既定の根拠（tpe、対称性考慮 RMSD、top-1、McNemar 両側。対 `Vina`）:
    /// - Astex 85 標的 × 3 seed = 255 run: 74.9% (191/255) 対 72.5% (185/255)、−6 run、p=0.180
    /// - HOLOGAP tier F = 3,249 run: 22.3% (724/3249) 対 21.7% (706/3249)、−18 run、p=0.151
    ///
    /// どちらも `Polish` が上だが**有意ではない**。向きが 2 セットで一致しているため既定に
    /// 据えているだけで、決着には seed を増やす必要がある。
    #[default]
    Polish,
    /// **AutoDock Vina の規約**。`Polish` との違いは**段の順序**で、順位キーだけでなく
    /// 「どの座標を畳み込むか」も Vina に合わせる。
    ///
    /// Vina は MC で受理したポーズを**保持する直前に** `authentic_v`（cap 無し）で
    /// 最適化し、その座標に対して重複排除（`min_rmsd`）と並べ替え（`poses.sort()` を
    /// `e = all_grids + inter_pairs + intra_pairs + lig_intra` で）を行う。
    /// つまり Vina の畳み込みと順位は**どちらも cap 無し最適化後の座標**で決まる。
    ///
    /// そこでこの選択では候補すべてを先に polish し、**polish 後の座標で畳み込む**。
    /// 順位キーは polish 後の厳密 `inter + intra`（Vina の sort キーと同じ組み合わせ）で、
    /// `rank_key` は見ない（Vina の規約が inter+intra 固定だから）。
    ///
    /// **計算コスト**: polish 回数が `polish_modes` 件から `n_runs × n_pool_modes` 件に増える。
    /// tpe（1×40）は全体で +6.4%（HOLOGAP tier F で 3.285 → 3.496 CPUh）。
    /// drift（60×20）は polish 回数が 60 倍になるため未測定。
    Vina,
}

/// **最終順位**（出力モードの並べ替え）に使うエネルギー。`search.rs` の polish 後の
/// 順位キーだけを切り替える。run 内プールの保持キーは変えない（そちらは `rank_by_objective`）。
///
/// AutoDock Vina は `poses.sort()` を `e = all_grids + inter_pairs + intra_pairs + lig_intra`
/// （= 分子間 + 分子内、ねじれ補正なし）で行うので、`inter_intra` がそれに対応する。
/// 既定の `inter` は Vina が `REMARK VINA RESULT` に印字する affinity の基準に揃えたもの。
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum RankKey {
    /// **既定**。分子間項のみ（厳密 f64）。
    #[default]
    Inter,
    /// 分子間 + 分子内（厳密 f64、cap 無し）。AutoDock Vina の `poses.sort()` と同じ組み合わせ。
    #[serde(alias = "inter+intra", alias = "interintra", alias = "total")]
    InterIntra,
    /// polish の全目的関数（分子間 + 箱の罰則 + 水 + 分子内 + ねじれ）。
    Objective,
}

/// 探索の分子間評価バックエンド。`direct`=直接原子間（SIMD）/ `grid`=Vina グリッド補間。
/// 既定は `grid`（受容体を前計算グリッドで補間＝auto ステップ予算でも高速・省メモリ、推奨）。
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum Scoring {
    Direct,
    #[default]
    Grid,
}

/// 探索モード。`tpe`=共有観測 TPE（既定）/ `drift`=ドリフト鎖 ILS（旧称 `standard`）/
/// `vina`=Vina 忠実 MC。**局所探索スキップはモードではなく [`SkipLocal`]（`skip_local`）が持つ。**
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum SearchMode {
    /// **既定モード**（TPE, Tree-structured Parzen Estimator）。共有観測プールの逐次 Parzen サンプリング。
    #[default]
    Tpe,
    /// ドリフト鎖 ILS（軽い per-run の best-of-N）。旧称 `standard`（後方互換で受理）。
    #[serde(alias = "standard")]
    Drift,
    /// Vina 忠実 MC（各ステップ Vina の per-step 局所探索上限・Vina の変異/温度）。
    Vina,
}

/// **局所探索スキップの方式**（`[run] skip_local`）。探索モードとは独立に選ぶ。
///
/// 判定規則はどの方式も同じで、候補点の勾配が近傍の既知斜面と同じ向き（cos > `skip_cos`）なら
/// 同一 basin へ向かうと見て、その候補に紐づく局所最適化をやめる。方式が違うのは**適用範囲**と
/// **やめる仕事の量**である。
///
/// - `Qvina2`: QuickVina2 由来。**全リガンド**に適用する。MC 系（`drift`/`vina` 基盤）では
///   そのステップの局所最適化 1 回を省き、ステップは棄却扱いになる。
/// - `TpeRigid`: `Qvina2` を**剛直なリガンドに限って**適用する（自由 torsion 数 < `tpe_skip_torsdof`）。
///   **`tpe` 専用**。`tpe` では 1 候補に初期の局所最適化と追加探索（`tpe_local_chain` 歩）が紐づくので、
///   省かれる仕事は MC より大きく、モデルへの観測記録も落ちる（以後の提案分布が変わる）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SkipLocal {
    /// スキップしない。
    #[default]
    Off,
    /// QuickVina2 由来のスキップを全リガンドに適用する。
    Qvina2,
    /// `Qvina2` を剛直なリガンドに限って適用する。`tpe` 専用。
    TpeRigid,
}

impl<'de> Deserialize<'de> for SkipLocal {
    /// `false`（真偽値）と文字列 `"off"` / `"qvina2"` / `"tpe_rigid"` を受理する。
    /// `true` はどの方式を指すか決まらないので拒否し、方式名を書くよう促す。
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Bool(bool),
            Str(String),
        }
        match Raw::deserialize(d)? {
            Raw::Bool(false) => Ok(SkipLocal::Off),
            Raw::Bool(true) => Err(D::Error::custom(
                "skip_local = true is ambiguous: write \"qvina2\" (all ligands) or \"tpe_rigid\" (rigid only, tpe)",
            )),
            Raw::Str(v) => match v.to_ascii_lowercase().as_str() {
                "off" | "false" | "none" => Ok(SkipLocal::Off),
                "qvina2" => Ok(SkipLocal::Qvina2),
                "tpe_rigid" | "tperigid" => Ok(SkipLocal::TpeRigid),
                other => Err(D::Error::custom(format!(
                    "unknown skip_local '{other}' (false|\"qvina2\"|\"tpe_rigid\")"
                ))),
            },
        }
    }
}

impl SearchMode {
    /// モードごとの `skip_local` 既定。
    pub fn default_skip_local(self) -> SkipLocal {
        match self {
            SearchMode::Tpe => SkipLocal::TpeRigid,
            _ => SkipLocal::Off,
        }
    }
}

/// 実行パラメータ（既定値あり）。
///
/// **未知のキーは拒否する**（`deny_unknown_fields`）。黙って無視すると、廃止済みの
/// キーや綴り間違いを書いた設定ファイルが既定値のまま走ってしまい、測定では
/// 「条件名だけが付いた既定条件」を本物の条件として記録してしまう。設定の
/// 取り違えはエラーで止めるほうが安全なので、読めないキーがあれば起動時に失敗させる。
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunOpts {
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// 独立 run 数（探索の網羅性）。**未指定なら探索モード別の既定**（`resolve_n_runs`）:
    /// tpe=1（周辺探索で restart を代替）、vina=8（exhaustiveness 相当）、drift=60
    /// （軽い per-run を best-of-N）。明示指定すればモードに依らずその値を使う。
    #[serde(default)]
    pub n_runs: Option<usize>,
    #[serde(default = "default_n_steps")]
    pub n_steps: usize,
    /// 探索の分子間評価方式（既定: grid）。
    #[serde(default)]
    pub scoring: Scoring,
    /// グリッド探索（scoring="grid"）のボックス余白（Å, 既定 2.0）。探索中に原子が箱外へはみ出しても
    /// 正しいグリッド値を引ける緩衝。小さいほど構築が速く省メモリだが、境界近傍のボーダーライン標的が
    /// 退行しうる（実測: 0 で一部標的が退行、2 で全標的中立）。環境変数 `IST_GRID_MARGIN` で更に上書き可。
    #[serde(default = "default_grid_margin")]
    pub grid_margin: f64,
    /// グリッド構築のガウス項に 64 KiB の近似表を使う。既定は直接計算。
    #[serde(default)]
    pub grid_lut: bool,
    /// 探索モード（**既定: tpe**）。`drift`=drift 鎖 ILS、`vina`=Vina 忠実 MC。
    /// 局所探索のスキップは探索モードから独立した `skip_local` で指定する。
    #[serde(default)]
    pub search: SearchMode,
    /// **局所探索スキップの勾配方向一致閾値**（cos, 既定 0.90）。全探索モード共通。
    /// 提案（または変異試行点）の勾配が近傍の既知斜面と同じ向き（cos > この値）なら
    /// 同一 basin へ向かうと判断して局所最適化を省く。高いほど保守的（スキップが少ない）。
    /// CLI `--skip-cos` で上書き可。
    #[serde(default = "default_skip_cos")]
    pub skip_cos: f64,
    /// **局所探索スキップの方式**（`false` / `"qvina2"` / `"tpe_rigid"`）。未指定なら
    /// モード別の既定（`tpe`=`"tpe_rigid"`、`drift`/`vina`=`false`）。CLI `--skip-local` で上書き可。
    #[serde(default)]
    pub skip_local: Option<SkipLocal>,
    /// 探索中の正エネルギー上限（Vina hunt_cap, 既定 10.0）。激突の暴走を抑える。大きい値（例 1e9）で無効化。
    #[serde(default = "default_hunt_cap")]
    pub hunt_cap: f64,
    /// 分子内エネルギーで 1-4 ペア（結合グラフ距離 3）に掛ける係数。**既定 0.0 ＝ AutoDock Vina 互換**
    /// （Vina は 1-4 を数えない）。1.0 で分子間と同じ重みで数える。
    ///
    /// 1-4 距離は結合長・結合角とねじれ角でほぼ決まるので、**1-4 の立体反発は実質的に粗いねじれ
    /// ポテンシャルとして働く。** Vina にはねじれポテンシャルが無いため、ここで補えるようにしてある。
    /// **値は未検証である**（段 89 時点。既定 0.0 以外で測った結果はまだ無い）。
    #[serde(default)]
    pub intra_14_scale: f64,
    /// 1-5 ペアに掛ける係数。**既定 1.0 ＝ AutoDock Vina と同じ。**
    ///
    /// **段 105**: 1-5 距離は結合長・結合角とねじれ角 1〜2 本でほぼ決まるのに、Vina の表面距離
    /// は炭素・窒素の半径を 1.8〜1.9 Å と置くので半径の和が 3.4〜3.8 Å になる。1-5 ペアが
    /// syn 寄りに来ると r が 2.2〜3.2 Å まで下がって反発が立ち、**結晶リガンドそのものが
    /// 最大 +2.08 kcal/mol の反発を受ける**（その中央 88% が 1-5 由来）。
    /// 立体衝突ではなく結合でつながった原子の必然的な近さなので、0.0 で外せるようにした。
    /// **ただし 1-5 の反発は粗いねじれポテンシャルとしても働いている可能性がある。**
    #[serde(default = "default_one")]
    pub intra_15_scale: f64,
    /// 金属（XS 型 `MetalD`）が**水素結合の受容原子（N/O）と対になるとき**に使う実効半径（Å）。
    /// **既定 1.2 ＝ AutoDock Vina と同じ**（`XsType::MetalD.radius()` と同値）。
    ///
    /// **段 110**: Vina の反発は `0.840245·d²` で上限なく伸びるのに、水素結合項は `d ≤ −0.7` で
    /// `−0.587439` に飽和する。そのため**表面距離が −0.836 Å より短い接触は、水素結合が
    /// 可能であっても必ず正味で罰則になる。** 亜鉛配位はこの領域にあり（Zn 1.2 ＋ N 1.8 = 3.0 に
    /// 対して実距離の中央 1.93 Å → d = −1.07）、結晶ポーズが +0.375 kcal/mol 罰せられる。
    /// 炭酸脱水酵素 II の結晶ポーズでは 85.9% のリガンドがこれで損をしている。
    ///
    /// 配位しない相手（炭素など）には 1.2 のまま適用されるので、立体の床は保たれる。
    ///
    /// **この値が触るのは受容原子の 4 欄だけ**（`MetalRadii::acceptors_only`）。段 124 で
    /// 構造体が 14 欄に増えたが、供与体のみ窒素・硫黄・フッ素・炭素・リンの欄には
    /// **波及させていない**。段 112 の実測（0.4 で 22.8% → 27.8%）は今も
    /// `--metal-coord-radius 0.4` だけで再現できる。打ち消しの無い欄を動かすには
    /// `metal_radii` で欄を名指しする必要がある。
    ///
    /// **段 112 で実測した。** 交差ドッキングの炭酸脱水酵素 II 439 リガンドで、
    /// 0.4 のとき成功率 22.8% → 27.8%（+5.0 ポイント）、上位 1 位の対称補正 RMSD の中央が
    /// 4.026 → 3.329 Å、35 勝 13 敗。推奨値は `ist_core::scoring::RECOMMENDED_METAL_COORD_RADIUS`。
    ///
    /// **連続的に調整するパラメータではない。** 0.0〜0.6 は台地で成績がほぼ変わらない。
    /// 支配している量は「配位距離での反発が消えるか」だけで、報酬の深さは効かない
    /// （段 112.2 の対照で確定）。詳細は `ist_core::scoring::DEFAULT_METAL_COORD_RADIUS`。
    ///
    /// **既定は Vina の 1.2 のまま変えていない** — 標本外（別の金属標的）での確認が
    /// 済んでいないため。段 110.5 で立てた「0.97 以下」という値の根拠は実測で否定された。
    #[serde(default = "default_metal_coord_radius")]
    pub metal_coord_radius: f64,
    /// **対照実験用**。金属が関わるペアの水素結合項を有効にするか。
    /// **既定 true ＝ AutoDock Vina と同じ。**
    ///
    /// 段 112c: 金属の実効半径を下げると反発と水素結合が**同時に**動くので、どちらが
    /// 効いたのか分からない。これは水素結合だけを外して反発を残す切り分けである。
    /// 機能案ではないので、常用する設定ではない。
    #[serde(default = "default_true")]
    pub metal_hbond: bool,
    /// 金属が関わるペアの水素結合項を、**相手の供与体／受容体の型付けに依らず**
    /// 有効にするか（段 128 の提案）。既定 false ＝ AutoDock Vina と同じ。
    ///
    /// 金属への配位は水素結合ではないので、相手が水素を持つかどうかは配位を決めない。
    /// Vina の「供与体 × 受容体」という門は金属配位に対しては誤ったモデルで、
    /// その結果、供与体のみの窒素・硫黄・フッ素では反発を打ち消すものが無く、
    /// 必要な実効半径が 0.22〜0.47 という極端な値になっていた（段 124 の表）。
    ///
    /// この旗を立てると、金属と窒素・酸素・硫黄・フッ素の組は型に依らず
    /// 水素結合項を持つ。**新しいパラメータを 1 つも増やさずに**
    /// 硫黄・フッ素・供与体のみ窒素の罰則が消える
    /// （段 128.2: 亜鉛–硫黄 +0.661 → +0.073、他の金属–フッ素 +0.411 → −0.176、
    /// 亜鉛–供与体のみ窒素 +0.853 → +0.266）。
    /// 炭素は対象外（金属が疎水性炭素を引き寄せるのを防ぐ）。
    ///
    /// 残る罰則は亜鉛–窒素だけで、そこは `metal_radii` の
    /// `zn_n = 0.70, zn_ndon = 0.70`（＝ `scoring::STAGE128_RADII`）と組で使う。
    #[serde(default)]
    pub metal_hbond_all: bool,
    /// 金属の配位時実効半径を**組ごとに**指定する（段 115・116）。
    /// 省略した欄は `metal_coord_radius` の値（既定 1.2 ＝ AutoDock Vina）になる。
    ///
    /// 段 115 の全数調査（PDB 7,786 構造・配位 24,692 件）で、受容原子を相手にする 10 組の
    /// 最適半径が 0.65〜1.15 Å にばらつき、**単一の値では足りない**と分かった。
    /// 既定で正味が罰則になるのは **Zn–N だけ**（配位距離 2.034 Å、正味 +0.196、62%）。
    ///
    /// 推奨は `ist_core::scoring::RECOMMENDED_METAL_RADII` ＝ `zn_n = 0.70` のみ。
    /// 段 124 で 5 欄（`zn_ndon` 0.22・`zn_s` 0.32・`other_s` 0.39・`other_f` 0.47 を追加）に
    /// 広げたが、段 125.10 の標本外確認で利得が再現せず（選定に使っていない 6 標的で
    /// 通算 1 勝 6 敗）、`zn_n` だけに差し戻した。広げた表は `STAGE124_RADII` に残してある。
    /// 残り 3 組を未測定のまま変えると、段 114 で実測した害（結晶ポーズの悪化）を入れる危険がある。
    #[serde(default)]
    pub metal_radii: MetalRadiiConfig,
    /// ねじれポテンシャル（A-2）全体に掛ける係数。**既定 0.0 ＝ 無効（AutoDock Vina と同じ）。**
    ///
    /// UFF（Rappé ら 1992）の一般ねじれ則のうち、**Astex 85 標的の結晶リガンドで検証を通った
    /// 2 種だけ**（sp3–sp3 と sp2–sp3）を評価する。詳細と検証の数字は
    /// `ist_dock::torsion::TorsionKind::is_crystal_validated`。
    /// 必要な情報は元素と混成だけなので PDBQT から自己完結に決まり、リガンドごとの前処理費用は 0。
    #[serde(default)]
    pub torsion_scale: f64,
    /// 1-4 ペアに**反発項だけ**を入れる係数（B-1）。**既定 0.0 ＝ 無効（AutoDock Vina と同じ）。**
    ///
    /// `intra_14_scale` とは独立。1-4 に Vina の分子内項をそのまま入れると引力も一緒に入って
    /// 折りたたみを促すが（段 90・92.1）、反発だけなら立体障害だけを表現できる。
    /// ビアリールのねじれはオルト位の立体反発で決まり、オルトの重原子どうしは 1-4 なので、
    /// 既定の Vina ではその反発が存在しない（段 95.2）。**追加パラメータは無い。**
    #[serde(default)]
    pub intra_14_repulsion_scale: f64,
    /// sp2–sp3（6 回対称）のねじれ規則を使うか。**既定 true。** 段 98.8 の案 (a) の検証用。
    #[serde(default = "default_true")]
    pub torsion_sp2_sp3: bool,
    /// ねじれ項を最終の polish（代表ポーズの精密化と順位付け）だけで使うか。**既定 false。**
    /// 大域探索中はねじれ項なしで動く。段 98.8 の案 (c)。
    #[serde(default)]
    pub torsion_polish_only: bool,
    /// 候補の保持と最終の順位を**全目的関数**（分子間＋箱の罰則＋水＋分子内＋ねじれ）で付けるか。
    /// **既定 false**: 従来どおり候補保持は分子間＋箱の罰則＋水、最終順位は Vina の分子間だけ。
    /// 段 101 で既存出力の並べ替えにより +15 / +9 の兆候が出たので、エンジンで確かめるための設定。
    #[serde(default)]
    pub rank_by_objective: bool,
    /// **最終候補の選び方**（`vina` 既定 = 探索時キーを保つ / `polish` = polish 後に付け直す）。
    /// [`Ranking`] を参照。`rank_key` は「どのエネルギー項を使うか」、こちらは
    /// 「どの時点の値を使うか」を決める。`vina` では polish 前のキー（探索時 `inter`）が
    /// 使われるので `rank_key` は効かない。
    #[serde(default)]
    pub ranking: Ranking,
    /// **最終順位**のキー（`inter` 既定 / `inter_intra` / `objective`）。未指定なら
    /// `rank_by_objective` が true のとき `objective`、そうでなければ `inter`。
    /// 解決は [`RunOpts::resolve_rank_key`]。run 内プールの保持キーには影響しない。
    #[serde(default)]
    pub rank_key: Option<RankKey>,
    /// 焼きなまし温度の初期値（高温で誤基脱出）。
    #[serde(default = "default_temp_init")]
    pub temp_init: f64,
    /// 焼きなまし温度の終値（低温で収束）。
    #[serde(default = "default_temp_final")]
    pub temp_final: f64,
    /// **1 回の局所最適化（BFGS）の反復上限。`tpe` と `drift` の両方で効く**。
    /// `tpe`: 提案ごとの初期局所最適化と周辺探索の各歩、つまり tpe の全局所最適化が
    /// これを使う（`TpeParams::local_iters` は 0 のままなので常にこの値に落ちる）。
    /// `drift`: ILS 鎖の各ステップ（浅く保ち、鎖を基底間でドリフトさせ広く探索）。
    /// `vina`: **使わない**（AutoDock Vina 忠実の per-step 上限 `(25 + 可動原子数)/3`）。
    /// tpe では計算量をもっとも大きく動かす設定である（1g9v・seed 42 の実測で
    /// 35 → 20 にすると評価回数が 250,981 → 115,890 回＝ −53.8%）。
    #[serde(default = "default_chain_iters")]
    pub chain_iters: usize,
    /// 代表ポーズの最終精密化反復（厳密 f64 で厚く）。
    #[serde(default = "default_polish_iters")]
    pub polish_iters: usize,
    /// **run 間のマージと最終出力**のポーズ RMSD クラスタリング閾値（Å）。
    #[serde(default = "default_cluster_rmsd")]
    pub cluster_rmsd: f64,
    /// **run 内のプール**でポーズを区別する RMSD 閾値（Å）。AutoDock Vina の `min_rmsd` に対応。
    #[serde(default = "default_min_rmsd")]
    pub min_rmsd: f64,
    /// **最終出力**する最大モード数。精密化後の再クラスタの上限で、ここだけに効く。
    /// AutoDock Vina の `--num_modes` に対応し、既定も同じ 9。
    /// 旧名 `n_modes` は alias として受け付けるが、意味は**出力数だけ**に変わった
    /// （以前は `max(polish_modes, n_modes)` で run 内プールとマージ段の上限も兼ねていた）。
    #[serde(default = "default_n_output_modes", alias = "n_modes")]
    pub n_output_modes: usize,
    /// **run 内のプール**に保持する最大ポーズ数（`cluster_insert` の上限）。
    /// AutoDock Vina の `num_saved_mins`（= `n_poses`）に対応する枠。ただし **Vina の CLI 既定は 9**
    /// （`n_poses` に `num_modes`=9 が渡る）なので、既定 20 は **Vina より広い**保持を意図的に選んでいる。
    #[serde(default = "default_n_pool_modes")]
    pub n_pool_modes: usize,
    /// **run 間のマージ**で残す代表モード数（= 厳密 f64 で精密化する件数）。`n_output_modes` とは独立。
    #[serde(default = "default_polish_modes")]
    pub polish_modes: usize,
    /// 早期停止 patience（新規モードも改善も無いステップ数の上限）。0 で無効。収束した易標的を短縮。
    #[serde(default = "default_early_stop_patience")]
    pub early_stop_patience: usize,
    /// TPE モード専用: EI 候補数（`TpeParams.ei_candidates`）の上書き。未指定なら既定 25。
    #[serde(default)]
    pub tpe_ei_candidates: Option<usize>,
    /// TPE モード専用: warmup 比率（`TpeParams.startup_ratio`, warmup = n_steps×この値, 0.0–1.0）の上書き。
    /// 未指定なら既定 0.05。
    #[serde(default)]
    pub tpe_startup_ratio: Option<f64>,
    /// TPE モード専用: auto n_steps の係数（`TpeParams.step_ratio`, auto_n_steps_vina×この値, **大きいほど深い**）の上書き。
    /// 未指定なら既定 0.1。n_steps を明示指定した場合は不使用。
    #[serde(default)]
    pub tpe_step_ratio: Option<f64>,
    /// TPE モード専用: lower（良群）サイズ上限（`TpeParams.lower_cap`）の上書き。未指定なら既定 10。
    #[serde(default)]
    pub tpe_lower_cap: Option<usize>,
    /// TPE モード専用: greater（悪群）カーネル上限（`TpeParams.greater_cap`）の上書き。未指定なら既定 10。
    #[serde(default)]
    pub tpe_greater_cap: Option<usize>,
    /// TPE モード専用: モデル再構築回数（`TpeParams.density_reuse`）の上書き。未指定なら既定 6。
    #[serde(default)]
    pub tpe_density_reuse: Option<usize>,
    /// TPE 共有観測モード（`TpeParams.shared`, **既定 true**）。総予算を単一の共有観測プールで逐次探索する
    /// （独立 n_runs の冗長を排し前回結果を再利用・warmup 1 回）。**false で従来の独立 n_runs**（`results.202607100834`
    /// とビット一致）へ戻す。未指定なら既定 true。
    #[serde(default)]
    pub tpe_shared: Option<bool>,
    /// TPE 共有モードのリアンカー周期（提案数, `TpeParams.reanchor_period`）。0=周期リアンカーなし（単一アンカー,
    /// 推奨）。>0 で N 提案ごとに探索的 restart。未指定なら 0。
    #[serde(default)]
    pub tpe_reanchor_period: Option<usize>,
    /// TPE 共有モードの未踏域カバレッジ重み（`TpeParams.coverage_weight`, 0.0=無効）。未指定なら 0.0。
    #[serde(default)]
    pub tpe_coverage_weight: Option<f64>,
    /// TPE 共有モードの局所チェーン歩数（`TpeParams.local_chain`, K）。0=OFF（既定・現行とビット一致）。>0 で
    /// competitive 提案を Drift MC で K 歩精密化＝MC の持続滞在を移植。未指定なら 0。
    #[serde(default)]
    pub tpe_local_chain: Option<usize>,
    /// 局所チェーンのゲート幅（`TpeParams.local_chain_margin`, kcal）。skip 有効リガンドに適用。未指定なら 2.0。
    #[serde(default)]
    pub tpe_local_chain_margin: Option<f64>,
    /// skip 無効リガンド用の局所チェーンゲート幅（`TpeParams.nonskip_local_chain_margin`）。0.0=分離無効（既定・
    /// 全リガンド `tpe_local_chain_margin`＝ビット不変）。>0.0 で `!skip_active` のリガンドのみこの広い margin へ切替＝
    /// 柔軟リガンドの精度回収。未指定なら 0.0。
    #[serde(default)]
    pub tpe_nonskip_local_chain_margin: Option<f64>,
    /// 局所チェーンの変異幅スケール（`TpeParams.local_chain_scale`）。1.0=Drift 幅（既定）、<1.0 で縮小し
    /// basin-hop（歩き去り）を抑制。未指定なら 1.0。
    #[serde(default)]
    pub tpe_local_chain_scale: Option<f64>,
    /// 局所探索スキップの TORSDOF ゲート閾値（`TpeParams.skip_torsdof`）。`skip_local = "tpe_rigid"` の
    /// ときだけ効く。`free_torsions.len() < これ` のリガンドのみスキップし、
    /// それ以上の自由度では無効化する。0=ゲート無し（＝`"qvina2"` と同じ適用範囲）。未指定なら 7。
    #[serde(default)]
    pub tpe_skip_torsdof: Option<usize>,
    /// TORSDOF 条件付き局所チェーン抑制の閾値（`TpeParams.rigid_torsdof`）。`free_torsions.len() < これ` の
    /// 剛直リガンドで局所チェーンを `tpe_rigid_local_chain` に切替える。0=OFF（既定・現行とビット一致）。剛直
    /// デコイの過小スコア化（EF1% 低下）対策の opt-in。未指定なら 0。
    #[serde(default)]
    pub tpe_rigid_torsdof: Option<usize>,
    /// 剛直リガンドで用いる局所チェーン歩数 K（`TpeParams.rigid_local_chain`）。通常 `tpe_local_chain` より小、
    /// 0 で剛直はチェーン無効。`tpe_rigid_torsdof=0` なら不使用。未指定なら 0。
    #[serde(default)]
    pub tpe_rigid_local_chain: Option<usize>,
    /// n_steps 縮小の最小係数（`TpeParams.rigid_step_scale`, 最剛直に適用）。1.0=OFF（既定・ビット一致）。未指定なら 1.0。
    #[serde(default)]
    pub tpe_rigid_step_scale: Option<f64>,
    /// n_steps 縮小の段階ランプ勾配（`TpeParams.rigid_step_per_tors`）。T≥rigid_torsdof で 1.0 へ線形復帰させ低〜中
    /// 自由度も緩やかに削る。0.0 で従来の2段。未指定なら 0.0。
    #[serde(default)]
    pub tpe_rigid_step_per_tors: Option<f64>,
    /// n_steps 縮小時の下限（`TpeParams.rigid_step_floor`, warmup 確保）。未指定なら 200。
    #[serde(default)]
    pub tpe_rigid_step_floor: Option<usize>,
}

impl Default for RunOpts {
    fn default() -> Self {
        RunOpts {
            seed: default_seed(),
            n_runs: None,
            n_steps: default_n_steps(),
            scoring: Scoring::default(),
            grid_margin: default_grid_margin(),
            grid_lut: false,
            search: SearchMode::default(),
            skip_cos: default_skip_cos(),
            skip_local: None,
            hunt_cap: default_hunt_cap(),
            intra_14_scale: 0.0,
            intra_15_scale: 1.0,
            metal_coord_radius: ist_core::scoring::DEFAULT_METAL_COORD_RADIUS,
            metal_hbond: true,
            metal_hbond_all: false,
            metal_radii: MetalRadiiConfig::default(),
            torsion_scale: 0.0,
            intra_14_repulsion_scale: 0.0,
            torsion_sp2_sp3: true,
            torsion_polish_only: false,
            rank_by_objective: false,
            ranking: Ranking::default(),
            rank_key: None,
            temp_init: default_temp_init(),
            temp_final: default_temp_final(),
            chain_iters: default_chain_iters(),
            polish_iters: default_polish_iters(),
            cluster_rmsd: default_cluster_rmsd(),
            min_rmsd: default_min_rmsd(),
            n_output_modes: default_n_output_modes(),
            n_pool_modes: default_n_pool_modes(),
            polish_modes: default_polish_modes(),
            early_stop_patience: default_early_stop_patience(),
            tpe_ei_candidates: None,
            tpe_startup_ratio: None,
            tpe_step_ratio: None,
            tpe_lower_cap: None,
            tpe_greater_cap: None,
            tpe_density_reuse: None,
            tpe_shared: None,
            tpe_reanchor_period: None,
            tpe_coverage_weight: None,
            tpe_local_chain: None,
            tpe_local_chain_margin: None,
            tpe_local_chain_scale: None,
            tpe_nonskip_local_chain_margin: None,
            tpe_skip_torsdof: None,
            tpe_rigid_torsdof: None,
            tpe_rigid_local_chain: None,
            tpe_rigid_step_scale: None,
            tpe_rigid_step_per_tors: None,
            tpe_rigid_step_floor: None,
        }
    }
}

fn default_temp_init() -> f64 {
    1.0
}
fn default_temp_final() -> f64 {
    // 既定は固定温度（init==final）。焼きなましは temp_init>temp_final を明示指定したとき有効。
    1.0
}
fn default_chain_iters() -> usize {
    // 浅い per-step BFGS で鎖を基底間にドリフトさせ広く探索する（Vina 流）。単独の浅化は収束を損ねる
    // ため、多 step（auto_n_steps 増）と最終深 polish（polish_iters/polish_modes）とセットで用いる。
    // 直線探索の warm-start(alpha) と併せて 35 を既定とする（Astex でエネルギー中立・RMSD 中立を保ちつつ
    // 高速化。warm-start 単独＋ci=30 の成功率 −2〜3pt を ci=35 が相殺、docs/results.202607062203）。
    35
}
fn default_polish_iters() -> usize {
    // grid 整合探索後、代表は既にほぼ最適。深い exact polish は精度をほぼ変えず高コストのため浅く。
    20
}
fn default_cluster_rmsd() -> f64 {
    2.0
}
fn default_min_rmsd() -> f64 {
    // AutoDock Vina の min_rmsd と同じ既定。run 内のプールは run 間のマージより細かく刻む。
    1.0
}
fn default_n_output_modes() -> usize {
    // AutoDock Vina の --num_modes と同じ既定。
    9
}
fn default_n_pool_modes() -> usize {
    // 2026-11-27 に 9 から 20 へ変更。**根拠は実測であって Vina 追従ではない。**
    // AutoDock Vina の CLI 既定は run 内プールも 9（num_saved_mins = n_poses = num_modes）なので、
    // 20 は Vina より広い保持を意図的に選んでいる。
    // HOLOGAP tier F 3249 run の実測（tpe）: sampling が 34.3% (1114/3249) →
    // 37.8% (1228/3249)（+114 run, p=2.8e-33）、top-1 は不変（不一致 1 対 1, p=1）、CPU +0.6%。
    // 探索の評価回数は 1.0006 倍で不変なので増分は保持処理のみ。
    // min_rmsd を Vina と同じ 1.0 にした（8902dfa）ことで 9 枠では近接ポーズに埋まるようになり、
    // 枠を広げないと多様性が落ちる（枠 9 のままでは出力 N が 7.78 → 4.36 に縮んだ）。
    20
}
fn default_polish_modes() -> usize {
    // 2026-11-27 に 9 から 20 へ変更。**根拠は実測。** AutoDock Vina の run 間マージ上限も
    // CLI 既定では 9（parallel_mc.cpp が merge_output_containers(..., mc.num_saved_mins) を呼ぶ）
    // なので、これも Vina より広い。
    // drift（n_runs=60）の実測: sampling が 42.9% (1394/3249) → 43.6% (1418/3249)
    // （+24 run, p=0.0027）、CPU +0.4%。出力枠 9 を埋める run が 61% (1985/3249) →
    // 98% (3184/3249) に増える。n_runs=1 の tpe ではマージ段への供給が 1 プール分しかなく
    // 2.0 Å クラスタで 9 件前後で尽きるため効果は +2 run (p=0.79) に留まるが、害も無い。
    20
}
fn default_hunt_cap() -> f64 {
    10.0
}
fn default_skip_cos() -> f64 {
    0.90
}
fn default_early_stop_patience() -> usize {
    // 既定 OFF。収束ベースの早期停止はドリフト鎖のハード標的を退行させうるため opt-in に留める。
    0
}

fn default_seed() -> u64 {
    42
}
/// vina-mode（`SearchMode::Vina`）の未指定時 n_runs 既定。AutoDock Vina の exhaustiveness に対応し、
/// per-run が重いので Vina 既定の 8 に合わせる（`n_runs=60` のままだと Vina の 7.5 倍遅い）。
const DEFAULT_N_RUNS_VINA: usize = 8;
/// tpe-mode（`SearchMode::Tpe`）の既定 n_runs。**統一プリセット（dock/screen 共通）は低予算 n_runs=1**（局所チェーン
/// が restart を代替）。標準 Astex85×10seed で Vina exh=8 に肉薄（68.8% vs 70.8%）を eval 20×・wall ~9× 軽く達成
/// （`docs/results.202607151422`）。より高精度が要るときは config で n_runs を上げる。
const DEFAULT_N_RUNS_TPE: usize = 1;
/// vina/tpe 以外（drift/qvina2）の未指定時 n_runs 既定。軽い per-run を best-of-N で回して精度を出す
/// 水準（benzamidine 検証で複数シードが安定して RMSD<2Å）。
const DEFAULT_N_RUNS_OTHER: usize = 60;

/// 探索モード別の n_runs 既定（config で未指定のとき使う）。
pub fn default_n_runs_for(mode: SearchMode) -> usize {
    match mode {
        // vina は exhaustiveness=8（少数・高コスト run）。
        SearchMode::Vina => DEFAULT_N_RUNS_VINA,
        SearchMode::Tpe => DEFAULT_N_RUNS_TPE,
        // drift は軽い per-run の best-of-60。
        SearchMode::Drift => DEFAULT_N_RUNS_OTHER,
    }
}

impl RunOpts {
    /// 実効 n_runs を解決する。config で明示されていればその値、未指定ならモード別既定
    /// （[`default_n_runs_for`]）。`mode` は CLI `--search` 上書き後の実効モードを渡すこと。
    pub fn resolve_n_runs(&self, mode: SearchMode) -> usize {
        self.n_runs.unwrap_or_else(|| default_n_runs_for(mode))
    }

    /// 実効の**最終順位キー**を解決する。`rank_key` の明示値が最優先。未指定なら
    /// 旧設定 `rank_by_objective` を尊重し（true なら `objective`）、どちらも無ければ `inter`。
    /// 実効の**局所探索スキップ方式**を解決する。`skip_local` の明示値 > モード別の既定。
    pub fn resolve_skip_local(&self, mode: SearchMode) -> SkipLocal {
        self.skip_local.unwrap_or_else(|| mode.default_skip_local())
    }

    pub fn resolve_rank_key(&self) -> RankKey {
        match self.rank_key {
            Some(k) => k,
            None if self.rank_by_objective => RankKey::Objective,
            None => RankKey::Inter,
        }
    }
}
fn default_n_steps() -> usize {
    // 0 = 可動原子数から自動スケール（Vina 流。search::auto_n_steps）。
    0
}
fn default_grid_margin() -> f64 {
    // グリッド探索ボックスの余白（Å）。全標的で RMSD<2Å 中立を保つ安全側（docs/results.202607071919）。
    2.0
}

/// **モード別の既定値の表**。`[run]` のキー名 → TOML 値（リテラル文字列）。
///
/// ここに書いたキーは、設定ファイルで**明示されていない場合だけ**モード別の値になる。
/// 明示された値は常に優先される。全モード共通の既定は各フィールドの `default_*` 関数で、
/// この表に無いキーはそちらが効く。
///
/// **仕組みは `[run]` の全パラメータに使える**（キー名を足すだけ。フィールドごとの
/// 分岐は不要）。注入は TOML の生ドキュメント段で行うので、型は serde が解釈する。
///
/// 現在の設定:
/// - `n_runs`: tpe=1（周辺探索で restart を代替）/ vina=8（Vina の
///   exhaustiveness と同予算）/ drift=60（軽い run の best-of-N）。
///   `RunOpts::resolve_n_runs` と同じ値を返す（`mode_defaults_agree_with_resolve_n_runs`
///   で検査する）。
/// - `n_pool_modes`: tpe=40。tpe は `n_runs`=1 なので run 内プールの広さが保持集合を
///   ほぼ決める。HOLOGAP tier F 3249 run の実測で、20→40 で sampling が
///   37.9% (1230/3249) → 39.6% (1285/3249)（+55 run, p<1e-4）、top-1 は不変
///   （累積 −4 run, 有意差なし）、CPU は +1.8%。出力枠 9 を埋める run が
///   43.0% (1398/3249) → 82.3% (2674/3249) に増える。60 まで上げると利得は
///   +9 run (p=0.064) で有意性を失うため 40 で止めた。
///   Astex 85 標的 × 3 seed でも向きは一致（sampling +2 run、255 run では有意差なし）。
pub fn mode_defaults(mode: SearchMode) -> &'static [(&'static str, &'static str)] {
    match mode {
        SearchMode::Tpe => &[("n_runs", "1"), ("n_pool_modes", "40")],
        SearchMode::Vina => &[("n_runs", "8")],
        SearchMode::Drift => &[("n_runs", "60")],
    }
}

/// `[run]` で明示されていないキーにモード別既定を注入してから解釈する。
///
/// 実効モードは `cli_search`（CLI `--search`）> `[run] search` > `SearchMode::default()`
/// の順で決まる。注入は生の TOML 値に対して行うため、[`mode_defaults`] にキー名を
/// 足すだけで全パラメータに対応できる。
pub fn parse_with_mode(
    text: &str,
    cli_search: Option<SearchMode>,
) -> Result<RunConfig, IoError> {
    let mut doc: toml::Value = toml::from_str(text)?;
    // 実効モードの決定。`[run] search` は注入前の生値から読む。
    let mode = match cli_search {
        Some(m) => m,
        None => doc
            .get("run")
            .and_then(|r| r.get("search"))
            .cloned()
            .map(|v| v.try_into::<SearchMode>())
            .transpose()?
            .unwrap_or_default(),
    };
    // `[run]` 節が無い設定ファイルもあるので、必要なら作る。
    // `run` がテーブルでない設定は注入を飛ばし、下の deserialize にエラーを出させる
    // （IoError::Config は toml::de::Error なので、ここで自前のメッセージは作れない）。
    let mut applied = Vec::new();
    if let Some(top) = doc.as_table_mut() {
        let entry = top
            .entry("run")
            .or_insert_with(|| toml::Value::Table(toml::value::Table::new()));
        if let Some(tbl) = entry.as_table_mut() {
            for (k, v) in mode_defaults(mode) {
                if tbl.contains_key(*k) {
                    continue; // 明示値が常に優先
                }
                // リテラルを TOML 値として解釈する（`x = <v>` を 1 行パースする）。
                let parsed: toml::Value =
                    toml::from_str::<toml::value::Table>(&format!("x = {v}"))?
                        .remove("x")
                        .expect("直前に入れたキー");
                tbl.insert((*k).to_string(), parsed);
                applied.push(format!("{k} = {v}"));
            }
        }
    }
    let mut cfg: RunConfig = doc.try_into()?;
    cfg.mode_defaults_applied = applied;
    cfg.effective_search = Some(mode);
    Ok(cfg)
}

/// TOML ファイルを読み込む。モード別既定は適用しない（後方互換）。
/// モード別既定を効かせるには [`load_with_mode`] を使う。
pub fn load(path: impl AsRef<Path>) -> Result<RunConfig, IoError> {
    let text = std::fs::read_to_string(path)?;
    Ok(toml::from_str(&text)?)
}

/// TOML ファイルを読み込み、`[run]` の未指定キーにモード別既定を注入する。
pub fn load_with_mode(
    path: impl AsRef<Path>,
    cli_search: Option<SearchMode>,
) -> Result<RunConfig, IoError> {
    let text = std::fs::read_to_string(path)?;
    parse_with_mode(&text, cli_search)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// run 内のプールの閾値 `min_rmsd` は、run 間のマージの `cluster_rmsd` と
    /// 独立に読み込まれる。AutoDock Vina が 2 段で別の基準を使うのに合わせている。
    #[test]
    fn min_rmsd_is_read_independently_from_cluster_rmsd() {
        let d = RunOpts::default();
        assert_eq!(d.min_rmsd, 1.0);
        assert_eq!(d.cluster_rmsd, 2.0);

        let c: RunOpts = toml::from_str("min_rmsd = 0.5").unwrap();
        assert_eq!(c.min_rmsd, 0.5);
        assert_eq!(c.cluster_rmsd, 2.0, "一方を指定しても他方は既定のまま");

        let c2: RunOpts = toml::from_str("cluster_rmsd = 3.0").unwrap();
        assert_eq!(c2.min_rmsd, 1.0);
        assert_eq!(c2.cluster_rmsd, 3.0);
    }

    #[test]
    fn parses_minimal() {
        let cfg: RunConfig = toml::from_str(
            "[box]\ncenter = [1.0, 2.0, 3.0]\nsize = [20.0, 20.0, 20.0]\n",
        )
        .unwrap();
        assert_eq!(cfg.r#box.center, [1.0, 2.0, 3.0]);
        assert_eq!(cfg.run.seed, 42); // 既定値
        assert_eq!(cfg.run.grid_margin, 2.0); // 既定 margin
        assert!(cfg.receptor.is_none());
    }

    #[test]
    fn grid_lut_is_opt_in() {
        let input = "[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n[run]\n";
        assert!(!RunOpts::default().grid_lut);
        assert!(!parse_with_mode(input, None).unwrap().run.grid_lut);
        for enabled in [true, false] {
            let cfg = parse_with_mode(&format!("{input}grid_lut = {enabled}"), None).unwrap();
            assert_eq!(cfg.run.grid_lut, enabled);
        }
        assert!(parse_with_mode(&format!("{input}grid_lut = 123"), None).is_err());
    }

    #[test]
    fn parses_grid_margin_override() {
        let cfg: RunConfig = toml::from_str(
            "[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n[run]\ngrid_margin = 1.5\n",
        )
        .unwrap();
        assert_eq!(cfg.run.grid_margin, 1.5);
    }

    #[test]
    fn parses_full() {
        let cfg: RunConfig = toml::from_str(
            "[receptor]\npdbqt = \"r.pdbqt\"\n[box]\ncenter=[0,0,0]\nsize=[18,18,18]\n[run]\nseed=7\nn_runs=5\nn_steps=10\n",
        )
        .unwrap();
        assert_eq!(cfg.run.seed, 7);
        assert_eq!(cfg.run.n_runs, Some(5));
        assert_eq!(cfg.run.resolve_n_runs(SearchMode::Drift), 5); // 明示値はモードに依らず優先
        assert_eq!(cfg.receptor.unwrap().pdbqt, "r.pdbqt");
    }

    #[test]
    fn n_runs_defaults_per_mode_when_unset() {
        // n_runs 未指定 → モード別既定（tpe=1〔統一〕, vina=8, それ以外=60）。
        let cfg: RunConfig =
            toml::from_str("[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n").unwrap();
        assert_eq!(cfg.run.n_runs, None);
        assert_eq!(cfg.run.resolve_n_runs(SearchMode::Vina), 8);
        assert_eq!(cfg.run.resolve_n_runs(SearchMode::Drift), 60);
        assert_eq!(cfg.run.resolve_n_runs(SearchMode::Tpe), 1);
        assert_eq!(SearchMode::default(), SearchMode::Tpe); // 既定モードは tpe
    }

    /// ポーズ保持 3 段の上限は別々の変数で、既定はすべて 9（従来の挙動と一致）。
    #[test]
    fn pose_retention_caps_are_three_independent_keys() {
        let cfg: RunConfig =
            toml::from_str("[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n").unwrap();
        // AutoDock Vina に合わせた既定: プール 20 / マージ 20 / 出力 9
        assert_eq!(cfg.run.n_pool_modes, 20); // run 内プール（Vina の CLI 既定 9 より広い）
        assert_eq!(cfg.run.polish_modes, 20); // run 間マージ ＝ 精密化件数
        assert_eq!(cfg.run.n_output_modes, 9); // 最終出力（Vina --num_modes）
    }

    /// 1 段だけ指定しても他の 2 段は既定のまま（互いに独立）。
    #[test]
    fn setting_one_retention_cap_leaves_the_others_at_default() {
        let cfg: RunConfig = toml::from_str(
            "[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n[run]\nn_pool_modes = 20\n",
        )
        .unwrap();
        assert_eq!(cfg.run.n_pool_modes, 20);
        assert_eq!(cfg.run.polish_modes, 20);
        assert_eq!(cfg.run.n_output_modes, 9);

        let cfg: RunConfig = toml::from_str(
            "[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n[run]\nn_output_modes = 20\n",
        )
        .unwrap();
        assert_eq!(cfg.run.n_pool_modes, 20);
        assert_eq!(cfg.run.polish_modes, 20);
        assert_eq!(cfg.run.n_output_modes, 20);
    }

    /// 最終候補の選び方は `ranking`。既定は `polish`（polish 後の厳密値で付け直す）。
    /// Astex 255 run と HOLOGAP tier F 3,249 run の実測で `vina` を上回るため（enum の注記。
    /// ただし差は有意でない）。
    #[test]
    fn ranking_defaults_to_polish() {
        let cfg: RunConfig =
            toml::from_str("[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n").unwrap();
        assert_eq!(cfg.run.ranking, Ranking::Polish, "既定は polish");
        assert_eq!(RunOpts::default().ranking, Ranking::Polish);
    }

    /// `ranking` の綴りは `polish` と `vina` の 2 つだけ。**別名は持たない**
    /// （同じ設定に複数の書き方があると、どれが何を指すか追えなくなる）。
    #[test]
    fn ranking_accepts_only_two_spellings() {
        let base = "[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n[run]\nranking = ";
        for (t, want) in [("polish", Ranking::Polish), ("vina", Ranking::Vina)] {
            let cfg: RunConfig = toml::from_str(&format!("{base}\"{t}\"\n")).unwrap();
            assert_eq!(cfg.run.ranking, want, "{t}");
        }
    }

    /// 過去に使った綴りは**どれも受け付けない**。とくに `search` 系は削除した手法
    /// （探索時キーで順位を決める旧 `vina`）を指していたので、黙って今の `vina` に
    /// 読み替えると当時の設定が別の挙動で走ってしまう。
    #[test]
    fn ranking_rejects_former_aliases() {
        let base = "[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n[run]\nranking = ";
        for t in ["search", "search_time", "pre_polish", "vina_refine", "vina_exact",
                  "authentic", "refine", "post_polish", "exact", "rank_after_polish"] {
            let r: Result<RunConfig, _> = toml::from_str(&format!("{base}\"{t}\"\n"));
            assert!(r.is_err(), "'{t}' は撥ねるべき");
        }
    }

    /// モード別既定は `[run]` の未指定キーにだけ入り、明示値は常に優先される。
    #[test]
    fn mode_defaults_fill_only_unset_keys() {
        let base = "[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n";
        // tpe（既定モード）: n_runs=1 と n_pool_modes=40 が入る
        let c = parse_with_mode(base, None).unwrap();
        assert_eq!(c.effective_search, Some(SearchMode::Tpe));
        assert_eq!(c.run.n_runs, Some(1));
        assert_eq!(c.run.n_pool_modes, 40);
        assert_eq!(c.mode_defaults_applied.len(), 2);

        // drift: n_runs=60 だけ入り、n_pool_modes は全モード共通の既定 20 のまま
        let c = parse_with_mode(base, Some(SearchMode::Drift)).unwrap();
        assert_eq!(c.run.n_runs, Some(60));
        assert_eq!(c.run.n_pool_modes, 20, "drift には n_pool_modes のモード別既定が無い");

        // 明示値はモード別既定より優先される
        let c = parse_with_mode(
            &format!("{base}[run]\nn_pool_modes = 9\nn_runs = 3\n"),
            Some(SearchMode::Tpe),
        )
        .unwrap();
        assert_eq!(c.run.n_pool_modes, 9);
        assert_eq!(c.run.n_runs, Some(3));
        assert!(c.mode_defaults_applied.is_empty(), "明示されたので注入しない");
    }

    /// 実効モードは CLI > `[run] search` > 既定 の順で決まる。
    #[test]
    fn effective_mode_precedence() {
        let base = "[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n";
        let c = parse_with_mode(&format!("{base}[run]\nsearch = \"vina\"\n"), None).unwrap();
        assert_eq!(c.effective_search, Some(SearchMode::Vina));
        assert_eq!(c.run.n_runs, Some(8), "vina のモード別既定");

        // CLI が config の search に勝つ
        let c = parse_with_mode(
            &format!("{base}[run]\nsearch = \"vina\"\n"),
            Some(SearchMode::Drift),
        )
        .unwrap();
        assert_eq!(c.effective_search, Some(SearchMode::Drift));
        assert_eq!(c.run.n_runs, Some(60));
    }

    /// `[run]` 節が無い設定でもモード別既定が入る。
    #[test]
    fn mode_defaults_work_without_run_section() {
        let c = parse_with_mode("[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n",
                                Some(SearchMode::Tpe)).unwrap();
        assert_eq!(c.run.n_pool_modes, 40);
        assert_eq!(c.run.n_runs, Some(1));
    }

    /// 廃止した旧モード名は受理しない（黙って別物として走らないこと）。
    #[test]
    fn removed_search_modes_are_rejected() {
        for name in ["drift_qvina2", "qvina2"] {
            let toml = format!(
                "[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n[run]\nsearch=\"{name}\"\n"
            );
            assert!(
                parse_with_mode(&toml, None).is_err(),
                "search=\"{name}\" は拒否されるべき"
            );
        }
    }

    /// `[run]` の未知キーはエラーにする。黙って無視すると、廃止済みのキーや
    /// 綴り間違いを書いた設定が既定値のまま走り、測定では「条件名だけが付いた
    /// 既定条件」を本物の条件として記録してしまう。
    #[test]
    fn unknown_run_keys_are_rejected() {
        let head = "[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n[run]\n";
        // 廃止済みのキー・綴り間違い・存在しないキーのいずれも拒否する。
        for bad in [
            "tpe_skip_local = true",
            "tpe_skip_cos = 0.9",
            "qvina_cos = 0.9",
            "tpe_skip_dup_chain = true",
            "tpe_dedup_obs = true",
            "skip_loc = \"qvina2\"",
        ] {
            let toml = format!("{head}{bad}\n");
            let e = parse_with_mode(&toml, None)
                .expect_err(&format!("[run] の {bad} は拒否されるべき"));
            let msg = e.to_string();
            assert!(msg.contains("unknown field"), "想定外のエラー: {msg}");
        }
        // 既知のキーはそのまま通る（過剰な拒否になっていないことの確認）。
        // `n_modes` は `n_output_modes` の alias なので既知。
        for good in [
            "skip_local = \"qvina2\"",
            "skip_cos = 0.95",
            "n_runs = 4",
            "n_modes = 20",
        ] {
            let toml = format!("{head}{good}\n");
            assert!(
                parse_with_mode(&toml, None).is_ok(),
                "[run] の {good} は通るべき"
            );
        }
    }

    /// `skip_local` の既定はモード別。tpe だけ既定でスキップする。
    #[test]
    fn skip_local_defaults_per_mode() {
        let r = RunOpts::default();
        assert_eq!(r.resolve_skip_local(SearchMode::Tpe), SkipLocal::TpeRigid);
        assert_eq!(r.resolve_skip_local(SearchMode::Drift), SkipLocal::Off);
        assert_eq!(r.resolve_skip_local(SearchMode::Vina), SkipLocal::Off);
    }

    /// `skip_local` は `false` と方式名を受理し、`true`（曖昧）は拒否する。
    #[test]
    fn skip_local_parses_bool_false_and_names() {
        let base = "[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n[run]\n";
        for (v, want) in [
            ("false", SkipLocal::Off),
            ("\"off\"", SkipLocal::Off),
            ("\"qvina2\"", SkipLocal::Qvina2),
            ("\"tpe_rigid\"", SkipLocal::TpeRigid),
        ] {
            let c = parse_with_mode(&format!("{base}skip_local = {v}\n"), None).unwrap();
            assert_eq!(c.run.skip_local, Some(want), "skip_local = {v}");
        }
        assert!(parse_with_mode(&format!("{base}skip_local = true\n"), None).is_err());
        assert!(parse_with_mode(&format!("{base}skip_local = \"tpe\"\n"), None).is_err());
    }

    /// 表の n_runs と、従来からある `resolve_n_runs` が同じ値を返すこと。
    /// 二重管理になっているので、食い違えば検査で落ちる。
    #[test]
    fn mode_defaults_agree_with_resolve_n_runs() {
        for m in [SearchMode::Tpe, SearchMode::Drift, SearchMode::Vina] {
            let from_table: usize = mode_defaults(m)
                .iter()
                .find(|(k, _)| *k == "n_runs")
                .expect("全モードに n_runs の既定がある")
                .1
                .parse()
                .unwrap();
            let empty = RunOpts::default();
            assert_eq!(from_table, empty.resolve_n_runs(m), "{m:?}");
        }
    }

    /// 最終順位キーは `rank_key` で切り替わる。未指定なら旧設定 `rank_by_objective` を尊重。
    #[test]
    fn rank_key_resolves_with_legacy_fallback() {
        let base = "[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n";
        let cfg: RunConfig = toml::from_str(base).unwrap();
        assert_eq!(cfg.run.rank_key, None);
        assert_eq!(cfg.run.resolve_rank_key(), RankKey::Inter, "既定は分子間のみ");

        let cfg: RunConfig =
            toml::from_str(&format!("{base}[run]\nrank_key = \"inter_intra\"\n")).unwrap();
        assert_eq!(cfg.run.resolve_rank_key(), RankKey::InterIntra);

        // 旧設定だけを立てた場合は objective（後方互換）。
        let cfg: RunConfig =
            toml::from_str(&format!("{base}[run]\nrank_by_objective = true\n")).unwrap();
        assert_eq!(cfg.run.resolve_rank_key(), RankKey::Objective);

        // 明示した rank_key が旧設定より優先される（CLI が警告を出す）。
        let cfg: RunConfig = toml::from_str(&format!(
            "{base}[run]\nrank_by_objective = true\nrank_key = \"inter\"\n"
        ))
        .unwrap();
        assert_eq!(cfg.run.resolve_rank_key(), RankKey::Inter);
        assert!(cfg.run.rank_by_objective, "プール側の設定は残る");
    }

    /// 別名表記も受け付ける（`inter+intra` / `total`）。
    #[test]
    fn rank_key_accepts_aliases() {
        for txt in ["inter_intra", "inter+intra", "interintra", "total"] {
            let cfg: RunConfig = toml::from_str(&format!(
                "[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n[run]\nrank_key = \"{txt}\"\n"
            ))
            .unwrap();
            assert_eq!(cfg.run.resolve_rank_key(), RankKey::InterIntra, "{txt}");
        }
    }

    /// 旧名 `n_modes` は alias として読め、**出力数だけ**に効く。
    /// 以前は `max(polish_modes, n_modes)` で run 内プールとマージ段も兼ねていたので、
    /// 同じ設定ファイルでも意味が変わっている（CLI が整合を警告する）。
    #[test]
    fn legacy_n_modes_key_maps_to_n_output_modes_only() {
        let cfg: RunConfig = toml::from_str(
            "[box]\ncenter=[0,0,0]\nsize=[20,20,20]\n[run]\nn_modes = 20\n",
        )
        .unwrap();
        assert_eq!(cfg.run.n_output_modes, 20);
        assert_eq!(cfg.run.n_pool_modes, 20, "旧 n_modes は run 内プールには効かない");
        assert_eq!(cfg.run.polish_modes, 20, "旧 n_modes はマージ段には効かない");
    }
}

/// `[run.metal_radii]` の設定。省略した欄は `metal_coord_radius` の値になる。
#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetalRadiiConfig {
    /// 亜鉛が窒素の受容原子と対になるときの実効半径（Å）。
    pub zn_n: Option<f64>,
    /// 亜鉛が酸素の受容原子と対になるとき。
    pub zn_o: Option<f64>,
    /// 亜鉛以外の金属が窒素の受容原子と対になるとき。
    pub other_n: Option<f64>,
    /// 亜鉛以外の金属が酸素の受容原子と対になるとき。
    pub other_o: Option<f64>,
    // 段 124: 水素結合項が入らない相手。詳細は `ist_core::scoring::MetalRadii`。
    /// 亜鉛が供与体のみの窒素（AutoDock 型 `N`）と対になるとき。
    pub zn_ndon: Option<f64>,
    /// 亜鉛が硫黄と対になるとき。
    pub zn_s: Option<f64>,
    /// 亜鉛がフッ素と対になるとき。
    pub zn_f: Option<f64>,
    /// 亜鉛が炭素と対になるとき。
    pub zn_c: Option<f64>,
    /// 亜鉛がリンと対になるとき。
    pub zn_p: Option<f64>,
    /// 亜鉛以外の金属が供与体のみの窒素と対になるとき。
    pub other_ndon: Option<f64>,
    /// 亜鉛以外の金属が硫黄と対になるとき。
    pub other_s: Option<f64>,
    /// 亜鉛以外の金属がフッ素と対になるとき。
    pub other_f: Option<f64>,
    /// 亜鉛以外の金属が炭素と対になるとき。
    pub other_c: Option<f64>,
    /// 亜鉛以外の金属がリンと対になるとき。
    pub other_p: Option<f64>,
}

impl MetalRadiiConfig {
    /// `metal_coord_radius`（全組に効く値）を土台に、指定された欄だけ上書きした表を作る。
    pub fn resolve(&self, uniform: f64) -> ist_core::scoring::MetalRadii {
        let mut r = ist_core::scoring::MetalRadii::acceptors_only(uniform);
        if let Some(x) = self.zn_n {
            r.zn_n = x;
        }
        if let Some(x) = self.zn_o {
            r.zn_o = x;
        }
        if let Some(x) = self.other_n {
            r.other_n = x;
        }
        if let Some(x) = self.other_o {
            r.other_o = x;
        }
        for (slot, x) in [
            (&mut r.zn_ndon, self.zn_ndon),
            (&mut r.zn_s, self.zn_s),
            (&mut r.zn_f, self.zn_f),
            (&mut r.zn_c, self.zn_c),
            (&mut r.zn_p, self.zn_p),
            (&mut r.other_ndon, self.other_ndon),
            (&mut r.other_s, self.other_s),
            (&mut r.other_f, self.other_f),
            (&mut r.other_c, self.other_c),
            (&mut r.other_p, self.other_p),
        ] {
            if let Some(v) = x {
                *slot = v;
            }
        }
        r
    }
}

/// serde の既定値 `1.2`（金属の配位時実効半径。`ist_core::scoring` の既定値と同一）。
fn default_metal_coord_radius() -> f64 {
    ist_core::scoring::DEFAULT_METAL_COORD_RADIUS
}

/// serde の既定値 `1.0`（`#[serde(default = "default_one")]` 用）。
fn default_one() -> f64 {
    1.0
}

/// serde の既定値 `true`（`#[serde(default = "default_true")]` 用）。
fn default_true() -> bool {
    true
}
