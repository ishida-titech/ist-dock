//! ist-dock CLI。
//!
//! サブコマンド:
//!   score  — 固定ポーズの Vina 互換スコア評価（`vina --score_only` 相当）
//!   dock   — 単一リガンドを探索してベストポーズを出力
//!   screen — クラスタライブラリを一括ドッキングしてランキング出力
//!   augmented — 同一骨格の代表ポーズから類縁体のスコアを推定
//!   pack   — TOML マニフェスト＋PDBQT ライブラリを memmap バイナリに変換

mod augmented;

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use ist_core::geometry::{self, Vec3};
use ist_core::scoring::{self, intermolecular_terms};
use ist_dock::energy::Scorer;
use ist_dock::ligand::LigandModel;
use ist_dock::screen::{ranking_tsv, screen_with_grid_lut, ScreenParams};
use ist_dock::search::{auto_n_steps_for, dock, RankingKeys, SearchKind, SearchParams};
use ist_io::{config, library, pdbqt};

#[derive(Parser)]
#[command(name = "ist-dock", version, about = "IST-Dock screening engine")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Score a fixed ligand pose with the Vina-compatible function (no search; matches `vina --score_only`).
    #[command(about = "Score a fixed pose (no search)  [args: <RECEPTOR.pdbqt> <LIGAND.pdbqt>]")]
    Score {
        /// Receptor structure (rigid), PDBQT format.
        #[arg(value_name = "RECEPTOR.pdbqt")]
        receptor: PathBuf,
        /// Ligand pose to score, PDBQT format (coordinates are used as-is).
        #[arg(value_name = "LIGAND.pdbqt")]
        ligand: PathBuf,
        /// Scale for 1-4 intramolecular pairs (0 = AutoDock Vina rule, the default; 1 = same weight as 1-5+).
        #[arg(long, default_value_t = 0.0)]
        intra_14_scale: f64,
        /// Scale for 1-5 intramolecular pairs (1 = AutoDock Vina, the default).
        #[arg(long, default_value_t = 1.0)]
        intra_15_scale: f64,
        /// Scale for the explicit torsion potential (0 = off, the default).
        #[arg(long, default_value_t = 0.0)]
        torsion_scale: f64,
        /// Scale for repulsion-only 1-4 intramolecular pairs (0 = off, the default).
        #[arg(long, default_value_t = 0.0)]
        intra_14_repulsion_scale: f64,
        /// Effective metal radius for the four metal x H-bond-acceptor pairs only (Zn-N, Zn-O, other metal-N, other metal-O). Non-acceptor partners such as carbon or sulfur keep 1.2 regardless. 1.2 = AutoDock Vina, the default.
        #[arg(long, default_value_t = ist_core::scoring::DEFAULT_METAL_COORD_RADIUS)]
        metal_coord_radius: f64,
        /// Per-pair metal radii, e.g. "zn_n=0.70,zn_o=1.2". Overrides --metal-coord-radius for the named pairs, and is the only way to reach non-acceptor pairs. Recommended setting: "zn_n=0.70" (zinc x acceptor nitrogen only).
        #[arg(long, default_value = "")]
        metal_radii: String,
    },
    /// Search for the best binding pose of a single ligand and write it out.
    #[command(about = "Dock one ligand and write the best pose  [args: <CONFIG.toml> <RECEPTOR.pdbqt> <LIGAND.pdbqt>]")]
    Dock {
        /// Run settings, TOML: search box (center/size), seed, search mode, etc.
        #[arg(value_name = "CONFIG.toml")]
        config: PathBuf,
        /// Receptor structure (rigid), PDBQT format.
        #[arg(value_name = "RECEPTOR.pdbqt")]
        receptor: PathBuf,
        /// Input ligand to dock (starting structure), PDBQT format.
        #[arg(value_name = "LIGAND.pdbqt")]
        ligand: PathBuf,
        /// Reference native/crystal pose (PDBQT) of the same ligand for redocking RMSD.
        /// When given, each output mode reports rmsd_to_native. Omit for prospective docking.
        #[arg(long, value_name = "NATIVE.pdbqt")]
        native: Option<PathBuf>,
        /// Where to write the best pose (PDBQT). Default: <ligand>_ist_out.pdbqt next to the input.
        #[arg(short, long, value_name = "OUT.pdbqt")]
        out: Option<PathBuf>,
        /// Diagnostic: skip the global search and only locally minimize the input pose (measures the local optimizer alone).
        #[arg(long)]
        local_only: bool,
        /// Gradient-direction agreement threshold (cos) that gates local-search skipping, for every
        /// search mode. Higher = more conservative (fewer skips); lower = more aggressive.
        /// Default: config `skip_cos` (0.90). Minor/advanced option; hidden from --help.
        #[arg(long, alias = "qvina-cos", hide = true)]
        skip_cos: Option<f64>,
        /// Use a 64 KiB Gaussian lookup table to build grids. Overrides [run] grid_lut (default off).
        #[arg(long, value_name = "on|off", value_parser = clap::builder::BoolishValueParser::new(), hide_possible_values = true)]
        grid_lut: Option<bool>,
        /// Search algorithm: tpe (default) | drift | vina. See MANUAL.md for details.
        #[arg(long, value_parser = parse_search_mode)]
        search: Option<config::SearchMode>,
        /// Local-search skipping: false | qvina2 (every ligand) | tpe_rigid (rigid ligands only, tpe).
        /// Overrides the config `skip_local`. Default: tpe_rigid for tpe, false otherwise.
        #[arg(long, value_parser = parse_skip_local)]
        skip_local: Option<config::SkipLocal>,
        /// How the final pose is chosen: polish (default) clusters the merge candidates first and
        /// polishes only the survivors, then re-ranks by the exact energy; vina polishes every
        /// candidate first, then clusters and ranks by the exact inter+intra (AutoDock Vina's
        /// convention; polishes n_runs x n_pool_modes poses). Unrelated to --search vina.
        /// Overrides the config `ranking`.
        #[arg(long, value_parser = parse_ranking)]
        ranking: Option<config::Ranking>,
        /// RNG seed override for reproducible runs (default: config seed). Vary it to sweep seeds when benchmarking.
        #[arg(long)]
        seed: Option<u64>,
        /// Diagnostic: dump every search step to this TSV path. Columns: run/step/energy/pos/rot/torsions plus
        /// mode-specific phase/greater_active/accepted. Ignored with --local-only.
        #[arg(long)]
        trace: Option<PathBuf>,
    },
    /// Estimate scores by transferring poses between ligands with a shared scaffold.
    Augmented(augmented::Args),
    /// Dock every ligand in a cluster library and write a ranking (batch screening).
    #[command(about = "Screen a cluster library and rank it  [args: <CONFIG.toml> <RECEPTOR.pdbqt> <LIBRARY.toml>]")]
    Screen {
        /// Run settings, TOML: search box (center/size), seed, prune threshold, search mode, etc.
        #[arg(value_name = "CONFIG.toml")]
        config: PathBuf,
        /// Receptor structure (rigid), PDBQT format.
        #[arg(value_name = "RECEPTOR.pdbqt")]
        receptor: PathBuf,
        /// Cluster library manifest (TOML) listing the ligand PDBQTs to screen.
        #[arg(value_name = "LIBRARY.toml")]
        library: PathBuf,
        /// Where to write the ranking (TSV). Default: ranking.tsv in the library's directory.
        #[arg(short, long, value_name = "OUT.tsv")]
        out: Option<PathBuf>,
        /// Optionally also write the top poses as a multi-model PDBQT here (omit to skip pose output).
        #[arg(long, value_name = "POSES.pdbqt")]
        poses_out: Option<PathBuf>,
        /// How many top-ranked ligands to include in --poses-out (default 100).
        #[arg(long, default_value_t = 100)]
        top: usize,
        /// Pin worker threads to physical cores for stabler timing (Linux only; no-op elsewhere).
        #[arg(long)]
        pin_threads: bool,
        /// Use a 64 KiB Gaussian lookup table to build grids. Overrides [run] grid_lut (default off).
        #[arg(long, value_name = "on|off", value_parser = clap::builder::BoolishValueParser::new(), hide_possible_values = true)]
        grid_lut: Option<bool>,
        /// Search algorithm: tpe (default) | drift | vina. See MANUAL.md for details.
        #[arg(long, value_parser = parse_search_mode)]
        search: Option<config::SearchMode>,
        /// Local-search skipping: false | qvina2 (every ligand) | tpe_rigid (rigid ligands only, tpe).
        /// Overrides the config `skip_local`. Default: tpe_rigid for tpe, false otherwise.
        #[arg(long, value_parser = parse_skip_local)]
        skip_local: Option<config::SkipLocal>,
        /// How the seed's final pose is chosen: polish (default) clusters the merge candidates
        /// first and polishes only the survivors, then re-ranks by the exact energy; vina polishes
        /// every candidate first, then clusters and ranks by the exact inter+intra (AutoDock Vina's
        /// convention; polishes n_runs x n_pool_modes poses). Unrelated to --search vina. Affects
        /// the seed docking only (children are placed by core overlay, not re-ranked). Overrides
        /// the config `ranking`.
        #[arg(long, value_parser = parse_ranking)]
        ranking: Option<config::Ranking>,
    },
    /// Convert a TOML-manifest + PDBQT cluster library into a single memmap binary for fast loading.
    #[command(about = "Pack a cluster library into a memmap binary  [args: <MANIFEST.toml> <OUT.bin>]")]
    Pack {
        /// Cluster library manifest (TOML) to pack.
        #[arg(value_name = "MANIFEST.toml")]
        manifest: PathBuf,
        /// Output binary path.
        #[arg(value_name = "OUT.bin")]
        out: PathBuf,
    },
}

fn main() -> Result<()> {
    env_logger::init();
    let cli = Cli::parse();
    match cli.command {
        Command::Score {
            receptor,
            ligand,
            intra_14_scale,
            intra_15_scale,
            torsion_scale,
            intra_14_repulsion_scale,
            metal_coord_radius,
            metal_radii,
        } => cmd_score(
            &receptor,
            &ligand,
            intra_14_scale,
            intra_15_scale,
            torsion_scale,
            intra_14_repulsion_scale,
            metal_coord_radius,
            &metal_radii,
        ),
        Command::Dock {
            receptor,
            ligand,
            native,
            config,
            out,
            local_only,
            skip_cos,
            search,
            skip_local,
            grid_lut,
            ranking,
            seed,
            trace,
        } => cmd_dock(
            &receptor, &ligand, native.as_deref(), &config, out.as_deref(), local_only, skip_cos,
            search, skip_local, grid_lut, ranking, seed, trace,
        ),
        Command::Augmented(args) => augmented::run(args),
        Command::Screen {
            receptor,
            library,
            config,
            out,
            poses_out,
            top,
            pin_threads,
            search,
            skip_local,
            grid_lut,
            ranking,
        } => cmd_screen(
            &receptor,
            &library,
            &config,
            out.as_deref(),
            poses_out.as_deref(),
            top,
            pin_threads,
            search,
            skip_local,
            grid_lut,
            ranking,
        ),
        Command::Pack { manifest, out } => cmd_pack(&manifest, &out),
    }
}

/// 全コマンド共通のヘッダ。1 行目にソフト名＋バージョン＋git 情報（同一バージョンでもソースを一意識別）。
/// コマンド名・概要は 2 行目に出す（ヘッダ 1 行目には出さない）。
fn print_header(command_summary: &str) {
    println!(
        "# IST-Dock  v{} (git {})",
        env!("CARGO_PKG_VERSION"),
        env!("IST_GIT_HASH")
    );
    println!("# {command_summary}");
}

/// パス末尾のファイル名のみ（ディレクトリは出さない）。取得不能時はパス全体にフォールバック。
fn file_base(p: &std::path::Path) -> String {
    p.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| p.display().to_string())
}

/// receptor / ligand の情報行（score・dock 共通の書式）。原子数は「採点対象の全原子数」で、
/// dock が探索時に箱内へプルーニングする前の値（＝score と一致する）。
fn print_molecules(receptor: &std::path::Path, receptor_atoms: usize, ligand: &std::path::Path, ligand_atoms: usize) {
    println!("Receptor : {}  ({receptor_atoms} atoms scored)", file_base(receptor));
    println!("Ligand   : {}  ({ligand_atoms} atoms scored)", file_base(ligand));
}

/// `--search` の値をパースする（tpe|drift|vina）。`tpe` が既定。`standard` は `drift` の
/// 旧称（後方互換で受理）。廃止した `drift_qvina2`/`qvina2` は移行先を示すエラーにする。
/// 詳細は MANUAL 参照。
fn parse_search_mode(s: &str) -> Result<config::SearchMode, String> {
    match s.to_ascii_lowercase().as_str() {
        "tpe" => Ok(config::SearchMode::Tpe),
        "drift" | "standard" => Ok(config::SearchMode::Drift),
        "vina" => Ok(config::SearchMode::Vina),
        // 旧モード名は廃止。局所探索スキップは `skip_local` が持つ。
        "drift_qvina2" | "driftqvina2" => Err(
            "search mode 'drift_qvina2' was removed: use --search drift --skip-local qvina2"
                .to_string(),
        ),
        "qvina2" => Err(
            "search mode 'qvina2' was removed: use --search vina --skip-local qvina2".to_string(),
        ),
        other => Err(format!("unknown search mode '{other}' (tpe|drift|vina)")),
    }
}

/// 局所探索スキップの表示ラベル（実効値を起動時に出すため）。
fn skip_local_banner(v: config::SkipLocal) -> &'static str {
    match v {
        config::SkipLocal::Off => "false (no skipping)",
        config::SkipLocal::Qvina2 => "qvina2 (skip on every ligand)",
        config::SkipLocal::TpeRigid => "tpe_rigid (skip on rigid ligands only; tpe)",
    }
}

/// 探索モードの表示ラベル（`SearchKind` の Debug では TPE が "Tpe" になるため、頭字語は大文字で出す）。
fn search_mode_label(kind: SearchKind) -> &'static str {
    match kind {
        SearchKind::Tpe => "TPE",
        SearchKind::Drift => "Drift",
        SearchKind::Vina => "Vina",
    }
}

/// config の探索モード → 探索エンジンの `SearchKind`。
fn search_kind(m: config::SearchMode) -> SearchKind {
    match m {
        config::SearchMode::Drift => SearchKind::Drift,
        config::SearchMode::Vina => SearchKind::Vina,
        config::SearchMode::Tpe => SearchKind::Tpe,
    }
}

/// `[run]` config から `SearchParams` を構築する（dock・screen 共通）。`skip_cos_override` は
/// CLI `--skip-cos`（dock のみ。screen は `None`）。`uniform_start` は grid バックエンドで true。
///
/// **tpe（既定モード）の CLI プリセット**（dock/screen 共通, n_runs=1。config で `tpe_*` を明示すると上書き）。
/// 素の共有 TPE に以下を重畳し、標準 Astex85×10seed で Vina exh=8 に肉薄（68.8% vs 70.8%）を eval 20×・wall ~9×
/// 軽く達成（`docs/results.202607151422`）。各因子は旧の小標本結論を全85で訂正して確定（`docs/results.202607141930`）:
/// - 局所チェーン K=15（restart 代替）＋ **margin を skip 対象別に分離**: skip 有効（剛直 T<`SKIP_TORSDOF`）は 2.0
///   （skip がモデルを集中させ連鎖が過剰発火するため狭める）、skip 無効（柔軟）は 4.0（広く精密化して精度回収）。
///   旧「一律 2.0 で精度非退行」は Astex24 小標本の誤りで全85では柔軟巻き添え −3.5pt 退行。scale=0.75 は walk-off 抑制。
/// - **局所探索スキップ**（QuickVina2 相当, `skip_local`）を TORSDOF ゲート付きで既定 ON: `T<SKIP_TORSDOF(=7)` の
///   剛直のみスキップ（精度コストは高DOF に集中するため柔軟は温存, `docs/findings.202607141756`）。
/// - **剛直の軽量化**: `T<RIGID_TORSDOF(=6)` の剛直で局所チェーンを `RIGID_LOCAL_CHAIN(=8)` に、n_steps を
///   `scale(T)=min(1, 0.7+0.05·T)`（T=6 で満額）に縮小。K=0/ramp0.5 は剛直 native の pose を退行させるため K=8/ramp0.7。
const TPE_LOCAL_CHAIN: usize = 15;
const TPE_MARGIN: f64 = 2.0;
const TPE_NONSKIP_MARGIN: f64 = 4.0;
const TPE_SCALE: f64 = 0.75;
const TPE_RIGID_TORSDOF: usize = 6;
const TPE_RIGID_LOCAL_CHAIN: usize = 8;
const TPE_SKIP_TORSDOF: usize = 7;
const TPE_RIGID_STEP_SCALE: f64 = 0.7;
const TPE_RIGID_STEP_PER_TORS: f64 = 0.05;

/// バナーに出す `ranking` の説明。dock と screen で同じ文字列を使う。
fn ranking_banner(r: config::Ranking) -> &'static str {
    match r {
        config::Ranking::Polish => "polish (cluster first, polish survivors, re-rank; default)",
        config::Ranking::Vina => {
            "vina (polish all candidates first, then cluster/rank by exact inter+intra)"
        }
    }
}

/// `ranking` を出力の REMARK に書く短い名前にする。
fn ranking_tag(r: config::Ranking) -> &'static str {
    match r {
        config::Ranking::Polish => "polish",
        config::Ranking::Vina => "vina",
    }
}

/// `--ranking` の値を解釈する。綴りは `polish` と `vina` の 2 つだけで**別名は無い**。
/// 過去に使った綴りは撥ねるが、取り違えを防ぐため「改名した」と「削除した」を区別して返す。
/// `--skip-local` の値（config の `skip_local` と同じ綴り）。
fn parse_skip_local(s: &str) -> Result<config::SkipLocal, String> {
    match s.to_ascii_lowercase().as_str() {
        "false" | "off" | "none" => Ok(config::SkipLocal::Off),
        "qvina2" => Ok(config::SkipLocal::Qvina2),
        "tpe_rigid" | "tperigid" => Ok(config::SkipLocal::TpeRigid),
        other => Err(format!(
            "unknown skip_local '{other}' (false|qvina2|tpe_rigid)"
        )),
    }
}

fn parse_ranking(s: &str) -> Result<config::Ranking, String> {
    match s.to_ascii_lowercase().as_str() {
        "polish" => Ok(config::Ranking::Polish),
        "vina" => Ok(config::Ranking::Vina),
        // 2026-11-28 まで `vina` は「探索時キーで順位を決める」別の手法を指していた。
        // その手法は実測で劣ったため削除した。別名だった語を黙って今の `vina` に
        // 読み替えると、当時の設定が別の挙動で走るので、明示的に撥ねる。
        "search" | "search_time" | "search-time" | "pre_polish" | "pre-polish" => Err(format!(
            "ranking '{s}' was removed (it ranked by the search-time key, which measured worse); \
             use 'polish' (default) or 'vina'"
        )),
        // 今の `vina` の実装中の呼び名。綴りを 1 つに絞るため落とした。
        "vina_refine" | "vina-refine" | "vina_exact" | "authentic" | "refine" => Err(format!(
            "ranking '{s}' was renamed to 'vina'"
        )),
        // `polish` の別名だった綴り。意味は変わっていないが、綴りを 1 つに絞った。
        "post_polish" | "post-polish" | "exact" | "rank_after_polish" => Err(format!(
            "ranking '{s}' was renamed to 'polish'"
        )),
        other => Err(format!(
            "unknown ranking '{other}' (expected 'polish' or 'vina')"
        )),
    }
}

fn build_search_params(
    run: &config::RunOpts,
    center: Vec3,
    size: Vec3,
    mode: config::SearchMode,
    skip_cos_override: Option<f64>,
    skip_local_override: Option<config::SkipLocal>,
    uniform_start: bool,
    ranking_override: Option<config::Ranking>,
) -> SearchParams {
    let n_runs = run.resolve_n_runs(mode);
    // 局所探索スキップの閾値は全モード共通の 1 キー。CLI `--skip-cos` が config `skip_cos` を上書きする。
    let skip_cos = skip_cos_override.unwrap_or(run.skip_cos);
    // スキップ方式は探索モードから独立した 1 キー。旧モード名・旧キーもここで解決する。
    let skip_local = skip_local_override.unwrap_or_else(|| run.resolve_skip_local(mode));
    // `tpe_rigid` は tpe 専用（剛直ゲートは tpe の提案段にしか無い）。黙って無視すると
    // 測定条件を誤認するのでエラーにする。
    if skip_local == config::SkipLocal::TpeRigid && mode != config::SearchMode::Tpe {
        eprintln!(
            "error: skip_local = \"tpe_rigid\" requires search = \"tpe\" (got {mode:?}); \
             use \"qvina2\" to skip on every ligand"
        );
        std::process::exit(2);
    }
    // 旧設定 rank_by_objective と新設定 rank_key が食い違う場合、rank_key を優先する。
    // 黙って片方を無視すると測定条件を誤認するので警告する。
    if run.rank_by_objective && matches!(run.rank_key, Some(k) if k != config::RankKey::Objective) {
        eprintln!(
            "warning: rank_by_objective = true but rank_key is set explicitly: \
             the final ranking uses rank_key ({:?}); rank_by_objective still affects \
             the per-run pool key.",
            run.resolve_rank_key()
        );
    }
    // ポーズ保持は 3 段（run 内プール → run 間マージ＝精密化 → 最終出力）で、上限はそれぞれ
    // n_pool_modes / polish_modes / n_output_modes が独立に持つ。前段が後段より狭いと後段の
    // 指定値には届かないが、動作上の問題はないので警告だけ出して続行する。
    if run.n_output_modes > run.polish_modes {
        eprintln!(
            "warning: n_output_modes ({}) > polish_modes ({}): \
             output is limited to {} modes (only polished representatives are emitted).",
            run.n_output_modes, run.polish_modes, run.polish_modes
        );
    }
    let merge_supply = n_runs.saturating_mul(run.n_pool_modes);
    if run.polish_modes > merge_supply {
        eprintln!(
            "warning: polish_modes ({}) > n_runs * n_pool_modes ({} * {} = {}): \
             the merge stage cannot supply that many representatives.",
            run.polish_modes, n_runs, run.n_pool_modes, merge_supply
        );
    }
    SearchParams {
        center,
        size,
        seed: run.seed,
        // n_runs 未指定時: tpe=1（局所チェーンで restart 代替）、vina/qvina2=8＝exhaustiveness、それ以外=60。
        // config 明示値は resolve_n_runs が優先。
        n_runs,
        n_steps: run.n_steps,
        temp_init: run.temp_init,
        temp_final: run.temp_final,
        chain_iters: run.chain_iters,
        polish_iters: run.polish_iters,
        cluster_rmsd: run.cluster_rmsd,
        min_rmsd: run.min_rmsd,
        n_output_modes: run.n_output_modes,
        n_pool_modes: run.n_pool_modes,
        polish_modes: run.polish_modes,
        early_stop_patience: run.early_stop_patience,
        uniform_start,
        intra_14_scale: run.intra_14_scale,
        intra_15_scale: run.intra_15_scale,
        torsion_scale: run.torsion_scale,
        intra_14_repulsion_scale: run.intra_14_repulsion_scale,
        torsion_sp2_sp3: run.torsion_sp2_sp3,
        torsion_polish_only: run.torsion_polish_only,
        rank_by_objective: run.rank_by_objective,
        rank_key: run.resolve_rank_key(),
        ranking: ranking_override.unwrap_or(run.ranking),
        kind: search_kind(mode),
        skip_cos,
        skip_local,
        hunt_cap: run.hunt_cap,
        // TPE ハイパーパラメータ。既定は TPEvina 準拠、EI 候補数と warmup 割合は config で上書き可（opt-in）。
        tpe: {
            let mut t = ist_dock::tpe::TpeParams::default();
            // CLI プリセット（tpe, dock/screen 共通）: 素の共有 TPE（ライブラリ既定は全機構 OFF）に局所チェーン・
            // 局所探索スキップ・剛直軽量化を CLI 層で重畳（config `tpe_*` 明示で上書き）。詳細は `build_search_params`
            // の doc（上）を参照。既定 tpe 以外のモードは素通し。
            if mode == config::SearchMode::Tpe {
                t.local_chain = TPE_LOCAL_CHAIN;
                t.local_chain_margin = TPE_MARGIN;
                t.nonskip_local_chain_margin = TPE_NONSKIP_MARGIN;
                t.local_chain_scale = TPE_SCALE;
                t.skip_torsdof = TPE_SKIP_TORSDOF;
                t.skip_cos = skip_cos;
                t.rigid_torsdof = TPE_RIGID_TORSDOF;
                t.rigid_local_chain = TPE_RIGID_LOCAL_CHAIN;
                t.rigid_step_scale = TPE_RIGID_STEP_SCALE;
                t.rigid_step_per_tors = TPE_RIGID_STEP_PER_TORS;
            }
            if let Some(v) = run.tpe_ei_candidates {
                t.ei_candidates = v;
            }
            if let Some(v) = run.tpe_startup_ratio {
                t.startup_ratio = v;
            }
            if let Some(v) = run.tpe_step_ratio {
                t.step_ratio = v;
            }
            if let Some(v) = run.tpe_lower_cap {
                t.lower_cap = v;
            }
            if let Some(v) = run.tpe_greater_cap {
                t.greater_cap = v;
            }
            if let Some(v) = run.tpe_density_reuse {
                t.density_reuse = v;
            }
            if let Some(v) = run.tpe_shared {
                t.shared = v;
            }
            if let Some(v) = run.tpe_reanchor_period {
                t.reanchor_period = v;
            }
            if let Some(v) = run.tpe_coverage_weight {
                t.coverage_weight = v;
            }
            if let Some(v) = run.tpe_local_chain {
                t.local_chain = v;
            }
            if let Some(v) = run.tpe_local_chain_margin {
                t.local_chain_margin = v;
            }
            if let Some(v) = run.tpe_nonskip_local_chain_margin {
                t.nonskip_local_chain_margin = v;
            }
            if let Some(v) = run.tpe_local_chain_scale {
                t.local_chain_scale = v;
            }
            if let Some(v) = run.tpe_skip_torsdof {
                t.skip_torsdof = v;
            }
            if let Some(v) = run.tpe_rigid_torsdof {
                t.rigid_torsdof = v;
            }
            if let Some(v) = run.tpe_rigid_local_chain {
                t.rigid_local_chain = v;
            }
            if let Some(v) = run.tpe_rigid_step_scale {
                t.rigid_step_scale = v;
            }
            if let Some(v) = run.tpe_rigid_step_per_tors {
                t.rigid_step_per_tors = v;
            }
            if let Some(v) = run.tpe_rigid_step_floor {
                t.rigid_step_floor = v;
            }
            t
        },
        // トレースは dock 側で --tpe-trace 指定時のみ設定（screen では未使用）。
        trace_path: None,
    }
}

/// vina-mode（`--search vina`）の `n_runs` は AutoDock Vina の **exhaustiveness に対応**する量
/// （独立 MC run 本数）。per-run ステップ数は既に Vina のヒューリスティックに一致させてあるため、
/// n_runs を大きくすると Vina の n_runs/8 倍のコストになる。未指定なら既定 8（=exhaustiveness, Vina 既定）
/// だが、**config で明示的に大きな n_runs を指定した**場合は Vina(exh=8) の n_runs/8 倍遅くなるため
/// stderr で警告する（精度は run 本数で頭打ち＝別要因）。stdout・出力・決定論には一切影響しない。
fn warn_vina_exhaustiveness(kind: SearchKind, n_runs: usize) {
    const VINA_DEFAULT_EXHAUSTIVENESS: usize = 8;
    // vina と本来の qvina2（vina 基盤）は n_runs を exhaustiveness として使う。
    if kind == SearchKind::Vina && n_runs > 2 * VINA_DEFAULT_EXHAUSTIVENESS {
        eprintln!(
            "warning: vina/qvina2 mode uses n_runs as exhaustiveness (AutoDock Vina default=8). \
             n_runs={n_runs} costs about {:.1}x of exh=8. For a fair comparison n_runs=8 is recommended.",
            n_runs as f64 / VINA_DEFAULT_EXHAUSTIVENESS as f64,
        );
    }
}

/// `--pin-threads` 時、rayon グローバルプールのワーカを物理コアへピン留めする（Linux）。
/// `RAYON_NUM_THREADS` を尊重。既に構築済み等で失敗しても続行（best-effort）。
fn setup_thread_pinning(pin: bool) {
    if !pin {
        return;
    }
    let core_ids = core_affinity::get_core_ids().unwrap_or_default();
    if core_ids.is_empty() {
        return;
    }
    let _ = rayon::ThreadPoolBuilder::new()
        .start_handler(move |i| {
            let id = core_ids[i % core_ids.len()];
            core_affinity::set_for_current(id);
        })
        .build_global();
}

/// TOML マニフェストを memmap 用バイナリへ変換する（M4）。
fn cmd_pack(manifest: &PathBuf, out: &PathBuf) -> Result<()> {
    // 寛容ロード: 解釈不能なリガンドはスキップして残りをパックする（screen と同挙動）。
    let (lib, skipped) = library::load_lenient(manifest)
        .with_context(|| format!("failed to load library: {}", manifest.display()))?;
    ist_io::library_bin::pack(&lib, out)
        .with_context(|| format!("failed to pack: {}", out.display()))?;
    if !skipped.is_empty() {
        eprintln!("warning: skipped {} ligand(s) that could not be parsed", skipped.len());
    }
    print_header("pack: cluster library -> memmap binary");
    println!("packed {} clusters -> {}", lib.clusters.len(), out.display());
    Ok(())
}

/// クラスタライブラリをスクリーニングする（M3/M4）。ライブラリは TOML マニフェスト（小・デバッグ）か
/// `pack` 済みバイナリ（拡張子 .bin。大規模・memmap streaming）。
#[allow(clippy::too_many_arguments)]
fn cmd_screen(
    receptor: &PathBuf,
    library_path: &PathBuf,
    config_path: &PathBuf,
    out: Option<&std::path::Path>,
    poses_out: Option<&std::path::Path>,
    top: usize,
    pin_threads: bool,
    search: Option<config::SearchMode>,
    skip_local_override: Option<config::SkipLocal>,
    grid_lut: Option<bool>,
    ranking: Option<config::Ranking>,
) -> Result<()> {
    setup_thread_pinning(pin_threads);
    let rec = pdbqt::parse_file(receptor)
        .with_context(|| format!("failed to parse receptor: {}", receptor.display()))?;
    let cfg = config::load_with_mode(config_path, search)
        .with_context(|| format!("failed to load config: {}", config_path.display()))?;
    // 金属の配位時実効半径（config `[run] metal_coord_radius`、既定 1.2 ＝ Vina と同じ）。
    // グリッドと分子内 LUT がこの値を焼き込むので、**構築より前に**書き込む必要がある。
    ist_core::scoring::set_metal_radii(
        cfg.run.metal_radii.resolve(cfg.run.metal_coord_radius),
    );
    // 対照実験の切り替え（config `[run] metal_hbond`、既定 true ＝ Vina と同じ）。
    ist_core::scoring::set_metal_hbond(cfg.run.metal_hbond);
    // 段 128 の門（config `[run] metal_hbond_all`、既定 false ＝ Vina と同じ）。
    ist_core::scoring::set_metal_hbond_all(cfg.run.metal_hbond_all);

    let center = Vec3::new(cfg.r#box.center[0], cfg.r#box.center[1], cfg.r#box.center[2]);
    let size = Vec3::new(cfg.r#box.size[0], cfg.r#box.size[1], cfg.r#box.size[2]);
    let rec_scored = rec.scored_atoms();

    let mode = search.unwrap_or(cfg.run.search);
    let use_grid = cfg.run.scoring == config::Scoring::Grid;
    let grid_lut = use_grid && grid_lut.unwrap_or(cfg.run.grid_lut);
    let params = ScreenParams {
        center,
        size,
        search: build_search_params(
            &cfg.run, center, size, mode, None, skip_local_override, use_grid, ranking,
        ),
        prune_threshold: cfg.screen.prune_threshold,
        local_iters: cfg.screen.local_iters,
        use_grid,
        grid_margin: cfg.run.grid_margin,
        seed_poses: cfg.screen.seed_poses,
        keep_poses: poses_out.is_some(), // ポーズ出力要求時のみ座標を保持
    };
    warn_vina_exhaustiveness(params.search.kind, params.search.n_runs);

    let is_binary = library_path.extension().is_some_and(|e| e == "bin");
    let lib_fmt = if is_binary { "binary/memmap" } else { "toml" };

    // ヘッダ・入力・探索パラメータを screen 実行の前に出力する（dock と同形式）。結果は実行後にまとめて出す。
    let c = cfg.r#box.center;
    let sz = cfg.r#box.size;
    print_header("screen: cluster-library screening (IST-Dock Phase 1-3)");
    println!("Receptor : {}  ({} atoms scored)", file_base(receptor), rec_scored.len());
    println!("Library  : {}  ({lib_fmt})", file_base(library_path));
    println!();
    println!("{:<30} : {}", "Search mode", search_mode_label(params.search.kind));
    // seed のポーズ選択規約。**既定でも必ず出す。** ログだけで測定条件を判別できるようにする。
    // 子分子は core 重ね合わせ＋局所最適化で、最終候補の選択段を通らないので影響しない。
    println!("{:<30} : {}", "Local-search skip", skip_local_banner(params.search.skip_local));
    println!("{:<30} : {}", "Pose ranking (seed)", ranking_banner(params.search.ranking));
    println!("{:<30} : {:?}", "Scoring backend", cfg.run.scoring);
    println!("{:<30} : {}", "Grid LUT", if grid_lut { "on" } else { "off" });
    println!("{:<30} : {:.3}, {:.3}, {:.3}", "Search box center (x,y,z)", c[0], c[1], c[2]);
    println!("{:<30} : {:.3}, {:.3}, {:.3}", "Search box size (x,y,z)", sz[0], sz[1], sz[2]);
    println!("{:<30} : {:.4}", "Prune threshold", params.prune_threshold);
    println!("{:<30} : {}", "Runs", params.search.n_runs);
    println!(
        "{:<30} : {}",
        "Steps per run",
        if params.search.n_steps == 0 {
            "auto (per-ligand)".to_string()
        } else {
            params.search.n_steps.to_string()
        }
    );
    println!("{:<30} : {}", "Seed", params.search.seed);
    println!("{:<30} : {}", "Thread pinning", pin_threads);

    // TOML（in-RAM）か バイナリ（memmap streaming）かでソースを選び、汎用 screen を呼ぶ。
    // TOML は**寛容ロード**: 解釈不能なリガンド（未知原子・不正 PDBQT）は全体を止めずスキップして継続。
    // バイナリは pack 時に解決済みなので skip は発生しない。
    let mut skipped = Vec::new();
    let report = if is_binary {
        let src = ist_io::library_bin::BinaryLibrary::open(library_path)
            .with_context(|| format!("failed to open binary library: {}", library_path.display()))?;
        screen_with_grid_lut(&rec_scored, &src, &params, grid_lut)
    } else {
        let (lib, skips) = library::load_lenient(library_path)
            .with_context(|| format!("failed to load library: {}", library_path.display()))?;
        skipped = skips;
        screen_with_grid_lut(&rec_scored, &lib, &params, grid_lut)
    };

    let out_path = out.map(PathBuf::from).unwrap_or_else(|| {
        library_path.with_file_name("ranking.tsv")
    });
    std::fs::write(&out_path, ranking_tsv(&report))?;

    // 上位ポーズのマルチモデル PDBQT 出力（--poses-out 指定時。ポーズは採点時に書き込み済み＝lib 非依存）。
    if let Some(poses_path) = poses_out {
        std::fs::write(poses_path, ist_dock::screen::poses_pdbqt(&report, top))?;
    }

    // 解釈不能でスキップしたリガンドがあれば skipped.tsv に記録（ランキングと同ディレクトリ）。
    if !skipped.is_empty() {
        let skip_path = out_path.with_file_name("skipped.tsv");
        let mut s = String::from("Cluster_ID\tCompound_ID\tReason\n");
        for r in &skipped {
            s.push_str(&format!("{}\t{}\t{}\n", r.cluster_id, r.compound_id, r.reason));
        }
        let _ = std::fs::write(&skip_path, s);
        eprintln!(
            "warning: skipped {} ligand(s) that could not be parsed (details: {})",
            skipped.len(),
            skip_path.display()
        );
    }

    // ここから結果（パラメータ類は上で出力済み）。ラベル幅はパラメータブロックと揃える。
    println!();
    println!("{:<30} : {}", "Clusters total", report.n_clusters());
    println!("{:<30} : {}", "Clusters pruned", report.n_pruned_clusters());
    println!("{:<30} : {}", "Children skipped (prune)", report.n_skipped_children());
    println!("{:<30} : {}", "Ligands skipped (parse)", skipped.len());
    println!("{:<30} : {}", "Molecules scored", report.entries.len());
    // 出力ファイル情報は 1 行空けて区切る。
    println!();
    println!("{:<30} : {}", "Ranking TSV", out_path.display());
    if let Some(p) = poses_out {
        println!("{:<30} : {}", format!("Poses PDBQT (top {top})"), p.display());
    }
    Ok(())
}

/// 単一リガンドをボックスへドッキングする。
#[allow(clippy::too_many_arguments)]
fn cmd_dock(
    receptor: &PathBuf,
    ligand: &PathBuf,
    native: Option<&std::path::Path>,
    config_path: &PathBuf,
    out: Option<&std::path::Path>,
    local_only: bool,
    skip_cos: Option<f64>,
    search: Option<config::SearchMode>,
    skip_local_override: Option<config::SkipLocal>,
    grid_lut: Option<bool>,
    ranking: Option<config::Ranking>,
    seed: Option<u64>,
    trace: Option<PathBuf>,
) -> Result<()> {
    let rec = pdbqt::parse_file(receptor)
        .with_context(|| format!("failed to parse receptor: {}", receptor.display()))?;
    let lig_text = std::fs::read_to_string(ligand)
        .with_context(|| format!("failed to read ligand: {}", ligand.display()))?;
    let lig_mol = pdbqt::parse_str(&lig_text)?;
    // CLI --search を渡す。`[run]` で明示されていないキーには
    // モード別既定（config::mode_defaults）が入る。明示値は常に優先。
    let mut cfg = config::load_with_mode(config_path, search)
        .with_context(|| format!("failed to load config: {}", config_path.display()))?;
    if let Some(s) = seed {
        cfg.run.seed = s; // CLI --seed で config の seed を上書き
    }
    // 金属の配位時実効半径（config `[run] metal_coord_radius`、既定 1.2 ＝ Vina と同じ）。
    // グリッドと分子内 LUT がこの値を焼き込むので、**構築より前に**書き込む必要がある。
    ist_core::scoring::set_metal_radii(
        cfg.run.metal_radii.resolve(cfg.run.metal_coord_radius),
    );
    // 対照実験の切り替え（config `[run] metal_hbond`、既定 true ＝ Vina と同じ）。
    ist_core::scoring::set_metal_hbond(cfg.run.metal_hbond);
    // 段 128 の門（config `[run] metal_hbond_all`、既定 false ＝ Vina と同じ）。
    ist_core::scoring::set_metal_hbond_all(cfg.run.metal_hbond_all);
    let mode = search.unwrap_or(cfg.run.search);

    let center = Vec3::new(cfg.r#box.center[0], cfg.r#box.center[1], cfg.r#box.center[2]);
    let size = Vec3::new(cfg.r#box.size[0], cfg.r#box.size[1], cfg.r#box.size[2]);

    let rec_scored = rec.scored_atoms();
    let mut lig = LigandModel::new(&lig_mol);
    // 分子内の 1-4 ペアの係数（config `[run] intra_14_scale`、既定 0.0 ＝ AutoDock Vina 互換）。
    lig.set_intra_14_scale(cfg.run.intra_14_scale);
    // 1-5 以降のペアの係数（config `[run] intra_15_scale`、既定 1.0 ＝ Vina と同じ）。
    lig.set_intra_15_scale(cfg.run.intra_15_scale);
    // ねじれポテンシャルの係数（config `[run] torsion_scale`、既定 0.0 ＝ 無効）。
    lig.set_torsion_scale(cfg.run.torsion_scale);
    // 1-4 の反発だけの項（config `[run] intra_14_repulsion_scale`、既定 0.0 ＝ 無効）。
    lig.set_intra_14_repulsion_scale(cfg.run.intra_14_repulsion_scale);
    lig.set_torsion_sp2_sp3(cfg.run.torsion_sp2_sp3);
    lig.set_torsion_polish_only(cfg.run.torsion_polish_only);
    lig.set_rank_by_objective(cfg.run.rank_by_objective);

    // --native 指定時のみ: 同一リガンドの参照（native/crystal）ポーズの重原子座標を RMSD 基準に使う。
    // 入力 ligand は開始構造にすぎず、native 前提は置かない。
    let native_ref: Option<Vec<Vec3>> = match native {
        Some(path) => {
            let nat_mol = pdbqt::parse_file(path)
                .with_context(|| format!("failed to parse native: {}", path.display()))?;
            let nat = LigandModel::new(&nat_mol);
            let coords = nat.reference_scored_positions();
            anyhow::ensure!(
                coords.len() == lig.n_scored(),
                "native pose has {} scored atoms but ligand has {}; they must be the same molecule",
                coords.len(),
                lig.n_scored()
            );
            Some(coords)
        }
        None => None,
    };

    // スコアリング・バックエンド（direct=SIMD 直接 / grid=Vina グリッド）。
    let use_grid = cfg.run.scoring == config::Scoring::Grid;
    let grid_lut = use_grid && grid_lut.unwrap_or(cfg.run.grid_lut);
    let scorer = if use_grid {
        let lig_types: Vec<_> = lig_mol.scored_atoms().iter().map(|a| a.xs).collect();
        Scorer::new_grid_with_lut(&rec_scored, center, size, &lig_types, cfg.run.grid_margin, grid_lut)
    } else {
        Scorer::new(&rec_scored, center, size)
    };

    let mut params =
        build_search_params(
            &cfg.run, center, size, mode, skip_cos, skip_local_override, use_grid, ranking,
        );
    warn_vina_exhaustiveness(params.kind, params.n_runs);
    // 診断トレース（--trace）: 全探索モード対応。--local-only は別経路（大域探索なし）のため無効。
    if let Some(path) = trace {
        if local_only {
            eprintln!("warning: --trace is ignored with --local-only (no global search is performed).");
        } else {
            params.trace_path = Some(path);
        }
    }

    // A-4: 探索するのは採点対象の重原子を動かす torsion だけ。ステップ数の自動決定も
    // この本数で行う（`search::dock` が渡す `free_torsions` と一致させる）。
    let n_tors_searched = lig.active_torsions().len();
    let eff_steps = if params.n_steps == 0 {
        auto_n_steps_for(
            params.kind,
            lig.n_scored(),
            n_tors_searched,
            params.tpe.step_ratio,
        )
    } else {
        params.n_steps
    };
    // まずヘッダ・入力分子・探索パラメータを（探索実行の前に）出力する。結果は探索後にまとめて出す。
    let c = cfg.r#box.center;
    let sz = cfg.r#box.size;
    print_header("dock: single-ligand docking (Vina-compatible, RMSD clustering)");
    print_molecules(receptor, rec_scored.len(), ligand, lig.n_scored());
    println!();
    println!("{:<30} : {}", "Search mode", search_mode_label(params.kind));
    println!("{:<30} : {:?}", "Scoring backend", cfg.run.scoring);
    println!("{:<30} : {}", "Grid LUT", if grid_lut { "on" } else { "off" });
    println!("{:<30} : {:.3}, {:.3}, {:.3}", "Search box center (x,y,z)", c[0], c[1], c[2]);
    println!("{:<30} : {:.3}, {:.3}, {:.3}", "Search box size (x,y,z)", sz[0], sz[1], sz[2]);
    println!("{:<30} : {}", "Receptor atoms in box", scorer.receptor_atoms());
    // 探索木の回転結合数（n_torsions＝BRANCH 数）で統一表示。ラベルは TORSDOF のまま（score と共通）。
    println!("{:<30} : {}", "Ligand torsional DOF (TORSDOF)", lig.n_torsions());
    // A-4: 探索する torsion と、採点対象の重原子を動かさないため外した torsion の本数。
    // **既定でも必ず出す。** 報告する親和性の除数（Vina の num_tors）は変えていない。
    println!(
        "{:<30} : {} searched, {} skipped (move no scored atom)",
        "Torsions in search space",
        n_tors_searched,
        lig.n_null_torsions()
    );
    println!("{:<30} : {}", "Runs", params.n_runs);
    println!(
        "{:<30} : {} ({})",
        "Steps per run",
        eff_steps,
        if params.n_steps == 0 { "auto" } else { "fixed" }
    );
    println!("{:<30} : {}", "Seed", cfg.run.seed);
    println!(
        "{:<30} : {:.3} ({} pairs, {} 1-4 pairs)",
        "Intra 1-4 scale",
        lig.intra_14_scale(),
        lig.n_intra_pairs(),
        lig.n_intra_pairs_14()
    );
    // モード別既定として注入された項目。**入ったときだけ出す**（入らない設定では無音）。
    // 何が暗黙に決まったかをログに残さないと、測定条件を誤認する。
    if !cfg.mode_defaults_applied.is_empty() {
        println!(
            "{:<30} : {}",
            "Mode defaults applied",
            cfg.mode_defaults_applied.join(", ")
        );
    }
    // 最終候補の選び方。**既定でも必ず出す。** ログだけで判別できるようにする。
    println!("{:<30} : {}", "Local-search skip", skip_local_banner(params.skip_local));
    println!("{:<30} : {}", "Pose ranking", ranking_banner(params.ranking));
    // 順位キー。**既定でも必ず出す。**
    println!(
        "{:<30} : {}",
        "Mode ranking key",
        match cfg.run.resolve_rank_key() {
            config::RankKey::Inter => "intermolecular (Vina affinity basis; default)",
            config::RankKey::InterIntra => "inter + intra (AutoDock Vina poses.sort() basis)",
            config::RankKey::Objective => "full objective (inter + box + intra + torsion)",
        }
    );
    // 1-5 ペアの係数（段 105）。**既定でも必ず出す。**
    println!(
        "{:<30} : {:.3}  ({} pairs)",
        "Intra 1-5 scale",
        lig.intra_15_scale(),
        lig.n_intra_pairs_15()
    );
    // B-1（1-4 の反発だけ）。**既定でも必ず出す。**
    println!(
        "{:<30} : {:.3}",
        "Intra 1-4 repulsion scale",
        lig.intra_14_repulsion_scale()
    );
    // 金属の配位時実効半径の表（段 110・115）。**既定でも必ず出す。**
    {
        let r = ist_core::scoring::metal_radii();
        let n_zn = rec_scored
            .iter()
            .filter(|a| matches!(a.xs, ist_core::atom_types::XsType::MetalDZn))
            .count();
        let n_other = rec_scored
            .iter()
            .filter(|a| matches!(a.xs, ist_core::atom_types::XsType::MetalD))
            .count();
        println!(
            "{:<30} : Zn-N {:.3}  Zn-O {:.3}  M-N {:.3}  M-O {:.3} A{}{}",
            "Metal coord radii",
            r.zn_n,
            r.zn_o,
            r.other_n,
            r.other_o,
            if r.is_vina_default() { "  (AutoDock Vina default)" } else { "" },
            // 段 124 で増えた欄は、既定でないものだけ並べる（既定なら何も出ない）。
            {
                let x = r.non_default_extras();
                if x.is_empty() { String::new() } else { format!("  [{x}]") }
            }
        );
        println!(
            "{:<30} : {} Zn, {} other metal{}{}",
            "Metal atoms in receptor",
            n_zn,
            n_other,
            if ist_core::scoring::metal_hbond() { "" } else { "  [metal H-bond OFF: control]" },
            if ist_core::scoring::metal_hbond_all() {
                "  [metal H-bond gate OPEN: coordination by element]"
            } else {
                ""
            }
        );
    }
    {
        // ねじれポテンシャル（A-2）。**既定でも必ず出す**（係数 0 なら寄与 0 と明記する）。
        let n_act = lig.torsion_terms().iter().filter(|t| t.is_active()).count();
        let n_null = lig
            .torsion_terms()
            .iter()
            .filter(|t| t.kind == ist_dock::torsion::TorsionKind::NoHeavyAtomMoves)
            .count();
        let _ = n_act;
        println!(
            "{:<30} : {:.3} ({} of {} torsions active, {} move no heavy atom; sp2-sp3 {}, {})",
            "Torsion potential scale",
            lig.torsion_scale(),
            lig.n_torsions_active(),
            lig.n_torsions(),
            n_null,
            if cfg.run.torsion_sp2_sp3 { "on" } else { "off" },
            if cfg.run.torsion_polish_only { "polish only" } else { "search + polish" }
        );
    }

    let (modes, evals) = if local_only {
        // 診断: 結晶（恒等）ポーズから局所最適化のみ。
        // **`score`（= 厳密分子間 + ボックス外罰則）を使う。** `intermolecular` は罰則を
        // 含まない素の値なので、衝突した結晶ポーズ（正のエネルギー）から出発すると
        // 「遠ざかる」が下り坂になり、箱外へ発散する（D-8。実測で最大 103.65 Å、
        // 座標が PDBQT の 8 桁欄を溢れて arm 全体が落ちた）。罰則は二乗で C¹ なので
        // 有限差分の最小化と整合する。2026-11-11 段 78。
        let objective = |c: &ist_dock::ligand::Conformation| {
            let pos = lig.world_coords(c);
            scorer.score(&lig.scored_atoms_at(&pos)) + lig.closure_energy(&pos)
        };
        let start = ist_dock::ligand::Conformation::identity(lig.n_torsions());
        let free = ist_dock::optimizer::all_dofs(start.dim());
        let r = lig.minimize_final(start, &free, |c, dofs| {
            ist_dock::optimizer::minimize_free_fd(c, &objective, 200, dofs)
        });
        // --local-only は探索しないので特徴量は 1 件のクラスタ扱い（大きさ 1 / run 1）。
        let pos = lig.world_coords(&r.conf);
        let atoms = lig.scored_atoms_at(&pos);
        let features = ist_dock::search::PoseFeatures {
            search_key: r.energy,
            exact_inter: scorer.intermolecular(&atoms),
            exact_intra: lig.intramolecular(&atoms, f64::INFINITY) + lig.closure_energy(&pos),
            objective: r.energy,
            cluster_size: 1,
            n_runs_hit: 1,
        };
        (
            vec![ist_dock::search::DockResult { conf: r.conf, energy: r.energy, features }],
            0u64,
        )
    } else {
        dock(&lig, &scorer, &params)
    };

    let best = &modes[0];
    // 内訳は最良モードで。
    let e_inter = best.features.exact_inter;
    let e_intra = best.features.exact_intra;
    // Vina 互換の最終スコア（affinity）= 分子間項に torsion 補正を掛けたもの。
    // 順位付け・スクリーニングはこの値を使う（生 intermolecular はサイズ依存で識別力が落ちる）。
    // num_tors は Vina 1.2 の実効回転結合数（末端基は 0.5, TORSDOF ではない）。
    let num_tors = lig_mol.num_tors_vina();
    let affinity = scoring::apply_torsion_correction(e_inter, num_tors);

    // マルチモデル PDBQT 出力（Vina 流）: 各モードを MODEL/ENDMDL で包む。
    // **各モードにスコアの REMARK を付ける。** これが無いと保存したポーズから順位の根拠を
    // 復元できず、再解析のたびに全モードを再採点する必要が出る（AutoDock Vina は
    // `REMARK VINA RESULT` を持つ）。書式は Vina 互換の 1 行＋ ist-dock 独自の内訳。
    let mut out_text = String::new();
    for (i, m) in modes.iter().enumerate() {
        let pose = pdbqt::write_pose(&lig_text, &lig.world_coords(&m.conf))?;
        let f = &m.features;
        let aff = scoring::apply_torsion_correction(f.exact_inter, num_tors);
        out_text.push_str(&format!("MODEL {}\n", i + 1));
        // 1 行目は Vina 互換（affinity, lower bound, upper bound）。ist-dock は
        // 下限/上限の推定を持たないので affinity を 3 つ並べる（Vina も --no_refine では同値）。
        out_text.push_str(&format!(
            "REMARK VINA RESULT:   {:8.3}  {:8.3}  {:8.3}\n",
            aff, aff, aff
        ));
        out_text.push_str(&format!(
            "REMARK IST AFFINITY: {:.4} kcal/mol\n",
            aff
        ));
        out_text.push_str(&format!(
            "REMARK IST INTER: {:.4}  INTRA: {:.4}  OBJECTIVE: {:.4} kcal/mol\n",
            f.exact_inter, f.exact_intra, f.objective
        ));
        out_text.push_str(&format!(
            "REMARK IST SEARCH_KEY: {:.4} kcal/mol\n",
            f.search_key
        ));
        // クラスタの統計は、順位にそれを使う ranking のときだけ書く
        // （vina / polish はエネルギーだけで決めるので根拠にならない）。
        if params.ranking.uses_cluster_stats() {
            out_text.push_str(&format!(
                "REMARK IST CLUSTER_SIZE: {}  RUN_HITS: {}\n",
                f.cluster_size, f.n_runs_hit
            ));
        }
        out_text.push_str(&format!("REMARK IST RANKING: {}\n", ranking_tag(params.ranking)));
        if let Some(nat) = &native_ref {
            out_text.push_str(&format!(
                "REMARK IST RMSD_TO_NATIVE: {:.3} A\n",
                geometry::rmsd(&lig.scored_positions(&m.conf), nat)
            ));
        }
        out_text.push_str(&pose);
        out_text.push_str("ENDMDL\n");
    }
    let out_path = out.map(PathBuf::from).unwrap_or_else(|| {
        let stem = ligand.file_stem().and_then(|s| s.to_str()).unwrap_or("ligand");
        ligand.with_file_name(format!("{stem}_ist_out.pdbqt"))
    });
    std::fs::write(&out_path, out_text)?;

    // ここから結果（パラメータ類は上で出力済み）。
    // ここから結果。ラベル幅はパラメータブロックと揃える。
    println!();
    println!("{:<30} : {:.4}", "Affinity (Vina, kcal/mol)", affinity);
    println!("{:<30} : {:.4} kcal/mol", "Intermolecular energy", e_inter);
    println!("{:<30} : {:.4} kcal/mol", "Intramolecular energy", e_intra);
    // モードの順位キーは inter（=affinity 基準）。目的関数値は inter+intra で別途表示（箱内 box=0）。
    println!("{:<30} : {:.4} kcal/mol", "Total (objective)", e_inter + e_intra);
    println!(
        "{:<30} : {} ({} /run)",
        "Energy evals",
        evals,
        evals / params.n_runs.max(1) as u64
    );
    println!("{:<30} : {}", "Modes (RMSD-clustered)", modes.len());
    // --native 指定時のみ各モードに rmsd_to_native を併記。
    for (i, m) in modes.iter().enumerate() {
        let inter = scorer.intermolecular(&lig.scored_atoms(&m.conf));
        let aff = scoring::apply_torsion_correction(inter, num_tors);
        match &native_ref {
            Some(nat) => {
                let rm = geometry::rmsd(&lig.scored_positions(&m.conf), nat);
                println!(
                    "  mode {:2}  affinity={:8.4}  inter={:8.4}  rmsd_to_native={:6.3} Å",
                    i + 1,
                    aff,
                    inter,
                    rm
                );
            }
            None => {
                println!("  mode {:2}  affinity={:8.4}  inter={:8.4}", i + 1, aff, inter);
            }
        }
    }
    // 出力ファイル情報は 1 行空けて区切る。
    println!();
    println!("{:<30} : {}", "Output poses", out_path.display());
    Ok(())
}

/// `--metal-radii "zn_n=0.70,zn_s=0.32"` を解析する。
/// 土台は `--metal-coord-radius`（受容原子の 4 欄だけに効く。段 112〜114 の互換）。
/// 段 124 で打ち消しの無い相手（`zn_ndon` など 10 欄）を追加した。
fn parse_metal_radii(uniform: f64, spec: &str) -> Result<ist_core::scoring::MetalRadii> {
    let mut r = ist_core::scoring::MetalRadii::acceptors_only(uniform);
    for item in spec.split(',').map(str::trim).filter(|x| !x.is_empty()) {
        let (k, v) = item
            .split_once('=')
            .with_context(|| format!("--metal-radii の項が 'key=value' でない: {item}"))?;
        let x: f64 = v
            .trim()
            .parse()
            .with_context(|| format!("--metal-radii の値が数値でない: {item}"))?;
        match k.trim() {
            "zn_n" => r.zn_n = x,
            "zn_o" => r.zn_o = x,
            "other_n" => r.other_n = x,
            "other_o" => r.other_o = x,
            // 段 124: 水素結合項が入らない相手（打ち消しの無い反発）。
            "zn_ndon" => r.zn_ndon = x,
            "zn_s" => r.zn_s = x,
            "zn_f" => r.zn_f = x,
            "zn_c" => r.zn_c = x,
            "zn_p" => r.zn_p = x,
            "other_ndon" => r.other_ndon = x,
            "other_s" => r.other_s = x,
            "other_f" => r.other_f = x,
            "other_c" => r.other_c = x,
            "other_p" => r.other_p = x,
            other => anyhow::bail!(
                "--metal-radii の未知の組 '{other}'（zn_n / zn_o / other_n / other_o / \
                 zn_ndon / zn_s / zn_f / zn_c / zn_p / other_ndon / other_s / other_f / \
                 other_c / other_p のいずれか）"
            ),
        }
    }
    Ok(r)
}

/// 固定ポーズの Vina 互換スコアを評価して出力する。
fn cmd_score(
    receptor: &PathBuf,
    ligand: &PathBuf,
    intra_14_scale: f64,
    intra_15_scale: f64,
    torsion_scale: f64,
    intra_14_repulsion_scale: f64,
    metal_coord_radius: f64,
    metal_radii_spec: &str,
) -> Result<()> {
    // 金属の配位時実効半径の表（既定 1.2 ＝ Vina と同じ）。**採点より前に**書き込む。
    ist_core::scoring::set_metal_radii(parse_metal_radii(metal_coord_radius, metal_radii_spec)?);
    let rec = pdbqt::parse_file(receptor)
        .with_context(|| format!("failed to parse receptor: {}", receptor.display()))?;
    let lig = pdbqt::parse_file(ligand)
        .with_context(|| format!("failed to parse ligand: {}", ligand.display()))?;

    let rec_atoms = rec.scored_atoms();
    let lig_atoms = lig.scored_atoms();

    let terms = intermolecular_terms(&lig_atoms, &rec_atoms);
    let e_inter = terms.weighted_sum();
    // 回転結合数は 3 つの別物があるので**全部を別の名前で出す**（段 42 で取り違えたため）。
    //   n_torsions  … 探索木の BRANCH 数（探索の自由度。dock と共通の表示）
    //   TORSDOF     … PDBQT の TORSDOF 行の名目値
    //   num_tors    … Vina 1.2 の実効回転結合数（**affinity の除数に使うのはこれ**）
    let mut model = LigandModel::new(&lig);
    model.set_intra_14_scale(intra_14_scale);
    model.set_intra_15_scale(intra_15_scale);
    model.set_torsion_scale(torsion_scale);
    model.set_intra_14_repulsion_scale(intra_14_repulsion_scale);
    let n_rot = model.n_torsions();
    let num_tors = lig.num_tors_vina();
    // 分子内エネルギー（上限なし＝厳密）。AutoDock Vina の `--score_only` の
    // "(2) Final Total Internal Energy" と**定義が一致しているかを外から確かめるため**に出す
    // （段 88。vina モードの忠実さの検証に使う）。採点そのものには影響しない。
    let e_intra = model.intramolecular(&lig_atoms, f64::INFINITY) + model.closure_energy(model.ref_coords());
    let affinity = scoring::apply_torsion_correction(e_inter, num_tors);

    print_header("score: Vina-compatible scoring of a fixed pose (no search)");
    print_molecules(receptor, rec_atoms.len(), ligand, lig_atoms.len());
    println!();
    // 分子間項テーブル（列は空白区切りでパースしやすく整列）。
    println!("{:<12} {:>12} {:>12}", "TERM", "RAW_SUM", "WEIGHTED");
    let row = |name: &str, raw: f64, weight: f64| {
        println!("{name:<12} {raw:>12.5} {:>12.5}", weight * raw);
    };
    row("Gauss1", terms.gauss1, scoring::W_GAUSS1);
    row("Gauss2", terms.gauss2, scoring::W_GAUSS2);
    row("Repulsion", terms.repulsion, scoring::W_REPULSION);
    row("Hydrophobic", terms.hydrophobic, scoring::W_HYDROPHOBIC);
    row("HBond", terms.hbond, scoring::W_HBOND);
    println!();
    println!("Intermolecular energy (ligand-receptor) : {e_inter:.5} kcal/mol");
    println!("Intramolecular energy (ligand internal) : {e_intra:.5} kcal/mol");
    println!("Intra pairs (>=1-5 / 1-4)               : {} / {}",
             model.n_intra_pairs(), model.n_intra_pairs_14());
    println!("Intra 1-4 scale                         : {:.3}", model.intra_14_scale());
    println!("Intra 1-5 scale                         : {:.3}", model.intra_15_scale());
    println!("Intra 1-4 repulsion-only scale          : {:.3}",
             model.intra_14_repulsion_scale());
    // 金属の配位時実効半径（段 110）。**既定でも必ず出す。**
    {
        let is_metal = |x: &ist_core::scoring::ScoredAtom| {
            ist_core::scoring::metal_is_zn(x.xs).is_some()
        };
        let n_metal_rec = rec_atoms.iter().filter(|a| is_metal(a)).count();
        let n_metal_lig = lig_atoms.iter().filter(|a| is_metal(a)).count();
        let n_zn = rec_atoms
            .iter()
            .chain(lig_atoms.iter())
            .filter(|a| ist_core::scoring::metal_is_zn(a.xs) == Some(true))
            .count();
        let r = ist_core::scoring::metal_radii();
        println!(
            "Metal coord radii (A)                   : Zn-N {:.3}  Zn-O {:.3}  M-N {:.3}  M-O {:.3}{}{}",
            r.zn_n, r.zn_o, r.other_n, r.other_o,
            if r.is_vina_default() { "  (Vina default)" } else { "" },
            {
                let x = r.non_default_extras();
                if x.is_empty() { String::new() } else { format!("  [{x}]") }
            }
        );
        println!(
            "Metal atoms                             : {} in receptor, {} in ligand ({} of them Zn)",
            n_metal_rec, n_metal_lig, n_zn
        );
    }
    // ねじれポテンシャル（A-2）。入力ポーズ＝参照ポーズなので torsion はすべて 0。
    {
        let conf = ist_dock::ligand::Conformation::identity(model.n_torsions());
        let n_act = model.torsion_terms().iter().filter(|t| t.is_active()).count();
        let n_null = model
            .torsion_terms()
            .iter()
            .filter(|t| t.kind == ist_dock::torsion::TorsionKind::NoHeavyAtomMoves)
            .count();
        println!("Torsion potential energy                : {:.5} kcal/mol",
                 model.torsional(&conf));
        println!("Torsion potential scale                 : {:.3}", model.torsion_scale());
        println!("Torsions active / total / null          : {n_act} / {} / {n_null}",
                 model.n_torsions());
    }
    println!("Ligand rotatable bonds (n_torsions)     : {n_rot}");
    println!("Ligand TORSDOF record                   : {}", lig.torsdof);
    println!("Vina effective num_tors (affinity divisor): {num_tors}");
    println!("Estimated Free Energy of Binding        : {affinity:.5} kcal/mol");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_lut_override_for_dock_and_screen() {
        for cmd in ["dock", "screen"] {
            let args = ["ist-dock", cmd, "run.toml", "receptor.pdbqt", "input"];
            for (extra, expected) in [
                (&[][..], None),
                (&["--grid-lut", "on"][..], Some(true)),
                (&["--grid-lut", "off"][..], Some(false)),
            ] {
                let cli = Cli::try_parse_from(args.into_iter().chain(extra.iter().copied())).unwrap();
                match cli.command {
                    Command::Dock { grid_lut, .. } | Command::Screen { grid_lut, .. } => {
                        assert_eq!(grid_lut, expected);
                    }
                    _ => unreachable!(),
                }
            }
            assert!(Cli::try_parse_from(args.into_iter().chain(["--grid-lut", "typo"])).is_err());
        }
    }
}
