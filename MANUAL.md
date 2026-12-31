# MANUAL.md — IST-Dock 利用マニュアル

**対象は v1.1.7 ベースの `augmented` ブランチ**。バージョンは `ist-dock --version`、
追加コマンドは `ist-dock augmented --help` で確認できる。同一骨格の類縁体から候補を絞る場合は
[§2.5 `augmented`](#augmented) を参照。**v1.0.x の設定ファイルはそのままでは読めない**
（探索モード名と局所探索スキップの指定が変わり、`[run]` の未知キーがエラーになった）。
v1.0.x からの移行は §3「`[run]` パラメータと既定値」の `search` / `skip_local` /
`skip_cos` を参照。

v1.1.7 では、`dock` と `screen` の TPE で、良い観測から作った混合分布の逆累積分布関数
（逆 CDF）を表引きして候補を生成する。候補数と密度比による選択方法は変わらない。
近似と乱数の消費順の変更により、同じシードでも v1.1.6 と探索経路や出力ポーズが異なる場合がある。

v1.1.6 では、探索時の分子内エネルギーと力の計算を既定設定向けに高速化した。
`hunt_cap = 10.0`、`intra_14_scale = 0.0`、`intra_15_scale = 1.0` のすべてを
満たす場合に自動で適用する。いずれかを変更した場合は従来の計算を使う。

v1.1.5 では TPE の全候補を従来と同じ順序で生成し、選択指標の合計が最初に −∞ となった
候補を採用する。その後の候補の密度計算を省く。乱数の消費順と同点時の採用順は変わらない。

v1.1.4 では三線形補間と剛体回転の演算順が変わったため、同じ乱数シードでも
v1.1.3 と探索経路や出力ポーズが異なる場合がある。結果を再現する際はバージョンも揃える。

IST-Dock は、機械学習を使わず幾何・物理化学計算で行う高速・決定論的な分子ドッキング/スクリーニング
エンジン（Rust 実装）。AutoDock Vina 互換のスコア関数を用いる。本書はビルド方法と、`ist-dock` バイナリ
（`score`/`dock`/`screen`/`pack`/`augmented`）・前処理スクリプトの使い方を示す。

---

## 1. ビルド

```sh
cargo build --release        # 最適化ビルド（推奨）
cargo test                   # 単体テスト
cargo clippy --all-targets   # lint（警告ゼロを維持）
```

生成物: `./target/release/ist-dock`。

- Rust は stable で可（SIMD は `wide` クレートで stable のまま）。workspace `rust-version = "1.92"`。
- リポジトリ内で Cargo を実行すると、`.cargo/config.toml` により x86-64 向けのビルドとテストは **`x86-64-v3`**（AVX2、FMA など）を既定にする。Apple Silicon などの ARM 向けにはこの設定を適用しない。

### 1.1 CPU に応じたビルド

**実行先の CPU が x86-64-v3 に対応していることを確認する。** v3 バイナリには実行時の自動切り替えがない。非対応 CPU では `Illegal instruction` で終了することがある。ビルド用マシンが非対応の場合も、依存クレートのビルドスクリプトなどで同様の問題が起こりうる。

旧 CPU や複数世代の x86-64 マシンに配布する場合は、以下のように baseline を指定する。

```sh
RUSTFLAGS="-C target-cpu=x86-64" cargo build --release
RUSTFLAGS="-C target-cpu=x86-64" cargo test
```

ビルドしたマシン専用に最適化する場合は `RUSTFLAGS="-C target-cpu=native" cargo build --release` を使える。
`RUSTFLAGS` を設定するとリポジトリの `rustflags` は置き換わる。別のフラグと v3 を併用する場合は `-C target-cpu=x86-64-v3` も明示する。

CPU 向けの最適化を変えると、特に `scoring="direct"` の f32 演算で丸め差が生じ、結果が変わることがある。再現実験ではバージョン、乱数 seed とともにビルド設定も記録する。

---

## 2. コマンド

### 2.1 `score` — 固定ポーズのスコア評価

```sh
./target/release/ist-dock score <receptor.pdbqt> <ligand.pdbqt>
```

入力ポーズ（ligand.pdbqt の座標）をそのまま Vina 互換スコアで採点。探索しない。出力例:

```
# IST-Dock  v1.1.7 (git <build hash>)
# score: Vina-compatible scoring of a fixed pose (no search)
Receptor : receptor.pdbqt  (7895 atoms scored)
Ligand   : pose1.pdbqt  (11 atoms scored)

TERM              RAW_SUM     WEIGHTED
Gauss1           60.05386     -2.13666
Gauss2          821.21634     -4.23419
Repulsion         3.23156      2.71530
Hydrophobic       0.00000     -0.00000
HBond             5.99654     -3.52260

Intermolecular energy (ligand-receptor) : -7.17815 kcal/mol
Intramolecular energy (ligand internal) : 0.13533 kcal/mol
Intra pairs (>=1-5 / 1-4)               : 9 / 7
Intra 1-4 scale                         : 0.000
Intra 1-5 scale                         : 1.000
Intra 1-4 repulsion-only scale          : 0.000
Metal coord radii (A)                   : Zn-N 1.200  Zn-O 1.200  M-N 1.200  M-O 1.200  (Vina default)
Metal atoms                             : 0 in receptor, 0 in ligand (0 of them Zn)
Torsion potential energy                : 0.00000 kcal/mol
Torsion potential scale                 : 0.000
Torsions active / total / null          : 0 / 1 / 0
Ligand rotatable bonds (n_torsions)     : 1
Ligand TORSDOF record                   : 1
Vina effective num_tors (affinity divisor): 1
Estimated Free Energy of Binding        : -6.78169 kcal/mol
```

- 先頭2行はヘッダ（全コマンド共通）: `# IST-Dock vX.Y.Z (git <hash>)`（版＋ビルド時 git ハッシュ。`-dirty`=未コミット変更あり）＋コマンド概要。
- `TERM` テーブルは各 Vina 項の `RAW_SUM`（重み付け前の生和）と `WEIGHTED`（重み積）。
- `Intermolecular energy (ligand-receptor)` が `vina --score_only` の "Ligand - Receptor" と一致（検証ゲート, 差<1e-2）。
- `Ligand torsional DOF (TORSDOF)` は探索木の回転結合数（BRANCH 数）。標準前処理なら PDBQT の TORSDOF 行と一致する。
- `Estimated Free Energy of Binding` = 構造補正 `e_inter/(1+0.05846·num_tors)`。`num_tors` は末端基を 0.5 換算した**実効**回転結合数（Vina 1.2 準拠。表示の TORSDOF とは一般に近いが別量）。

### 2.2 `dock` — 単一リガンドのドッキング

```sh
./target/release/ist-dock dock <run.toml> <receptor.pdbqt> <ligand.pdbqt> [--native NATIVE.pdbqt] [--out OUT.pdbqt] [--local-only] [--search MODE] [--grid-lut on|off] [--trace TRACE.tsv]
```

| 引数 | 説明 |
|---|---|
| `run.toml` | TOML 設定（§3、位置引数・必須）。探索ボックス必須。 |
| `receptor.pdbqt` | 受容体（剛体）。 |
| `ligand.pdbqt` | ドッキングする入力（開始）構造。**native 前提は置かない**（再ドッキング検証の参照は `--native` で渡す）。 |
| `--native <PDBQT>` | 同一リガンドの参照（native/結晶）ポーズ。**指定時のみ**各モードに `rmsd_to_native` を出力（再ドッキング検証用）。原子数が入力と一致しないとエラー。 |
| `-o, --out` | 出力ポーズ PDBQT（既定: `<ligand>_ist_out.pdbqt`）。 |
| `--local-only` | 診断用。大域探索せず入力ポーズから局所最適化のみ。 |
| `--search <tpe\|drift\|vina>` | 探索アルゴリズムを上書き（config `search` より優先）。**`tpe`=既定**（共有 TPE の低予算プリセット, n_runs=1。dock/screen 共通）/ `drift`=ドリフト鎖 ILS（旧称 `standard`, 後方互換で受理）/ `vina`=Vina 忠実 MC。 |
| `--grid-lut <on\|off>` | グリッド構築でガウス項の近似表を使うかを指定する。`[run] grid_lut` より優先。既定は `off`。 |
| `--skip-local <false\|qvina2\|tpe_rigid>` | 局所探索スキップの方式を上書き（config `skip_local` より優先）。`false`=しない / `qvina2`=全リガンド / `tpe_rigid`=剛直リガンドのみ（`tpe` 専用）。 |
| `--trace <TSV>` | **診断用**: 探索の全ステップを TSV 出力（全モード対応, §2.2.1）。探索結果には無影響・決定論維持。`--local-only` では無効。 |
| `--skip-cos <f64>` | 局所探索スキップの勾配方向一致閾値（cos）を上書き。**全探索モード共通**。高い=保守的（スキップ少）、低い=攻める（スキップ多）。省略時は config `skip_cos`（既定 0.90）。旧名 `--qvina-cos` も受理。**マイナーオプションのため `--help` には非表示**（機能は有効）。 |

出力（stdout）例:

出力は「ヘッダ → 入力分子 → 探索パラメータ → （空行）→ 結果 → （空行）→ 出力ファイル」の順:

```
# IST-Dock  v1.1.7 (git <build hash>)
# dock: single-ligand docking (Vina-compatible, RMSD clustering)
Receptor : receptor.pdbqt  (1920 atoms scored)
Ligand   : ligand.pdbqt  (18 atoms scored)

Search mode                    : TPE
Scoring backend                : Grid
Grid LUT                       : off
Search box center (x,y,z)      : 68.316, 35.111, 19.715
Search box size (x,y,z)        : 16.500, 14.250, 12.750
Receptor atoms in box          : 1047
Ligand torsional DOF (TORSDOF) : 5
Torsions in search space       : 2 searched, 3 skipped (move no scored atom)
Runs                           : 1
Steps per run                  : 1554 (auto)
Seed                           : 42
Intra 1-4 scale                : 0.000 (49 pairs, 22 1-4 pairs)
Mode defaults applied          : n_runs = 1, n_pool_modes = 40
Pose ranking                   : polish (cluster first, polish survivors, re-rank; default)
Mode ranking key               : intermolecular (Vina affinity basis; default)
Intra 1-5 scale                : 1.000  (24 pairs)
Intra 1-4 repulsion scale      : 0.000
Metal coord radii              : Zn-N 1.200  Zn-O 1.200  M-N 1.200  M-O 1.200 A  (AutoDock Vina default)
Metal atoms in receptor        : 0 Zn, 1 other metal
Torsion potential scale        : 0.000 (1 of 5 torsions active, 3 move no heavy atom; sp2-sp3 on, search + polish)

Affinity (Vina, kcal/mol)      : -8.0219
Intermolecular energy          : -9.6632 kcal/mol
Intramolecular energy          : 0.0646 kcal/mol
Total (objective)              : -9.5987 kcal/mol
Energy evals                   : 136040 (136040 /run)
Modes (RMSD-clustered)         : 8
  mode  1  affinity= -8.0219  inter= -9.6632
  mode  2  affinity= -7.8657  inter= -9.4752
  mode  3  affinity= -7.6338  inter= -9.1958
  mode  4  affinity= -6.9891  inter= -8.4192
  mode  5  affinity= -6.8960  inter= -8.3069
  mode  6  affinity= -6.1683  inter= -7.4304
  mode  7  affinity= -6.1423  inter= -7.3991
  mode  8  affinity= -5.1598  inter= -6.2155

Output poses                   : out.pdbqt
```

`--native NATIVE.pdbqt` を付けると各モード行の末尾に参照ポーズからの RMSD が付く:

```
  mode  1  affinity= -8.0219  inter= -9.6632  rmsd_to_native= 5.313 Å
```

`Mode defaults applied` の行は、`[run]` で明示されていないキーに入った**モード別の既定**
（§3「モード別の既定値」）を示す。何が暗黙に決まったかが残るので、測定条件を誤認しない。
明示したキーはこの行に出ない（明示値が常に優先される）。モード別既定が 1 つも入らない
設定では、この行自体が出ない。

`Mode ranking key` の行は `rank_key`（§3）の実効値を表示する。`Modes (RMSD-clustered)` は
最終出力の件数で、上限は `n_output_modes`（既定 9）。ここが 9 を下回るのは、精密化後の
再クラスタ（`cluster_rmsd` 2.0 Å）でポーズが畳まれるためである。上の例が 8 件なのは
`tpe` のモード別既定 `n_pool_modes = 40` で保持が広がった結果で、同じ系・同じ seed を
`n_pool_modes = 9` で走らせると **2 件**になる（`Affinity` は −6.7854 で変わらない。
保持の広さは最良ポーズを動かさず、モードの数だけを変える）。

- **パラメータ→結果の順**: `Search mode`〜`Seed` は実行前に確定するパラメータ、空行以降が結果。
- **`Receptor atoms in box`** はドッキング時に探索ボックス近傍へプルーニングした受容体原子数（`score` の全採点原子数とは異なる。`Receptor` 行の括弧内は全採点原子数）。
- **`Affinity (Vina)`** = torsion 補正後の Vina 互換最終スコア（`inter/(1+0.05846·num_tors)`）。**順位付け・
  スクリーニングはこの値を使う**（生 intermolecular はサイズ依存で識別力が落ちる）。
- `Energy evals` = 探索のエネルギー評価回数（探索モード間の仕事量を比較する診断値）。
- **`rmsd_to_native`** は `--native` 指定時のみ各モードに併記（最良モードの重原子 RMSD vs 参照ポーズ。再ドッキング検証用・対称性補正なし）。未指定なら `affinity`/`inter` のみ。
- 出力 PDBQT は **マルチモデル**（`MODEL n` / `ENDMDL`、Vina 流）。mode 1 が最良。

#### 2.2.1 探索トレース `--trace`（診断用・全モード対応）
`--trace <TSV>` で探索の全ステップを TSV 出力する（全モード）。1 ステップに複数行出る
（生成点・局所最適化後など、`phase` 列で区別）。**探索結果には影響しない**（トレースの
エネルギー評価は別カウンタで rng も消費しないので、有無でスコアはビット一致）。
`--local-only` では無効。列:

| 列 | 区分 | 意味 |
|---|---|---|
| `run` | 汎用 | 独立 run のインデックス（TPE 共有モードは 0）。 |
| `step` | 汎用 | run 内のステップ/提案インデックス。 |
| `energy` | 汎用 | その点の探索目的値（inter+intra, hunt_cap 付, kcal/mol）。 |
| `pos_x/y/z` | 汎用 | リガンド root 重心の**絶対**座標（Å）。 |
| `rot_x/y/z` | 汎用 | **絶対**配向（scaled-axis, rad）。 |
| `torsions` | 汎用 | free torsion の**絶対**角（rad, `;` 区切り）。並び順はヘッダの `# TORSION k ...` に対応（下記）。 |
| `phase` | 依存 | 生成源。MC(`drift`/`vina`)=`start`/`mutate`/`skip`/`bfgs`、TPE=`warmup`/`model`/`coverage`/`skip`/`bfgs`/`chain`。`skip` は局所最適化を省いた候補、`chain` は追加探索の各歩。 |
| `greater_active` | 依存 | TPE `model` 行のみ 0/1（1=g(x) 活性＝観測 27 個以上で exploration 有効）。他は `-`。 |
| `accepted` | 依存 | MC `bfgs` 行のみ Metropolis 受理 0/1。他は `-`。 |

**探索ボックス（ヘッダ）**: ヘッダに探索ボックスも出力する（絶対座標 `pos_*` の探索範囲＝config `[box]` と同義）:
```
# BOX center 7.2880 6.2080 23.0460 size 18.0000 17.2500 18.7500
```
`center`=箱の中心、`size`=各辺長(Å)。

**torsion → ligand.pdbqt 対応（ヘッダ）**: `torsions` 列は内部フラグメント木の順で、そのままでは外部ツールで
構造再生できない。そこでヘッダに各列の対応を出力する:
```
# torsions column order maps to these ligand.pdbqt rotatable bonds:
# TORSION 1 serials 7-11 atoms N7-C17
# TORSION 2 serials 11-12 atoms C17-C18
...
```
`TORSION k` が `torsions` 列の k 番目（1 始まり）に対応し、`serials A-B` は ligand.pdbqt の `BRANCH A B` 行
（回転結合の 2 原子 serial）、`atoms` はその原子名。角度は参照（入力）ポーズからの絶対 torsion(rad)。これで
各 torsion 値がどの回転結合の回転角かを一意に対応付けて構造を再生できる。

### 2.3 `screen` — ライブラリのスクリーニング

```sh
./target/release/ist-dock screen <run.toml> <receptor.pdbqt> <library.toml|library.bin> \
    [--out ranking.tsv] [--poses-out poses.pdbqt --top N] [--pin-threads] [--search MODE] [--grid-lut on|off]
```

単一受容体に対しライブラリ全分子をドッキングする。既定ボックスのグリッドは 1 度だけ構築して共有する。
`--grid-lut on` / `--grid-lut off` は共有グリッドとクラスタごとの個別グリッドの両方に適用する。
ライブラリは TOML マニフェスト（小規模・デバッグ）か `pack` 済みバイナリ（`.bin`、大規模・memmap streaming）。
オプション:
`--search`（dock と同じ。seed 探索に適用）・`--poses-out`（上位 `--top` をマルチモデル PDBQT 出力）・
`--pin-threads`（ワーカを物理コアへピン留め、Linux）。並列度は `RAYON_NUM_THREADS`。

**ライブラリの作り方で 2 通りの使い方がある**:

| | (A) クラスタリングして使う（§2.3.1） | (B) そのまま使う＝平坦/singleton（§2.3.2） |
|---|---|---|
| 対象 | congeneric シリーズ（共通スキャフォールド） | 多様な化合物ライブラリ（クラスタリング不要） |
| 各分子の扱い | seed＋MCS コア共有の子分子群 | 1 分子 = 1 クラスタ（子なし・全自由度） |
| 計算 | seed 1回 dock ＋ 子の核固定配置（Phase 1-3） | 各分子を独立に完全ドッキング（=`dock` と同一） |
| グリッド | クラスタが pocket を持たなければ共有 | 全 singleton が [box] 共有＝1回構築で再利用 |

いずれも出力はランキング TSV（既定 `<library と同ディレクトリ>/ranking.tsv`）。列:
`Rank, Compound_ID, Cluster_ID, Total_Score, VdW_Energy, Electrostatic_Energy, Target_Protein_State_ID`。
`Total_Score` は torsion 補正後 affinity（Vina 互換）で昇順ランク。`--poses-out` 指定時は上位 `--top` 件を
マルチモデル PDBQT（各 MODEL に `REMARK Rank/Compound/Cluster/Score/Role`）で出力。stdout にサマリ
（クラスタ数・棄却数・スキップした子数・採点分子数）。

> **堅牢性**: TOML ライブラリのロードは**寛容**で、解釈不能なリガンド（元素すら推定できない原子・不正 PDBQT）は
> **全体を止めずスキップして継続**する（10M 規模で 1 件が全ランを落とさない）。スキップ件数はサマリの
> `ligands skipped(parse)` に出し、詳細（Cluster_ID/Compound_ID/Reason）を `skipped.tsv`（ランキングと同ディレクトリ）
> に記録する。単発 `dock`/`score` は 1 分子を意図的に渡す用途のため、解釈不能な原子は明確にエラーにする。

#### 2.3.1 クラスタライブラリを使う場合（scaffold 再利用）

**用途**: 共通コアを持つ congeneric シリーズ。代表 seed を 1 回ドッキングし、子分子はそのコアへ重ねるだけで
探索を共有・削減する。クラスタ（代表 seed ＋ MCS コアを共有する子分子群）単位で処理する:
- **Phase 1**: seed をドッキングし、結合が悪い（目的関数 > `prune_threshold`）クラスタは**子を全スキップ**（一括棄却）。
- **Phase 2/3**: 生存クラスタの各子を、seed の docked コアへ剛体重ね合わせ→R 基 torsion を局所最適化。

マニフェストは `[[cluster]]` に `seed`（`core_atoms` 非空）と `[[cluster.child]]`（seed と 1:1 同順のコア）を持つ
（§3 の「クラスタライブラリ・マニフェスト」）。`tools/preprocess/build_library.py` で生成する（§5.1）。

> 注意: 子は seed コアへ剛体で重ねる前提なので、共通コアを共有しない分子が多いライブラリには向かない。
> その場合は §2.3.2 の平坦/singleton を使う。

#### 2.3.2 クラスタリングせずそのまま使う場合（平坦/singleton スクリーニング）

多様な化合物を全件ドッキングする場合。各リガンドを **1 クラスタ（seed のみ・children なし・
`core_atoms` 空＝全自由度ドッキング）** にする。`dock` と**ビット一致**の探索・スコアで、
pocket を書かず `[box]` を共有するのでグリッドは 1 度だけ構築される。

**ヘルパ `tools/ist_screening.py`** が受容体＋リガンドディレクトリからこの singleton ライブラリを生成し `screen`
を実行する（マニフェストを手書きしなくてよい）:

```sh
python3 tools/ist_screening.py <receptor.pdbqt> <ligand_dir> \
    [--n_dockings N] [--clean] [--center X Y Z] [--size S] \
    [--search MODE] [--n_runs N] [--seed S] [--prune_threshold T] [--workdir DIR] [--out PATH] [--bin PATH]
```

| オプション | 既定 | 説明 |
|---|---|---|
| `receptor` / `ligand_dir` | — | 第1=受容体 PDBQT、第2=リガンド PDBQT（`*.pdbqt`）のディレクトリ。 |
| `--n_dockings N` | 全件 | **ファイル名昇順で先頭 N 件**のみ処理。 |
| `--clean` | off（保持） | **指定時のみ**中間ファイル（`run.toml`/`library.toml`）を削除。ランキング TSV は常に残す。 |
| `--center X Y Z` | リガンド重心の平均 | 共有ボックス中心。省略時は対象リガンド群の重心平均を自動採用。 |
| `--size S` | 22.5 | ボックス一辺（Å）。 |
| `--search MODE` | `tpe` | 探索モード（`tpe`/`drift`/`vina`）。 |
| `--skip_local V` | モード別 | 局所探索スキップ（`false`/`qvina2`/`tpe_rigid`）。 |
| `--n_runs N` | モード既定 | 1 リガンドあたり独立 run 数（速度/精度トレード）。 |
| `--prune_threshold T` | `1e9`（全件出力） | seed エネルギー > T を除外。ヒットのみ欲しければ `0.0` 等。 |
| `--workdir` / `--out` / `--bin` | `./ist_screening_out` / `<workdir>/ranking.tsv` / `target/release/ist-dock` | 中間・出力・バイナリのパス。 |

- 入力 glob は `dock` の既定出力 `*_ist_out.pdbqt` を**自動除外**（同一 dir に dock 出力が混在しても再ドッキングしない）。
- **共有ボックスは全リガンドが同一ポケット付近にある前提**。中心が不適切なら `--center` で明示すること。
- 手書きで済ませる場合の singleton マニフェスト（`pocket_center/size` を書かず `[box]` 共有）:
  ```toml
  [[cluster]]
  id = "sng_0"
  [cluster.seed]
  compound_id = "mol1"
  pdbqt = "mol1.pdbqt"     # 相対パス（マニフェスト基準）または絶対パス
  core_atoms = []           # 空＝全自由度ドッキング（＝dock と同一）
  ```

### 2.4 `pack` — クラスタライブラリのバイナリ化

```sh
./target/release/ist-dock pack <manifest.toml> <out.bin>
```

`screen` 用の TOML マニフェスト（クラスタ・seed/child の PDBQT 参照）を、memmap で読める単一バイナリ
（serde+bincode）に変換する。`screen` に `.bin` を渡すとクラスタ単位で遅延デコードし、全 RAM ロードを
回避できる（大規模ライブラリ向け）。TOML 直読みと出力はビット一致。

---

<a id="augmented"></a>

### 2.5 `augmented` — 同一骨格の代表ポーズを利用する高速スクリーニング

系列ごとに少数の代表をドッキングし、類縁化合物へ複数のポーズを転写する。各分子でコアも含めた局所探索を行い、通常法と同じ関数で採点する。近似するのは探索過程。上位候補の最終比較には `--redock-out` を使える。既存の `screen` の動作は変わらない。

#### 入力の準備

前処理には Python 3.10 以上、NumPy、RDKit が必要。3D 座標を持つ Meeko 形式の PDBQT と系列 ID を用意する。既存のドッキングスコアは不要。`augmented` はマニフェストから受容体と探索ボックスを読み取るため、`run.toml` は使わない。

例えば `library/mols.tsv` に、同一系列の 2 件を次のようにタブ区切りで記入する。

```text
cid	core_id	pdbqt
101	7	mols/101.pdbqt
102	7	mols/102.pdbqt
```

次はリポジトリのルートから Linux で 20 CPU 以内に制限して実行する例。使用可能な CPU 番号に合わせて `0-19` を調整する。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=20
taskset -c 0-19 python tools/prepare_augmented.py \
    --library library --target receptor --out analogs.tsv --jobs 20
```

- `library/mols.tsv` は見出し付き TSV。必要な列は一意の整数 `cid`、同一骨格を表す整数 `core_id`、リガンドの `pdbqt` パス（library 基準または絶対パス）。ID は符号なし 64 bit。系列が別ファイルなら `--groups ids.tsv`（`cid`, `core_id` 列）で全件分を指定し、`mols.tsv` の `core_id` を省略できる。`--core-id 7` のように一系列だけを抽出できる。
- Meeko の `REMARK SMILES` と `REMARK SMILES IDX` が必要。非環の末端を順次除去して得た環とリンカーについて、系列内で元素と結合の有無が一致することを検査する。非環状分子と、環の元素組成や接続が変わる系列は対象外。SMILES と PDBQT の対応から重原子を識別し、水素と閉環用ダミーを除く。
- `receptor/` に `receptor.pdbqt` と `info.json` を置く。後者は `{"center":[22.087,16.208,31.753],"box_size":[18.75,18.0,13.5]}` の形式で Å 単位。マニフェストには受容体、ボックスとリガンドの絶対パスが入るため、移動・変更した場合は再生成する。
- 前処理の `--seed` は代表選択用（既定 20261229）。系列の最大 384 分子を標本に、キラリティー込みの Morgan 指紋（半径 2、2048 bit）の最近傍 Tanimoto 類似度の総和を貪欲に最大化する。系列サイズを n として通常代表を min(16, ceil(n/100)) 件、補助を含む総数を max(通常代表数, min(4, ceil(n/20))) 件にする。

#### 推定と上位候補の確認

次の例は、代表と子の探索量を減らして独立に 2 回推定し、各分子で良い方を採用する。全件を順位付けした後、上位 5% を通常法で探索し直して並べ替える。推定だけを行う場合は `--redock-out` 以降の 2 行を省く。

```sh
taskset -c 0-19 ./target/release/ist-dock augmented analogs.tsv \
    --out estimated.tsv --seeds 7,137 --share-reps off --rep-steps 256 \
    --donors 6 --mutations 64 --random-starts 6 --polish-modes 1 \
    --redock-out confirmed.tsv --redock-percent 5 --seed 42 \
    --poses-out best.pdbqt --top 100
```

|ファイル|内容|
|---|---|
|`estimated.tsv`|全件の推定順位。上位の確認後も内容は変わらない。|
|`confirmed.tsv`|全件から選んだ上位 5%（件数切り上げ）の通常法による順位。|
|`best.pdbqt`|確認後の上位 100 件までのポーズ。各 MODEL の `REMARK Compound` が TSV の `cid` に対応する。|

- `--out` の TSV は `rank cid group role score full starts` の順。複数回の推定に限り 8 列目に `winner_seed` が付く。`role` は 0 が子、1 が通常代表、2 が補助。`full` は通常探索済みなら 1、近似なら 0。`starts` は採用した試行で転写した初期配置数。`score`（kcal/mol）は小数 6 桁で昇順、同点は数値 `cid` 昇順。
- `--redock-out` は代表を含む全件から `--redock-percent`（整数 1〜100、既定 5）で選ぶ。採用したポーズが確認と同じ `--seed` で通常探索済みの場合だけ再利用する。確認後の TSV は 7 列。選抜から漏れた分子は確認時に回復できない。
- `--poses-out` は確認後の順位、確認を省いた場合は推定順位の上位 `--top` 件（既定 100）を保存する。結合様式を検討する場合は上位を通常法で確認することを勧める。
- 既存の出力は上書きされる。入力と各出力には別のファイルを指定し、相対パスやシンボリックリンクを介した重複にも注意する。

#### 標準の探索量と反復の設定

- `augmented` の `--seed` は探索用（既定 42）。通常代表は既定の TPE とグリッドで全自由度を探索する。補助は 128 ステップ。近い代表を補助込みで最大 4 件、各 4 ポーズ、各 4 通りの対称なコア対応まで使い、対応が取れる側鎖も初期配置に利用する。12 個のランダム初期配置も加え、変異回数は有効回転数を 2〜14 に丸めて 128/6 を掛け、切り捨てる。最大 4 つの異なる配置を精密化する。補助自身については短縮探索との良い方を採用する。
- `--repeats 3 --seed 7` は 7、8、9 の 3 回。`--seeds 7,137,2027` は明示した順に探索し、`--seed` は上位確認用になる。乱数種の重複指定と `--repeats` と `--seeds` の併用はできない。いずれも省略すると 1 回。
- 各分子で最小のスコアと対応するポーズを残す。小数 6 桁で同じなら先に指定した試行を採用する。採用した試行の乱数種が `winner_seed`。マニフェストの読込と受容体のグリッド作成は全試行で 1 回。

**代表ポーズの共有**は、同じマニフェストで `--share-reps` だけを切り替えて比較できる。どちらでも系列内で代表から子へポーズを転写し、代表と補助の分子 ID は全試行で共通となる。

```sh
export RAYON_NUM_THREADS=20
for share in on off; do
    taskset -c 0-19 ./target/release/ist-dock augmented analogs.tsv \
        --seeds 7,137 --share-reps "$share" --rep-steps 256 \
        --donors 6 --mutations 64 --random-starts 6 --polish-modes 1 \
        --out "estimated-$share.tsv"
done
```

- `--share-reps off`（既定）は各回で代表と補助をドッキングし直す。異なる結合様式を探索できる。
- `--share-reps on` は先頭の乱数種で作った代表・補助のポーズを同一コマンド内で再利用する。転写、フィット、転写初期配置のグリッド最適化も各子で 1 回。ランダム初期配置、変異探索、最終精密化は毎回行う。先頭の乱数種で結果が変わるため、再現には指定順も保存する。
- `--effort` は子の 1 回分の設定をまとめて変える。下表の各項目は個別に上書きできる。変異数は有効回転数 6 の分子での値。実際には上記と同様に回転数に応じて増減する。

|項目|オプション|standard（既定）|light|tiny|
|---|---|---:|---:|---:|
|転写元の数の上限（1〜16）|`--donors`|4|4|3|
|転写元ごとのポーズ数の上限（1〜9）|`--donor-modes`|4|2|2|
|変異数|`--mutations`|128|64|32|
|ランダム初期配置数|`--random-starts`|12|6|3|
|グリッド最適化の反復上限|`--child-iters`|35|32|26|
|最終精密化のポーズ数の上限|`--polish-modes`|4|3|2|

- 代表の TPE 提案数は独立に指定する。`--rep-steps 0`（既定）は通常法を使う。正の数を与えると提案数を固定し、剛直分子向けのステップ数の自動調整を無効にする。短縮した代表は補助と同様に子としても探索し、自身のドッキングとの良い方を残す。role は 1 のまま、full は 0 になる。補助は `--aux-steps`（既定 128）で指定する。
- `--mutations 0` と `--random-starts 0` はそれぞれの探索を省く。両方を 0 にして代表も共有すると、全試行で同じ初期配置を使うため、反復の効果がなくなる。

#### 探索量の選び方と計測例

まずは上の独立 2 回の例で試し、時間と上位の回収数に応じて子の探索量を調整する。次の 3 通りは、共通の `--seeds 7,137 --share-reps off --rep-steps 256` に表のオプションを追加する。未指定の項目は `standard` を使う。

|目的|追加オプション|
|---|---|
|速度優先|`--mutations 48 --random-starts 4 --polish-modes 1`|
|速度と精度のバランス|`--donors 6 --mutations 64 --random-starts 6 --polish-modes 1`|
|精度優先|`--donor-modes 8 --mutations 96 --random-starts 6 --polish-modes 2`|

1owe の類縁体 108,602 件での例を示す。20 CPU で計測順を反転した 2 回の平均経過時間を示した。時間には 3D 構造からのマニフェスト作成 1 回と推定順位の出力を含め、上位確認とポーズ出力を除いた。標準 1 回は乱数種 7、2 回は 7 と 137 を使用した。

|条件|代表ポーズの試行間共有|経過秒|MAE（kcal/mol）|上位回収数 / 1,073|
|---|---|---:|---:|---:|
|標準 1 回|該当なし|514|0.1099|1,001|
|速度優先 2 回|off|403|0.1097|1,012|
|速度と精度のバランス 2 回|off|479|0.0994|1,022|
|精度優先 2 回|off|726|0.0834|1,038|
|標準 2 回|on|813|0.0937|1,016|
|標準 2 回|off|1,003|0.0849|1,038|

通常代表 1,393 件を除く 107,209 件（補助を含む）で、通常法の乱数種 42 に対する平均絶対誤差（MAE）を求めた。上位回収数は、同じ集合で通常法の上位 1% が推定上位 5% に残った件数。標準 2 回で共有を有効にすると約 190 秒短くなり、回収数は 22 件減った。

上位確認まで含めた別計測では、バランス重視の設定で全件から 5%（5,431 件）を確認して計 1,099 秒。通常代表を含む全件で通常法の上位 1,087 件のうち 1,036 件が最終上位に残った。比較用に全件を独立に探索した v1.1.7 の `screen` は 11,321 秒だった。

**手元の系列での検証**には、まず小規模なマニフェストを用意し、同じ入力に対して以下の通常法と推定の結果を `cid` で突き合わせる。`--full` は全分子を独立に通常探索し、7 列の TSV を出力する。反復、探索量の指定、`--redock-out` とは併用できない。標的や系列ごとに上位の回収率は変わる。ここで測るのは通常法との一致度であり、実験活性や結晶ポーズの再現率は別途検証が必要になる。

```sh
taskset -c 0-19 ./target/release/ist-dock augmented analogs.tsv \
    --full --seed 42 --out reference.tsv
```

#### 既存の 2 ファイルからスコアを集約する場合

新たに実行する場合は `--seeds 7,137 --share-reps off` で同じスコアと順位が得られる。以下は既に別々に処理したファイルを利用する例。

```sh
for seed in 7 137; do
    taskset -c 0-19 ./target/release/ist-dock augmented analogs.tsv \
        --seed "$seed" --out "run-$seed.tsv"
done
taskset -c 0-19 python tools/combine_augmented.py run-7.tsv run-137.tsv --out best-of-two.tsv
```

出力列は `rank cid group role score source`。採用した入力を source の 1 または 2 で示す。スコアが同じなら最初の入力を採用する。全件の推定値を集約する処理で、上位の通常探索やポーズの再出力は行わない。同じ系列 ID でも受容体やボックスが異なる計算結果を混ぜないこと。

## 3. 設定ファイル（TOML）

注釈付きの雛形は **`configs/dock.example.toml` / `configs/screen.example.toml`**（`[box]` の center/size を
ターゲット値に置き換えて使う）。`dock`/`screen` 共通の最小例:

```toml
[box]
center = [-1.99, 14.25, 16.24]   # 探索ボックス中心 [x,y,z] Å（必須）
size   = [20.0, 20.0, 20.0]      # ボックス寸法 [x,y,z] Å（必須）

[run]
seed     = 42
n_runs   = 8                     # 省略可（未指定ならモード別既定: tpe=1, vina=8, drift=60）
grid_lut = false                 # true でグリッド構築のガウス項を高速化
scoring  = "grid"                # 既定。"direct" は直接原子間(SIMD f32) で精度トレードオフあり
```

### `[run]` パラメータと既定値

`[run]` に知らないキーがあると、エラーで停止する（`unknown field` と、受け付ける
キー名の一覧を表示する）。綴り間違いや廃止済みのキーが黙って無視されると、
意図した設定とは違う条件で走ってしまうため。

| キー | 既定 | 説明 |
|---|---|---|
| `seed` | 42 | 乱数シード（決定論）。 |
| `n_runs` | モード別（下記） | 独立 run 数（網羅性）。**未指定時の既定は探索モードで変わる**: `tpe`=1（dock/screen 共通・局所チェーンで restart 代替）、`vina`=8、`drift`=60。`vina` の n_runs は AutoDock Vina の exhaustiveness に対応（Vina 既定=8）。`drift` は軽い run の best-of-N なので既定 60。明示指定すればモードに依らずその値を使う（vina で大きな値を指定すると Vina の n_runs/8 倍遅くなる）。**tpe は局所チェーンで restart を代替するため n_runs が小さい**。より網羅的に探索したいなら config で `n_runs` を上げる。 |
| `n_steps` | 0 | per-run の MC ステップ数。**0=自動**（可動原子数×torsion 上限で算出）。 |
| `scoring` | `"grid"` | 探索の分子間評価。`"grid"`=Vina グリッド補間（高速・**既定**）/ `"direct"`=直接原子間(SIMD)。 |
| `grid_lut` | `false` | `true` でグリッド構築時のガウス 2 項を 64 KiB の表と 7 次多項式で近似する。`dock` と `screen` の `--grid-lut on` / `off` で上書きできる。`scoring="direct"` では無効。 |
| `grid_margin` | 2.0 | grid 探索ボックスの余白（Å）。探索中に原子が箱外へはみ出しても正しいグリッド値を引く緩衝。小さいほど**構築が速く省メモリ**だが、箱の境界近傍に最適ポーズがある系では結果が悪化しうる。環境変数 `IST_GRID_MARGIN` で更に上書き可（デバッグ用）。 |
| `search` | `"tpe"` | 探索モード。**`"tpe"`=既定**（共有 TPE の低予算プリセット, n_runs=1。下記）/ `"drift"`=ドリフト鎖 ILS（旧称 `standard`・決定論・高速）/ `"vina"`=Vina 忠実 MC（毎ステップ収束 BFGS）。`--search` で上書き可。**局所探索スキップはモードではなく `skip_local` が持つ**。 |
| `skip_local` | モード別 | **局所探索スキップの方式。探索モードとは独立**。`false`=しない / `"qvina2"`=QuickVina2 由来のスキップを**全リガンド**に適用 / `"tpe_rigid"`=それを**剛直なリガンドに限って**適用（自由 torsion 数 < `tpe_skip_torsdof`）＝**`tpe` 専用**。未指定の既定は `tpe`=`"tpe_rigid"`、`drift`/`vina`=`false`。`--skip-local` で上書き可。`true` はどちらを指すか決まらないのでエラーにする。 |
| `skip_cos` | 0.90 | **局所探索スキップの勾配方向一致閾値（cos）。全探索モード共通**。候補点の勾配が近傍の既知斜面と同じ向き（cos > この値）なら同一 basin と判断して局所最適化を省く。低いほどスキップが多い。`--skip-cos` で上書き可。 |
| `hunt_cap` | 10.0 | 探索中の正エネルギー上限（Vina curl）。激突ポーズの暴走を抑え深い極小へ抜けやすくする。`1e9` で無効化。polish は常に無効（authentic）。 |
| `chain_iters` | **35** | **1 回の局所最適化の反復上限。`tpe` と `drift` の両方で効く**。`tpe` では提案ごとの局所最適化と周辺探索の各歩すべてがこれを使うため、**計算量をもっとも大きく動かす設定**（1 標的・1 seed の実測で 35 → 20 にすると評価回数が約半分）。`drift` では ILS 鎖の各ステップ。`vina` は使わない（AutoDock Vina 忠実の per-step 上限を使う）。 |
| `polish_iters` | 20 | 代表ポーズの最終厳密 f64 精密化反復。 |
| `n_pool_modes` | **モード別**: `tpe`=**40** / 他=**20** | **run 内のプール**に保持する最大ポーズ数（`cluster_insert` の上限）。AutoDock Vina の `num_saved_mins`（= `n_poses`）に対応する枠。**Vina の CLI 既定は 9** なので Vina より広い。`tpe` は `n_runs`=1 でマージ段への供給が 1 プール分しかないため広く取る（根拠は下記「モード別の既定値」）。 |
| `polish_modes` | **20** | **run 間のマージ**で残す代表モード数（= 厳密 f64 で精密化する件数）。AutoDock Vina の run 間マージ上限（`merge_output_containers` の `max_size = mc.num_saved_mins`）に対応。**Vina の CLI 既定も 9**。 |
| `n_output_modes` | 9 | **最終出力**する最大モード数（Vina 流マルチモデル）。AutoDock Vina の `--num_modes` に対応。旧名 `n_modes` は alias として読めるが、意味は出力数だけに変わった。 |
| `cluster_rmsd` | 2.0 | **run 間のマージと最終出力**のポーズ RMSD クラスタリング閾値（Å）。 |
| `min_rmsd` | 1.0 | **run 内のプール**でポーズを区別する RMSD 閾値（Å）。AutoDock Vina の `min_rmsd` に対応し、既定も同じ。Vina は 2 段で別の基準を使うため分けている。 |
| `early_stop_patience` | 0 | 早期停止（0=無効）。収束を基準に打ち切ると難しい系で悪化しうるため opt-in。 |
| `temp_init` / `temp_final` | 1.0 / 1.0 | Metropolis 温度（既定は固定温度。`init>final` で焼きなまし=opt-in）。 |
| `intra_14_scale` | 0.0 | リガンド分子内エネルギーで **1-4 ペア**（結合グラフ距離がちょうど 3）に掛ける係数。**0.0 = AutoDock Vina と同じ規則**（1-4 を数えない）。1.0 にすると 1-4 を 1-5 以降と同じ重みで数える。 |
| `intra_15_scale` | 1.0 | 分子内エネルギーで **1-5 以降のペア**（距離 4 以上）に掛ける係数。**1.0 = AutoDock Vina と同じ。** |
| `intra_14_repulsion_scale` | 0.0 | 1-4 ペアに**反発項だけ**を入れる係数（0.0 = 無効）。Vina の分子内項をそのまま 1-4 に入れると引力も一緒に入って折りたたみを促すため、立体障害だけを表現したいとき用。 |
| `torsion_scale` | 0.0 | ねじれポテンシャルの係数（0.0 = 無効 ＝ AutoDock Vina と同じ）。sp2-sp3 単結合などの回転障壁を加える。 |
| `torsion_sp2_sp3` | true | `torsion_scale > 0` のとき、sp2-sp3 単結合の規則を使うか。 |
| `torsion_polish_only` | false | ねじれポテンシャルを最終精密化だけに掛けるか（探索中は掛けない）。 |
| `ranking` | `polish` | **最終候補の選び方**（畳み込みを polish の前後どちらでやり、どのキーで並べるか）。`polish`=畳み込み → 生き残りを polish → 厳密値で付け直す（**既定**）/ `vina`=全候補を polish → 畳み込み → 厳密 inter+intra で並べる（**AutoDock Vina の規約**、polish 回数が `n_runs × n_pool_modes` 件に増える）。綴りはこの 2 つだけで、**別名は無い**。CLI `--ranking` が優先。`rank_key` は `polish` のときだけ効く。`--search vina` とは無関係。根拠は §3「最終候補の選び方」。 |
| `rank_key` | `inter` | **最終順位**（出力モードの並べ替え）のキー。`inter`=分子間のみ（既定、Vina の `REMARK VINA RESULT` の基準）/ `inter_intra`=分子間＋分子内（**AutoDock Vina の `poses.sort()` と同じ**）/ `objective`=polish の全目的関数。別名 `inter+intra` / `total` も可。run 内プールの保持キーは変えない（そちらは `rank_by_objective`）。`inter_intra` にすると 1 位のポーズが入れ替わる run が多い。既定は `inter`（Vina の `REMARK VINA RESULT` の基準に合わせる）。 |
| `rank_by_objective` | false | 候補の保持と最終順位を**全目的関数**（分子間＋箱の罰則＋分子内＋ねじれ）で付けるか。**既定 false** は AutoDock Vina と同じで、最終順位は分子間だけで付ける。 |
| `metal_coord_radius` | 1.2 | 金属が**水素結合の受容原子**（N/O）と対になるときの実効半径（Å）。**1.2 = AutoDock Vina。** 4 つの組（Zn-N, Zn-O, 他の金属-N, 他の金属-O）だけに効き、炭素や硫黄など受容原子でない相手は 1.2 のまま。 |
| `[run.metal_radii]` | 全組 1.2 | 組ごとに実効半径を指定する表（`zn_n` / `zn_o` / `zn_ndon` / `zn_s` / `zn_f` / `zn_c` / `zn_p` / `other_n` / `other_o` / `other_ndon` / `other_s` / `other_f` / `other_c` / `other_p`）。省略した欄は `metal_coord_radius` の値。受容原子でない相手に届くのはこの表だけ。 |
| `metal_hbond` | true | 金属が関わるペアに水素結合項を入れるか。**true = AutoDock Vina。** false は切り分け用（反発だけを残す）。 |
| `metal_hbond_all` | false | 金属が関わるペアで、相手の供与体／受容体の型付けを**見ずに**水素結合項を入れるか。false = AutoDock Vina。true にすると金属と窒素・酸素・硫黄・フッ素の組は型に依らず項を持つ（炭素・リン・重ハロゲンは対象外）。`[run.metal_radii]` の `zn_n = 0.70, zn_ndon = 0.70` と組で使う。 |

#### モード別の既定値

`[run]` の各パラメータは**探索モードごとに別の既定値**を持てる。**明示されていないキー
だけ**がモード別の値になり、**明示した値は常に優先される**。実効モードは `--search`
（CLI）> `[run] search` > `tpe`（既定）の順。入った項目は起動時に表示される。

```
Mode defaults applied          : n_runs = 1, n_pool_modes = 40
```

`config.rs` の `mode_defaults`:

| キー | `tpe` | `drift` | `vina` | 全モード共通 |
|---|---|---|---|---|
| `n_runs` | **1** | **60** | **8** | （モード別のみ） |
| `n_pool_modes` | **40** | 20 | 20 | 20 |

モード別既定を持たない保持関連の項目は全モード共通:
`polish_modes` 20 / `n_output_modes` 9 / `cluster_rmsd` 2.0 Å / `min_rmsd` 1.0 Å /
`rank_key` `inter` / `intra_14_scale` 0.0。

#### ポーズ保持の 3 段と、それぞれの上限

ポーズは 3 段で絞られ、各段の上限は**独立した別の変数**が持つ。前段が後段より狭いと
後段の指定値には届かないが、動作上の問題はないので起動時に警告だけ出して続行する。

| 段 | 何をするか | 上限 | 既定 | RMSD 閾値 | AutoDock Vina |
|---|---|---|---|---|---|
| 1. run 内プール | 各 run が訪れた局所最小を受理/非受理を問わず保持（`cluster_insert`） | `n_pool_modes` | **20**（tpe は 40） | `min_rmsd` 1.0 | `num_saved_mins` = `n_poses` = **9** |
| 2. run 間マージ | 全 run のプールを集約し大域ソート＋貪欲クラスタで代表を選び、**全件を厳密 f64 で精密化** | `polish_modes` | **20** | `cluster_rmsd` 2.0 | merge の `max_size` = **9**（閾値は 2 Å 固定） |
| 3. 最終出力 | 精密化でポーズが寄るので再クラスタし、`rank_key` 昇順で出力 | `n_output_modes` | **9** | `cluster_rmsd` 2.0 | `--num_modes` = 9 |

警告は 2 種類ある。

- `n_output_modes > polish_modes`: 精密化済みが `polish_modes` 件しか無いので出力はそこで止まる。
- `polish_modes > n_runs × n_pool_modes`: マージ段に供給される代表がその件数に届かない。

#### 最終候補の選び方（`ranking`）

polish（厳密 f64・cap 無しの精密化）は座標を動かすので、**畳み込みを polish の前に
やるか後にやるか**で、区別されるポーズも順位も変わる。`ranking` はこの段の順序と
順位キーをまとめて切り替える。

| 値 | 段の順序 | 順位キー | polish 回数 |
|---|---|---|---|
| **`polish`（既定）** | 畳み込み → 生き残りを polish | polish 後の厳密値（`rank_key` に従う） | `polish_modes` 件 |
| `vina` | **全候補を polish → 畳み込み** | polish 後の厳密 `inter + intra`（`rank_key` は見ない） | `n_runs × n_pool_modes` 件 |

`vina` は AutoDock Vina の規約で、畳み込みと順位がどちらも cap 無し最適化後の座標で決まる。
`polish_modes` 件ではなく `n_runs × n_pool_modes` 件を polish するので、`n_runs` が大きいモードでは重くなる。

**指定方法**: config の `[run] ranking`、または CLI `--ranking <polish|vina>`（config より優先）。
`dock` と `screen` の両方にある。`--search vina`（探索アルゴリズム）とは無関係。実効値は
起動時に出る。

```
Pose ranking                   : polish (cluster first, polish survivors, re-rank; default)   # dock
Pose ranking (seed)            : polish (cluster first, polish survivors, re-rank; default)   # screen
```

`screen` では **seed のポーズ選択にだけ効く**。子分子は seed のコアを剛体で重ね合わせ
（Phase 2）、R 基の torsion だけ局所最適化する（Phase 3）経路で、run 間マージ・polish・
最終クラスタを通らないため、最終候補の選択そのものが発生しない。

#### 出力ポーズのスコア（REMARK）

`dock` の出力 PDBQT は各 MODEL にスコアを書く。これが無いと保存したポーズから順位の
根拠を復元できず、再解析のたびに全モードを再採点することになる。

```
MODEL 1
REMARK VINA RESULT:     -8.022    -8.022    -8.022
REMARK IST AFFINITY: -8.0219 kcal/mol
REMARK IST INTER: -9.6632  INTRA: 0.0646  OBJECTIVE: -9.5987 kcal/mol
REMARK IST SEARCH_KEY: -9.2197 kcal/mol
REMARK IST RANKING: polish
```

（上の `dock` の出力例と同じ実行（`bench/data/astex/1p62`、`--search tpe --seed 42`）の
実測値。`AFFINITY` / `INTER` / `INTRA` はモード 1 の行と一致する。）

1 行目は **AutoDock Vina 互換**（`REMARK VINA RESULT: affinity lb ub`）で、既存の解析
ツールがそのまま読める。下限/上限の推定を持たないので affinity を 3 つ並べる。
`SEARCH_KEY` は探索時の順位キー（run 内プールの保持キー。`polish` の同点時の副キー）。
`RANKING` はそのポーズを選んだ手法。`--native` 指定時は `REMARK IST RMSD_TO_NATIVE` も付く。

#### `tpe` モードの設定キー

`--search tpe` / `search = "tpe"` で選択（既定）。**同一 seed でビット一致**する。
以下は `[run]` に書いて上書きできる。括弧内が既定値。

| キー | 既定 | 説明 |
|---|---|---|
| `tpe_shared` | `true` | 総予算を 1 本の共有観測プールで逐次探索。`false` で run ごとに独立。 |
| `tpe_ei_candidates` | 25 | 1 提案あたりの候補数。小さくすると速い。 |
| `tpe_startup_ratio` | 0.05 | ウォームアップ（一様ランダム）の比率。 |
| `tpe_step_ratio` | 0.10 | `n_steps=0`（自動）のときの係数。大きいほど深く探索。 |
| `tpe_lower_cap` / `tpe_greater_cap` | 10 / 10 | Parzen カーネル数の上限。 |
| `tpe_density_reuse` | 6 | モデルを再構築する回数。 |
| `tpe_local_chain` | 15 | 提案ごとの追加探索の歩数。`0` で無効。 |
| `tpe_local_chain_scale` | 0.75 | 追加探索 1 歩の変異幅（<1.0 で縮小）。 |
| `tpe_local_chain_margin` | 2.0 | 追加探索に入るエネルギー幅（kcal/mol）。スキップ有効なリガンドに適用。 |
| `tpe_nonskip_local_chain_margin` | 4.0 | 同、スキップ無効なリガンドに適用。 |
| `tpe_skip_torsdof` | 7 | `skip_local = "tpe_rigid"` のとき、スキップを自由ねじれ数がこの値未満のリガンドに限定。`0` で全リガンド。 |
| `tpe_rigid_torsdof` | 6 | この値未満の自由度を「剛直」とみなす（下 3 項の適用対象）。 |
| `tpe_rigid_local_chain` | 8 | 剛直リガンドの追加探索の歩数。 |
| `tpe_rigid_step_scale` / `tpe_rigid_step_per_tors` | 0.7 / 0.05 | 剛直リガンドの `n_steps` を `min(1, scale + per_tors·T)` 倍に縮小（T = 自由 torsion 数）。 |
| `tpe_rigid_step_floor` | 200 | 上の縮小の下限。 |
| `tpe_reanchor_period` | 0 | `>0` で N 提案ごとに探索的 restart。 |
| `tpe_coverage_weight` | 0.0 | `>0` で未踏域を重視。 |
| `chain_iters` | 35 | 1 回の局所最適化の反復上限。tpe 専用のキーではなく `[run]` の共通キー（上の `[run]` 表を参照）。提案ごとの局所最適化と周辺探索の各歩すべてに効く。 |

上の既定値は CLI 層のプリセットである。ライブラリ既定（`TpeParams::default`）は
`tpe_local_chain=0` で追加探索を行わず、剛直向けの縮小も無効。

より網羅的に探索したいときは `n_runs` を増やす（増やすと実行時間はほぼ線形に増える）:

```toml
[run]
search  = "tpe"
scoring = "grid"
n_runs  = 1        # 既定
```

### `[screen]` パラメータ（`screen` のみ）

| キー | 既定 | 説明 |
|---|---|---|
| `prune_threshold` | 0.0 | seed の目的関数がこれを上回るクラスタは子を全スキップ（一括棄却）。 |
| `local_iters` | 120 | 子分子の R 基 torsion 局所最適化の最大反復。 |

`grid_lut` の実効値は実行ログの `Grid LUT` で確認できる。近似による丸め差で探索結果が変わる可能性があるため、再現実験ではこの設定もそろえる。分子内 LUT、最終精密化、最終採点、`score` の計算方法は変わらない。

> **`grid` は既定なので明示は不要**。grid は受容体ポテンシャルをオンデマンドで補間し、探索を
> 大幅高速化する（最終 polish と報告スコアは厳密 f64 のまま）。

### クラスタライブラリ・マニフェスト（`screen` の `<library.toml>`）

```toml
[[cluster]]
id = "ampc_c0"
pocket_center = [x, y, z]    # 任意（省略時は [box]）
pocket_size   = [sx, sy, sz] # 任意

[cluster.seed]
compound_id = "..."
pdbqt = "seed.pdbqt"         # マニフェストからの相対パス
core_atoms = [0, 1, 2]       # seed 側 MCS コア原子（全原子 idx）

[[cluster.child]]
compound_id = "..."
pdbqt = "child_0.pdbqt"      # コア=ROOT でルート化済み
core_atoms = [0, 1, 2]       # 子側コア（seed.core_atoms と 1:1 同順・同数）
```

不変条件: 子の `core_atoms` は seed と同数・同順で対応し、コアは剛体 root 内（torsion で動かない）にあること。
この形式のマニフェストは `tools/preprocess/build_library.py` で生成できる（§5）。

---

## 4. 入出力フォーマット

- **入力**: AutoDock **PDBQT**（受容体・リガンド）。RDKit/Meeko で生成（`mk_prepare_receptor`/`mk_prepare_ligand`、
  あるいは `tools/preprocess/prepare_receptor.py`）。
  - **柔軟マクロ環**では、Meeko の切断番号ごとに `CGn`（実炭素）2 個と `Gn`（閉環用の目標点）2 個が必要。
    入力で重なる CG と G を 2 対に対応付ける。各対が 0.052 Å 以内で一意に決まらない入力はエラーになる。
    G は受容体との相互作用や RMSD には含めない。剛体化（`--rigid_macrocycles`）入力も可。
  - 探索・候補保持・精密化では各対の距離 `d`（Å）に対し `50 × (√(d² + 0.05²) − 0.05)` kcal/mol を加える。
    閉環拘束は出力の INTRA に含め、INTER と affinity には加えない。精密化後にいずれかの距離が
    0.05 Å を超えたポーズは、環を開くねじれを入力値に固定して残りの自由度を再最適化する。
  - **原子型カバレッジ**: Vina の 17 XS 型（C/N/O/S/P/ハロゲン/金属）に加え **`Si`（ケイ素）を第一級対応**
    （Vina 1.2 準拠 XS 半径 2.2Å・立体項のみ）、`W`（AutoDock 水和水擬原子）は採点除外。金属は `Met_D` 扱い。
  - **未知原子型は元素推定で近似フォールバック**（例 `Se→S`, `B→C`, 未知金属→`Met_D`）＝異常終了しない。
    近似した型は初回に stderr 警告を出す。元素すら推定不能な型のみエラー（`score`/`dock`）またはスキップ（`screen`）。
- **出力**: マルチモデル PDBQT（`dock`）/ ランキング TSV（`screen`）/ バイナリ `.bin`（`pack`）。
- 並列度: 環境変数 **`RAYON_NUM_THREADS`** でスレッド数を制御（既定は論理コア数）。決定論は保たれる。

---

## 5. `tools/preprocess/` — クラスタライブラリ前処理スクリプト

`ist-dock` エンジン自体は前処理を行わない（読込専用）。`screen` 用のクラスタライブラリ
（seed＋child の PDBQT 群＋TOML マニフェスト）は、以下の Python スクリプト（RDKit/Meeko 使用）で用意する。

### 5.1 `build_library.py` — マニフェスト一式の生成（主エントリポイント）

```sh
python3 tools/preprocess/build_library.py <target> [オプション]
```

各子分子の MCS コアを seed コア配座へ constrained embed して 3D 生成し、PDBQT 化する。出力
（既定 `bench/data/library/<target>/`）: `receptor.pdbqt`, `mols/<id>.pdbqt`, `library.toml`, `labels.tsv`。

| オプション | 既定 | 説明 |
|---|---|---|
| `target` | — | 対象名（データソースのターゲット識別子）。 |
| `--out-dir` | `bench/data/library/<target>` | 出力先ディレクトリ。 |
| `--tanimoto` | 0.5 | クラスタリング閾値（Morgan FP Tanimoto）。 |
| `--max-each` | 無制限 | active/decoy 各読込上限。 |
| `--actives-only` | off | active のみ読み込む。 |
| `--max-clusters` | 1 | 生成する最大クラスタ数。 |
| `--max-children` | 3 | クラスタあたりの最大子分子数。 |
| `--box-size` | 22.5 | 探索ボックス寸法（Å）。 |
| `--seed` | `0xC0FFEE` | 乱数シード。 |
| `--full-coverage` | off | 全リガンドを 1 件も欠かさず収録（コア占有率が低い子は singleton＝全自由度 seed にフォールバック）。 |
| `--jobs` | 8 | `--full-coverage` 使用時の並列数。 |

使用例:
```sh
python3 tools/preprocess/build_library.py ampc --actives-only --max-each 60 \
    --tanimoto 0.5 --max-clusters 1 --max-children 3 --out-dir bench/data/library/ampc_mini
```

生成した `library.toml` は `ist-dock pack` でバイナリ化できる（§2.4）。

### 5.2 `prepare_receptor.py` — 受容体の PDBQT 化・box 中心算出

```sh
python3 tools/preprocess/prepare_receptor.py <target> [--out-dir DIR] [--box-size S]
```

受容体 PDB を `mk_prepare_receptor` で PDBQT 化し、結晶リガンドの重心を box 中心として算出する。
出力: `<out-dir>/receptor.pdbqt`（既定 `bench/data/library/<target>`）と box 中心（stdout, JSON）。
`build_library.py` から内部的にも呼ばれる。

### 5.3 `cluster_library.py` — Scaffold クラスタリング

```sh
python3 tools/preprocess/cluster_library.py <target> [--tanimoto 0.6] [--max N]
```

Morgan フィンガープリント（r=2, 2048bit）の Tanimoto 類似度で前ふるいし、連結成分をクラスタ候補とする。
CLI 単体で実行するとクラスタサイズ分布の統計を出力する。
