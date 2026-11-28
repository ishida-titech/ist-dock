# MANUAL.md — IST-Dock 利用マニュアル

IST-Dock は、機械学習を使わず幾何・物理化学計算で行う高速・決定論的な分子ドッキング/スクリーニング
エンジン（Rust 実装）。AutoDock Vina 互換のスコア関数を用いる。本書はビルド方法と、`ist-dock` バイナリ
（`score`/`dock`/`screen`/`pack`）・`tools/preprocess/` スクリプトの使い方を示す。

---

## 1. ビルド

```sh
cargo build --release        # 最適化ビルド（推奨）
cargo test                   # 単体テスト
cargo clippy --all-targets   # lint（警告ゼロを維持）
```

生成物: `./target/release/ist-dock`。

- Rust は stable で可（SIMD は `wide` クレートで stable のまま）。workspace `rust-version = "1.92"`。
- 既定ビルドは baseline x86-64 codegen（AVX2 無効）・厳密 f64 で**決定論的**（同一 seed で全 CPU ビット一致）。

### 1.1 opt-in 高速ビルド（native-CPU、精度トレードオフあり）

速度を優先できる場合、実行機の CPU 向けに codegen する高速ビルドを opt-in できる。

```sh
# 方法A: 1 回だけ native ビルド（設定ファイルを置かない）
RUSTFLAGS="-C target-cpu=native" cargo build --release

# 方法B: 恒常化（テンプレートをコピーして有効化。戻すには .cargo/config.toml を削除）
cp .cargo/config.toml.example .cargo/config.toml
cargo build --release

# 方法C: AVX2 のみ（portable, 推奨）。native と違い AVX2 対応 CPU 間でビット一致を保つ。
#         .cargo/config.toml に rustflags = ["-C","target-cpu=x86-64-v3"] を書く（grid 経路が主目的ならこれで十分）。
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release
```

**効果は workload・CPU 依存（本機 = 80 コア Xeon での実測）**:
- **grid（既定・推奨、`scoring="grid"`）**: **AVX2 で速くなり、かつ出力ビット一致**。グリッド構築が
  スキャッタ＋`f64x4` SIMD 化されており AVX2 で本来のレーン幅で回る（グリッド床 ~2.9×、全 dock −10〜16%）。
  加算は f64 なので**スコア/RMSD は非 AVX2 とビット完全一致**（Astex 全85×3seed の 255×3 サンプルで確認,
  `docs/results.202607092101`）＝**精度トレードオフなしで速くなる**。**grid 経路では AVX2 有効化を推奨**。
  - ただし v3 非対応の**旧 CPU では動かない**ため、既定ビルド（無効）は portable・決定論のまま据え置く。
- **単発 dock（`scoring="direct"`・SIMD f32 経路）**: ~5%。**こちらは精度トレードオフあり** — f32 FMA の丸め差で
  affinity がわずかに変化（−12.4797→−12.4750）、borderline 標的が反転しうる（フル DUD-E で net −7/222）。
- per-op の native ゲインは多コアで多数の run/クラスタを並列実行するとスケジューリングに希釈される。
  **少コア・レイテンシ律速の単発 dock ほど効きやすい**。

**まとめ**: **grid 経路は AVX2 で「速く・ビット一致」＝有効化推奨**。direct/f32 経路のみ codegen 依存の丸め差で
結果が変わり異機種間ビット一致が崩れる（accuracy トレードオフ）。既定ビルド（無効時）は従来どおり baseline
x86-64・厳密 f64・決定論的。有効化した `.cargo/config.toml` は gitignore 済み。詳細は
`.cargo/config.toml.example` のコメント参照。

---

## 2. コマンド

### 2.1 `score` — 固定ポーズのスコア評価

```sh
./target/release/ist-dock score <receptor.pdbqt> <ligand.pdbqt>
```

入力ポーズ（ligand.pdbqt の座標）をそのまま Vina 互換スコアで採点。探索しない。出力例:

```
# IST-Dock  v1.0.1 (git 6967b17)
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
./target/release/ist-dock dock <run.toml> <receptor.pdbqt> <ligand.pdbqt> [--native NATIVE.pdbqt] [--out OUT.pdbqt] [--local-only] [--search MODE] [--trace TRACE.tsv]
```

| 引数 | 説明 |
|---|---|
| `run.toml` | TOML 設定（§3、位置引数・必須）。探索ボックス必須。 |
| `receptor.pdbqt` | 受容体（剛体）。 |
| `ligand.pdbqt` | ドッキングする入力（開始）構造。**native 前提は置かない**（再ドッキング検証の参照は `--native` で渡す）。 |
| `--native <PDBQT>` | 同一リガンドの参照（native/結晶）ポーズ。**指定時のみ**各モードに `rmsd_to_native` を出力（再ドッキング検証用）。原子数が入力と一致しないとエラー。 |
| `-o, --out` | 出力ポーズ PDBQT（既定: `<ligand>_ist_out.pdbqt`）。 |
| `--local-only` | 診断用。大域探索せず入力ポーズから局所最適化のみ。 |
| `--search <tpe\|drift\|drift_qvina2\|qvina2\|vina>` | 探索アルゴリズムを上書き（config `search` より優先）。**`tpe`=既定**（共有 TPE＋局所チェーン＋局所探索スキップ＋剛直軽量化の低予算プリセット, n_runs=1。dock/screen 共通）/ `drift`=ドリフト鎖（旧称 `standard`, 後方互換で受理）/ `drift_qvina2`=ドリフト鎖＋局所探索スキップ（ist 独自, n_runs=60）/ `qvina2`=**本来の QuickVina2 相当**（Vina 忠実 MC＋スキップ, exhaustiveness=8）/ `vina`=Vina 忠実 MC（毎ステップ収束 BFGS）。 |
| `--trace <TSV>` | **診断用**: 探索の全ステップを TSV 出力（全モード対応, §2.2.1）。探索結果には無影響・決定論維持。`--local-only` では無効。 |
| `--qvina-cos <f64>` | `search="qvina2"` 時の勾配方向一致閾値（cos）を上書き。高い=保守的(速度↓精度↑)、低い=攻める(速度↑精度↓)。省略時は config `qvina_cos`（既定 0.90）。**マイナーオプションのため `--help` には非表示**（機能は有効）。 |

出力（stdout）例:

出力は「ヘッダ → 入力分子 → 探索パラメータ → （空行）→ 結果 → （空行）→ 出力ファイル」の順:

```
# IST-Dock  v1.0.1 (git 6967b17)
# dock: single-ligand docking (Vina-compatible, RMSD clustering)
Receptor : receptor.pdbqt  (7895 atoms scored)
Ligand   : ligand.pdbqt  (11 atoms scored)

Search mode                    : TPE
Scoring backend                : Grid
Search box center (x,y,z)      : 47.851, 51.621, 8.550
Search box size (x,y,z)        : 14.650, 14.650, 14.650
Receptor atoms in box          : 970
Ligand torsional DOF (TORSDOF) : 1
Torsions in search space       : 1 searched, 0 skipped (move no scored atom)
Runs                           : 1
Steps per run                  : 1375 (auto)
Seed                           : 42
Intra 1-4 scale                : 0.000 (9 pairs, 7 1-4 pairs)
Mode defaults applied          : n_runs = 1, n_pool_modes = 40
Mode ranking key               : intermolecular (Vina affinity basis; default)
Intra 1-5 scale                : 1.000  (8 pairs)
Intra 1-4 repulsion scale      : 0.000
Metal coord radii              : Zn-N 1.200  Zn-O 1.200  M-N 1.200  M-O 1.200 A  (AutoDock Vina default)
Metal atoms in receptor        : 0 Zn, 0 other metal
Torsion potential scale        : 0.000 (0 of 1 torsions active, 0 move no heavy atom; sp2-sp3 on, search + polish)

Affinity (Vina, kcal/mol)      : -6.7854
Intermolecular energy          : -7.1821 kcal/mol
Intramolecular energy          : 0.1359 kcal/mol
Total (objective)              : -7.0462 kcal/mol
Energy evals                   : 202337 (202337 /run)
Modes (RMSD-clustered)         : 8
  mode  1  affinity= -6.7854  inter= -7.1821
  mode  2  affinity= -6.1712  inter= -6.5319
  mode  3  affinity= -5.4110  inter= -5.7273
  mode  4  affinity= -4.9219  inter= -5.2097
  mode  5  affinity= -4.7099  inter= -4.9852
  mode  6  affinity= -4.2588  inter= -4.5078
  mode  7  affinity= -4.2326  inter= -4.4800
  mode  8  affinity= -4.0677  inter= -4.3055

Output poses                   : out.pdbqt
```

`--native NATIVE.pdbqt` を付けると各モード行の末尾に参照ポーズからの RMSD が付く:

```
  mode  1  affinity= -6.7854  inter= -7.1821  rmsd_to_native= 1.543 Å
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
`--trace <TSV>` で探索の**全ステップ**を TSV 出力する（`drift`/`drift_qvina2`/`qvina2`/`vina`/`tpe` 全モード）。各ステップに
**生成点（BFGS 前）と `bfgs`（最適化後）の 2 行**。探索結果・決定論には無影響（トレースのエネルギー評価は別
カウンタ・rng 不消費で、有無でスコアはビット一致）。`--local-only` では無効。列は**汎用情報→アルゴリズム依存情報**
の順:

| 列 | 区分 | 意味 |
|---|---|---|
| `run` | 汎用 | 独立 run のインデックス（TPE 共有モードは 0）。 |
| `step` | 汎用 | run 内のステップ/提案インデックス。 |
| `energy` | 汎用 | その点の探索目的値（inter+intra, hunt_cap 付, kcal/mol）。 |
| `pos_x/y/z` | 汎用 | リガンド root 重心の**絶対**座標（Å）。 |
| `rot_x/y/z` | 汎用 | **絶対**配向（scaled-axis, rad）。 |
| `torsions` | 汎用 | free torsion の**絶対**角（rad, `;` 区切り）。並び順はヘッダの `# TORSION k ...` に対応（下記）。 |
| `phase` | 依存 | 生成源。MC(`drift`/`drift_qvina2`/`qvina2`/`vina`)=`start`/`mutate`/`skip`/`bfgs`、TPE=`warmup`/`model`/`coverage`/`bfgs`。 |
| `greater_active` | 依存 | TPE `model` 行のみ 0/1（1=g(x) 活性＝観測 27 個以上で exploration 有効）。他は `-`。 |
| `accepted` | 依存 | MC `bfgs` 行のみ Metropolis 受理 0/1。他は `-`。 |

座標は**絶対値**でモード横断比較が可能。用途例: MC の `mutate`（現ポーズの局所変異＝ランダムウォーク）と TPE の
`model`（Parzen 大域サンプル）で**探索の広さ・動態の違い**を比較、`accepted` で MC の受理率、`greater_active` で
TPE の exploration 有効性、生成点→`bfgs` の energy 差で BFGS の寄与を可視化できる。
`awk -F'\t' '$11=="mutate"{...}'` 等で解析。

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
    [--out ranking.tsv] [--poses-out poses.pdbqt --top N] [--pin-threads] [--search MODE]
```

単一受容体に対しライブラリ全分子をドッキングする。**共有グリッドを 1 度だけ構築して全分子で再利用**するため、
`dock` を分子数ぶん繰り返すのと違い、グリッド再構築・受容体パース・プロセス起動が **1 回**で済む（大規模ほど有利）。
ライブラリは TOML マニフェスト（小・デバッグ）か `pack` 済みバイナリ（`.bin`、大規模・memmap streaming）。共通オプション:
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

> 注意: 子は seed コアへ剛体で重ねる前提。**多様性の高いライブラリ（例 DUD-E）では共通コアの再利用率が低く
> 利得が限定的**なことがある（評価は `docs/` を参照）。congeneric 最適化シリーズで効果が大きい。

#### 2.3.2 クラスタリングせずそのまま使う場合（平坦/singleton スクリーニング）

**用途**: 多様な化合物を単純に全件ドッキングしたい（クラスタリングするほどでない）場合。各リガンドを
**1 クラスタ（seed のみ・children なし・`core_atoms` 空＝全自由度ドッキング）** にする。`dock` と**厳密に同一の
探索・スコア（ビット一致）**でありながら、pocket を書かず `[box]` を共有するのでグリッドは 1 度だけ構築され全
リガンドで再利用される。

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
| `--search MODE` | `tpe` | 探索モード（`tpe`/`drift`/`drift_qvina2`/`qvina2`/`vina`）。既定 `tpe` が低予算プリセット（n_runs=1+局所チェーン＋スキップ＋剛直軽量化）でスクリーニング推奨。 |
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

## 3. 設定ファイル（TOML）

注釈付きの雛形は **`configs/dock.example.toml` / `configs/screen.example.toml`**（`[box]` の center/size を
ターゲット値に置き換えて使う）。`dock`/`screen` 共通の最小例:

```toml
[box]
center = [-1.99, 14.25, 16.24]   # 探索ボックス中心 [x,y,z] Å（必須）
size   = [20.0, 20.0, 20.0]      # ボックス寸法 [x,y,z] Å（必須）

[run]
seed     = 42
n_runs   = 8                     # 省略可（未指定ならモード別既定: tpe=1, vina/qvina2=8, drift/drift_qvina2=60）
scoring  = "grid"                # ★ 速度のため grid 推奨（既定は "direct"）
```

### `[run]` パラメータと既定値

| キー | 既定 | 説明 |
|---|---|---|
| `seed` | 42 | 乱数シード（決定論）。 |
| `n_runs` | モード別（下記） | 独立 run 数（網羅性）。**未指定時の既定は探索モードで変わる**: `tpe`=1（dock/screen 共通・局所チェーンで restart 代替）、`vina`/`qvina2`=8、`drift`/`drift_qvina2`=60。`vina`・本来の `qvina2` の n_runs は AutoDock Vina の exhaustiveness に対応（Vina 既定=8）。`drift`/`drift_qvina2` は軽い run の best-of-N なので既定 60。明示指定すればモードに依らずその値を使う（vina で大きな値を指定すると Vina の n_runs/8 倍遅くなる）。**tpe は局所チェーンで restart を代替し低 n_runs 化**（標準 Astex85×10seed で Vina exh=8 に肉薄しつつ eval 20×・wall ~9× 軽量。`docs/results.202607151422`）。より高精度が要るなら config で `n_runs` を上げる。 |
| `n_steps` | 0 | per-run の MC ステップ数。**0=自動**（可動原子数×torsion 上限で算出）。 |
| `scoring` | `"grid"` | 探索の分子間評価。`"grid"`=Vina グリッド補間（高速・**既定**）/ `"direct"`=直接原子間(SIMD)。 |
| `grid_margin` | 2.0 | grid 探索ボックスの余白（Å）。探索中に原子が箱外へはみ出しても正しいグリッド値を引く緩衝。小さいほど**構築が速く省メモリ**だが、境界近傍のボーダーライン標的が退行しうる（実測: 0 で一部退行、2 で全標的 RMSD<2Å 中立）。環境変数 `IST_GRID_MARGIN` で更に上書き可（デバッグ用）。 |
| `search` | `"tpe"` | 探索モード。**`"tpe"`=既定**（共有 TPE の低予算プリセット, n_runs=1+局所チェーン＋スキップ＋剛直軽量化, dock/screen 共通。下記）/ `"drift"`=ドリフト鎖 ILS（旧称 standard・決定論・高速）/ `"drift_qvina2"`=ドリフト鎖＋局所探索スキップ（ist 独自, n_runs=60）/ `"qvina2"`=**本来の QuickVina2 相当**（Vina 忠実 MC＋局所探索スキップ, exhaustiveness=8）/ `"vina"`=Vina 忠実 MC（毎ステップ収束 BFGS）。`--search` で上書き可。 |
| `qvina_cos` | 0.90 | `drift_qvina2`/`qvina2` の勾配方向一致閾値（cos）。低いほどスキップ多＝速度↑精度↓。`--qvina-cos` で上書き可。 |
| `hunt_cap` | 10.0 | 探索中の正エネルギー上限（Vina curl）。激突ポーズの暴走を抑え深い極小へ抜けやすくする。`1e9` で無効化。polish は常に無効（authentic）。 |
| `chain_iters` | **35** | ILS 各ステップの局所最適化反復（浅く保ち基底間をドリフト）。直線探索の warm-start と併せて 35（Astex でエネルギー・RMSD 中立のまま高速化）。 |
| `polish_iters` | 20 | 代表ポーズの最終厳密 f64 精密化反復。 |
| `n_pool_modes` | **モード別**: `tpe`=**40** / 他=**20** | **run 内のプール**に保持する最大ポーズ数（`cluster_insert` の上限）。AutoDock Vina の `num_saved_mins`（= `n_poses`）に対応する枠。**Vina の CLI 既定は 9** なので Vina より広い。`tpe` は `n_runs`=1 でマージ段への供給が 1 プール分しかないため広く取る（根拠は下記「モード別の既定値」）。 |
| `polish_modes` | **20** | **run 間のマージ**で残す代表モード数（= 厳密 f64 で精密化する件数）。AutoDock Vina の run 間マージ上限（`merge_output_containers` の `max_size = mc.num_saved_mins`）に対応。**Vina の CLI 既定も 9**。 |
| `n_output_modes` | 9 | **最終出力**する最大モード数（Vina 流マルチモデル）。AutoDock Vina の `--num_modes` に対応。旧名 `n_modes` は alias として読めるが、意味は出力数だけに変わった。 |
| `cluster_rmsd` | 2.0 | **run 間のマージと最終出力**のポーズ RMSD クラスタリング閾値（Å）。 |
| `min_rmsd` | 1.0 | **run 内のプール**でポーズを区別する RMSD 閾値（Å）。AutoDock Vina の `min_rmsd` に対応し、既定も同じ。Vina は 2 段で別の基準を使うため分けている。 |
| `early_stop_patience` | 0 | 早期停止（0=無効）。収束ベース停止はハード標的を退行させうるため opt-in。 |
| `temp_init` / `temp_final` | 1.0 / 1.0 | Metropolis 温度（既定は固定温度。`init>final` で焼きなまし=opt-in）。 |
| `intra_14_scale` | 0.0 | リガンド分子内エネルギーで **1-4 ペア**（結合グラフ距離がちょうど 3）に掛ける係数。**0.0 = AutoDock Vina と同じ規則**（1-4 を数えない）。1.0 にすると 1-4 を 1-5 以降と同じ重みで数える。 |
| `intra_15_scale` | 1.0 | 分子内エネルギーで **1-5 以降のペア**（距離 4 以上）に掛ける係数。**1.0 = AutoDock Vina と同じ。** |
| `intra_14_repulsion_scale` | 0.0 | 1-4 ペアに**反発項だけ**を入れる係数（0.0 = 無効）。Vina の分子内項をそのまま 1-4 に入れると引力も一緒に入って折りたたみを促すため、立体障害だけを表現したいとき用。 |
| `torsion_scale` | 0.0 | ねじれポテンシャルの係数（0.0 = 無効 ＝ AutoDock Vina と同じ）。sp2-sp3 単結合などの回転障壁を加える。 |
| `torsion_sp2_sp3` | true | `torsion_scale > 0` のとき、sp2-sp3 単結合の規則を使うか。 |
| `torsion_polish_only` | false | ねじれポテンシャルを最終精密化だけに掛けるか（探索中は掛けない）。 |
| `rank_key` | `inter` | **最終順位**（出力モードの並べ替え）のキー。`inter`=分子間のみ（既定、Vina の `REMARK VINA RESULT` の基準）/ `inter_intra`=分子間＋分子内（**AutoDock Vina の `poses.sort()` と同じ組み合わせ**）/ `objective`=polish の全目的関数。別名 `inter+intra` / `total` も可。run 内プールの保持キーは変えない（そちらは `rank_by_objective`）。<br>実測（HOLOGAP tier F 3249 run, tpe）: `inter_intra` は 1 位が 33.4% (1086/3249) の run で入れ替わるが top-1 は 22.4% (727/3249) → 21.5% (699/3249) と **−28 run（p=0.0203）**。悪化は R0 に集中（44.7% 354/792 → 41.5% 329/792, p=0.000346）。既定 `inter` が有利。 |
| `rank_by_objective` | false | 候補の保持と最終順位を**全目的関数**（分子間＋箱の罰則＋分子内＋ねじれ）で付けるか。**既定 false** は AutoDock Vina と同じで、最終順位は分子間だけで付ける。 |
| `metal_coord_radius` | 1.2 | 金属が**水素結合の受容原子**（N/O）と対になるときの実効半径（Å）。**1.2 = AutoDock Vina。** 4 つの組（Zn-N, Zn-O, 他の金属-N, 他の金属-O）だけに効き、炭素や硫黄など受容原子でない相手は 1.2 のまま。 |
| `[run.metal_radii]` | 全組 1.2 | 組ごとに実効半径を指定する表（`zn_n` / `zn_o` / `zn_ndon` / `zn_s` / `zn_f` / `zn_c` / `zn_p` / `other_n` / `other_o` / `other_ndon` / `other_s` / `other_f` / `other_c` / `other_p`）。省略した欄は `metal_coord_radius` の値。受容原子でない相手に届くのはこの表だけ。 |
| `metal_hbond` | true | 金属が関わるペアに水素結合項を入れるか。**true = AutoDock Vina。** false は切り分け用（反発だけを残す）。 |
| `metal_hbond_all` | false | 金属が関わるペアで、相手の供与体／受容体の型付けを**見ずに**水素結合項を入れるか。false = AutoDock Vina。true にすると金属と窒素・酸素・硫黄・フッ素の組は型に依らず項を持つ（炭素・リン・重ハロゲンは対象外）。`[run.metal_radii]` の `zn_n = 0.70, zn_ndon = 0.70` と組で使う。 |

#### モード別の既定値

`[run]` の各パラメータは、**探索モードごとに別の既定値**を持てる。設定ファイルで
**明示されていないキーだけ**がモード別の値になり、**明示した値は常に優先される**。

実効モードは `--search`（CLI）> `[run] search` > `tpe`（既定）の順で決まる。
モード別既定が入った項目は起動時に表示される。

```
Mode defaults applied          : n_runs = 1, n_pool_modes = 40
```

現在の設定（`config.rs` の `mode_defaults`）:

| キー | `tpe` | `drift` / `drift_qvina2` | `vina` / `qvina2` | 全モード共通の既定 |
|---|---|---|---|---|
| `n_runs` | **1** | **60** | **8** | （モード別のみ） |
| `n_pool_modes` | **40** | 20 | 20 | 20 |

モード別既定を持たない保持関連の項目は全モード共通である:
`polish_modes` 20 / `n_output_modes` 9 / `cluster_rmsd` 2.0 Å / `min_rmsd` 1.0 Å /
`rank_key` `inter` / `intra_14_scale` 0.0。**このうち `min_rmsd`・`n_output_modes`・
`intra_14_scale` は AutoDock Vina と同じ値**で、`n_pool_modes`・`polish_modes` は
Vina（CLI 既定 9）より広い。`rank_key` は Vina（`inter + intra`）と意図的に違える
（`inter_intra` は実測で劣る。§3 の `rank_key` の行を参照）。

`tpe` の `n_pool_modes` が 40 なのは、`n_runs`=1 で **run 間マージに入る候補が 1 本の
プール分しかない**ため。HOLOGAP v0.1 tier F（3249 run）の実測:

| `n_pool_modes` | top-1 | sampling | 出力 N | 出力枠 9 を埋める run | CPU 比 |
|---|---|---|---|---|---|
| 9 | 22.4% (727/3249) | 34.3% (1114/3249) | 4.36 | 0.5% (17/3249) | 1.000 |
| 20 | 22.4% (727/3249) | 37.9% (1230/3249) | 7.10 | 43.0% (1398/3249) | 1.011 |
| 30 | 22.3% (724/3249) | 38.9% (1265/3249) | 8.06 | 68.4% (2221/3249) | 1.021 |
| **40** | 22.3% (724/3249) | **39.6% (1285/3249)** | 8.50 | 82.3% (2674/3249) | **1.029** |
| 60 | 22.3% (723/3249) | 39.8% (1294/3249) | 8.83 | 93.2% (3027/3249) | 1.037 |

逐次の sampling の利得は +116（p=1.1e-31）→ +35（p=7.9e-08）→ +20（p=8.8e-05）→
**+9（p=0.064）** と逓減し、40→60 で有意性を失う。そこで 40 で止めている。
**top-1 はどの段でも動かない**（9→60 の累積で −4 run、各遷移すべて有意差なし）。
`n_pool_modes` は保持するポーズ数を増やすだけで、順位付けの能力は変えない。
Astex 85 標的 × 3 seed（対称性考慮 RMSD）でも向きは一致する（sampling +2 run、
255 run では有意差を検出できない）。

`drift`（`n_runs`=60）と `vina`（`n_runs`=8）は 20 のままである。下げる余地が無いことを
HOLOGAP tier F（3249 run）で確かめた:

| モード | `n_pool_modes` | top-1 | sampling | 出力枠 9 を埋める run | CPUh |
|---|---|---|---|---|---|
| `drift` | 5 | 24.8% (806/3249) | 42.6% (1385/3249) | 75.9% (2465/3249) | 21.320 |
| `drift` | 10 | 24.8% (806/3249) | 43.2% (1405/3249) | 90.6% (2945/3249) | 21.371 |
| `drift` | 15 | 24.8% (806/3249) | 43.5% (1413/3249) | 96.0% (3120/3249) | 21.399 |
| `drift` | **20** | 24.8% (806/3249) | **43.6% (1418/3249)** | 98.0% (3184/3249) | 21.391 |
| `vina` | 5 | 23.7% (769/3249) | 35.3% (1148/3249) | 10.3% (335/3249) | 38.316 |

`drift` は 5 で sampling が −33 run（p=0.00022）、`vina` は 5 で **−177 run**（p=1.7e-49）
落ちる。一方 **CPU は変わらない**（`drift` 21.320 対 21.391 CPUh、`vina` 38.316 対
38.387 CPUh、`evals/run` はいずれも 1.000 倍）。探索本体が計算量を支配し、保持処理は
無視できる規模なので、**下げても安くならず精度だけ落ちる**。

#### 必要な `n_pool_modes` は `n_runs` で決まる

run 間マージへの供給は `n_runs × n_pool_modes` である。`n_runs` が小さいモードほど
大きなプールが必要になる。

| モード | `n_runs` | `n_pool_modes`=5 のときの供給 | そのときの出力枠 9 の充足 | 既定 |
|---|---|---|---|---|
| `tpe` | 1 | 5 | （未測定。9 で 0.5% (17/3249)） | **40** |
| `vina` / `qvina2` | 8 | 40 | 10.3% (335/3249) | 20 |
| `drift` / `drift_qvina2` | 60 | 300 | 75.9% (2465/3249) | 20 |

供給が 40 件では 2.0 Å 以上離れた代表を 9 件そろえられず、300 件なら足りる。

#### `n_pool_modes` は sampling 専用のノブである

**3 モードすべてで top-1 が動かない。**

| モード | スキャン範囲 | top-1 の変化 | 判定 |
|---|---|---|---|
| `tpe` | 9 → 60 | −4 run | 各遷移すべて有意差なし |
| `drift` | 5 → 20 | **±0 run（不一致 0 件）** | p=1 |
| `vina` | 5 → 20（`polish_modes` 9） | +3 run | p=0.453 |

`n_pool_modes` は保持するポーズの数を増やすだけで、順位付けの能力は変えない。
ドッキング成功率（top-1）を上げたいなら別の軸が必要である。

**新しいモード別既定を足すには `mode_defaults` にキー名と値を 1 行加えるだけでよい。**
注入は TOML の生ドキュメント段で行うため、`[run]` の全 51 パラメータに使える
（フィールドごとの分岐は不要）。

#### ポーズ保持の 3 段と、それぞれの上限

ポーズは 3 段で絞られ、各段の上限は**独立した別の変数**が持つ。前段が後段より狭いと後段の指定値には
届かないが、動作上の問題はないので起動時に警告だけ出して続行する。

| 段 | 何をするか | 上限 | 既定 | RMSD 閾値 | AutoDock Vina の対応 |
|---|---|---|---|---|---|
| 1. run 内プール | 各 run が訪れた局所最小を受理/非受理を問わず保持（`cluster_insert`） | `n_pool_modes` | **20** | `min_rmsd` 1.0 | `num_saved_mins` = `n_poses` = **9** |
| 2. run 間マージ | 全 run のプールを集約し大域ソート＋貪欲クラスタで代表を選び、**全件を厳密 f64 で精密化** | `polish_modes` | **20** | `cluster_rmsd` 2.0 | `merge_output_containers` の `max_size = mc.num_saved_mins` = **9**（閾値は 2 Å 固定） |
| 3. 最終出力 | 精密化でポーズが寄るので再クラスタし、`rank_key` 昇順で出力 | `n_output_modes` | **9** | `cluster_rmsd` 2.0 | `--num_modes` = 9 |

**既定 20 / 20 / 9 は AutoDock Vina（9 / 9 / 9）より広い保持である**（2026-11-27 に 9/9/9 から変更）。
変更の根拠は Vina への追従ではなく実測である。Vina の CLI 既定が 9/9/9 であることは
`main.cpp` の `v.global_search(exhaustiveness, num_modes, min_rmsd, max_evals)`、
`vina.cpp` の `parallelmc.mc.num_saved_mins = n_poses;`、`parallel_mc.cpp` の
`merge_output_containers(task_container, out, mc.min_rmsd, mc.num_saved_mins);` から辿れる
（`monte_carlo.cpp` の `// 20 - max size` は古いコメントで、`monte_carlo.h` の既定
`num_saved_mins(50)` も `vina.cpp` が上書きするため効かない）。
探索の評価回数は上限に依らずほぼ不変で、増分は保持処理だけである（`n_pool_modes` を 1000 まで
上げても 1.23 倍、`evals` は 1.004 倍。HOLOGAP の 1 系で実測）。

HOLOGAP v0.1 tier F（3249 run）での 9/9/9 からの変化:

| 変更 | top-1 | sampling | CPU |
|---|---|---|---|
| `n_pool_modes` 9→20 | 不変（不一致 1 対 1, p=1） | 34.3% (1114/3249) → 37.8% (1228/3249)（+114, p=2.8e-33） | +0.6% |
| `polish_modes` 9→20（tpe, `n_runs`=1） | 不変（不一致 0 件） | 37.8% (1228/3249) → 37.9% (1230/3249)（+2, p=0.79） | +0.3% |
| `polish_modes` 9→20（drift, `n_runs`=60） | 不変（不一致 1 件） | 42.9% (1394/3249) → 43.6% (1418/3249)（+24, p=0.0027） | +0.4% |

`polish_modes` はマージ段への供給（`n_runs` × `n_pool_modes`）が足りてはじめて効く。
`n_runs`=1 の tpe では 1 プール分しか集まらず 2.0 Å クラスタで 9 件前後で尽きるため効果は小さい。
`n_runs`=60 の drift では出力枠 9 を埋める run が 61% (1985/3249) → 98% (3184/3249) に増える。

警告は 2 種類ある。

- `n_output_modes > polish_modes`: 精密化済みが `polish_modes` 件しか無いので出力はそこで止まる。
- `polish_modes > n_runs × n_pool_modes`: マージ段に供給される代表がその件数に届かない。

#### `tpe` モード（TPE=Tree-structured Parzen Estimator）
`--search tpe` / `search = "tpe"` で選択。TPEvina-2.0（PSOVina 派生）の TPE を移植したもの。各次元を
独立 Gaussian Parzen 混合でモデル化し、良観測（lower）近傍から候補をサンプル→ BFGS 局所最適化→観測更新を
繰り返す（前半はウォームアップの一様ランダム）。局所最適化・スコア・grid は他モードと共通機構を再利用。
- **決定論**: seeded `ChaCha8Rng` で駆動し**同一 seed でビット一致**。
- **既定＝共有観測モード（`tpe_shared=true`）**: 総予算 `n_runs×auto_n_steps` を **1 本の共有観測プール・単一
  モデルで逐次探索**（warmup 1 回のみ・前回結果を再利用）。独立多始点（各 run が別 warmup/観測/モデル）は初期
  依存性の小さい TPE では冗長なため、これを排して効率化する。Astex 実測（`docs/results.202607111622`）:
  - **同予算(n_runs=8)で旧・独立モードを上回る**（探索62 成功率 94.6→95.2%・meanScore −9.5703→−9.5790, 時間同等）。
  - **同精度なら ~1.3–1.5× 高速**（`n_runs=5–6` で独立 n_runs=8 の成功率に到達, 時間 −20〜30%）。
  - 利得源は**観測共有**そのもの。任意ノブ `tpe_reanchor_period`（0=単一アンカー[既定] / >0 で N 提案ごと探索的
    restart）・`tpe_coverage_weight`（0=無効[既定] / >0 で未踏域重点。Astex では利得なし）は既定 off。
  - meanRMSD は微増するが成功率は非退行〜改善（score-RMSD 乖離）。
- **ステップ予算**: `n_steps=0`（自動）で `auto_n_steps_tpe`（vina より多め＝モデル用ウォームアップ確保）。
- **ハイパーパラメータは config `[run]` で可変**（未指定なら TPEvina 準拠の既定）:
  `tpe_ei_candidates`(25, EI 候補数) / `tpe_startup_ratio`(0.05, warmup 比) / `tpe_step_ratio`(0.10, auto n_steps 係数・大=深) /
  `tpe_lower_cap`(10) / `tpe_greater_cap`(10, Parzen カーネル上限) / `tpe_density_reuse`(6, モデル再構築回数)。
  加えて `chain_iters`(35, 1 提案あたり BFGS 反復) / `n_runs`（tpe 既定 1。局所チェーンで restart を代替）。
- **局所チェーン（`tpe_local_chain` K）＝CLI 既定 ON**: 共有モードで各提案の初期 BFGS 後、competitive な basin
  （初期 energy が `best_so_far + tpe_local_chain_margin` 以下）に対し Drift 流の短い MC チェーン（mutate+BFGS+
  Metropolis を K 歩）を回して精密化＝MC の持続滞在(dwelling)を移植。**explore 律速で native が最深な標的の dwelling
  失敗を救済**（例 1lpz 8.15→1.8Å, aff −10.58/inter −14.60）。低 n_runs で独立 restart を代替し**省コスト化**する
  （`docs/results.202607121032`,`.121135`）。**CLI 既定プリセット（`tpe`）＝dock/screen 共通の単一プリセット**（旧
  dock tpe(n_runs=3) と旧 screen tpe_fast(n_runs=1) を 2026-07-15 に一本化。config の各 `tpe_*` / `n_runs` で上書き可）。
  既定値（10seed 全85 で **68.8%/−9.0757/284k ev/3.04s wall**＝Vina exh=8(70.8%) に肉薄・eval 20×/wall ~9× 軽量,
  `docs/results.202607151422`）:
  - **`n_runs=1` + `tpe_local_chain=15` + `tpe_local_chain_scale=0.75`**（<1.0 で変異幅縮小＝walk-off 抑制）。
  - **局所探索スキップ `tpe_skip_local=true`**（QuickVina2 相当）で冗長 basin への初期 BFGS を省く。skip はモデルを
    良 basin へ集中させるため margin を skip 対象別に分離する（下記）。`tpe_skip_cos=0.90`（勾配方向一致閾値・高いほど
    保守的＝スキップ少）。
  - **margin 分割**: `tpe_local_chain_margin=2.0`（skip 有効＝剛直側の狭ゲートで連鎖の過剰発火を抑制）／
    **`tpe_nonskip_local_chain_margin=4.0`**（skip 無効＝柔軟側の広ゲートで精度回収）。旧「skip 時は一律 margin=2.0 で
    精度非退行」は Astex24 小標本の誤りで全85では柔軟を巻き添えに −3.5pt 退行、剛直 2.0・柔軟 4.0 の分割が正解
    （`docs/results.202607141930`）。攻めるなら margin=1.0 や `tpe_local_chain=0`（連鎖無効）。
  - **skip の TORSDOF ゲート `tpe_skip_torsdof=7`**: `free_torsions.len() < 7` の剛直のみスキップし、中〜高自由度
    (T≥7)では無効化＝BFGS 温存。スキップの精度コストは高DOF に集中する（native 盆地が難で BFGS 省略が native 消失に
    直結, `docs/results.202607141810*`）。`0`=全リガンドに適用で旧挙動とビット一致。
  - **剛直の TORSDOF 条件付き軽量化**（`free_torsions.len() < tpe_rigid_torsdof=6` の剛直に適用）:
    (a) 局所チェーンを **`tpe_rigid_local_chain=8`** へ切替（剛直・低自由度デコイが Vina 関数の偽陽性深極小を掘り
    early 濃縮 EF1% を下げる問題への対策, `HANDOFF.ef1_diagnosis.md`）、(b) n_steps を **`scale(T)=min(1, tpe_rigid_step_scale
    + tpe_rigid_step_per_tors·T)`**（既定 `0.7 + 0.05·T`＝T=6 で満額 1.0）へ多段階縮小（`tpe_rigid_step_floor=200` が下限）。
    **当初 K=0/BASE=0.5 は剛直 native(1u4d/1ke5/1tow,T2-4)の pose を −1.6/−2.4pt 退行させたため K=8/BASE=0.7 を採用**
    （affinity＝スコアは中立でも RMSD は退行＝スコアのみの小標本評価は不可。剛直チェーンの wall コストはほぼ無い,
    `docs/results.202607141930`）。EF1%/throughput 最優先なら config で `tpe_rigid_local_chain=0` へ。
  - **ライブラリ既定（`TpeParams::default`）は全機構 OFF**（`tpe_local_chain=0` かつ `tpe_skip_local=false`, 剛直軽量化も
    OFF）＝素の共有 TPE とビット一致（再現性契約）。上記プリセットは **CLI 層でのみ** 適用し、config で `tpe_*` を明示
    すると上書きする。
- 品質は標的依存（深い漏斗の標的で良好、探索性の要る標的では drift に劣ることがある）。

**既定 `tpe` が既に低予算プリセット（`n_runs=1`＋局所チェーン＋スキップ＋剛直軽量化）＝スクリーニング推奨設定**。
精度を上げたい場合のみ config で `n_runs` を増やす（局所チェーンが restart を代替するため通常は 1 で十分）:
  ```toml
  [run]
  search  = "tpe"
  scoring = "grid"
  # n_runs = 1        # 既定（低予算）。精度最優先なら 2–3 に増やす（wall はほぼ線形に増加）
  ```

**旧・独立モード（`tpe_shared=false`）**: 従来の独立 n_runs 探索へ戻す（`docs/results.202607100834` とビット一致）。
この独立モードでの補足知見:
- **既定パラメータは精度パレート最適**（Astex OFAT, `docs/results.202607111515`）: ei/step/chain/n_runs を振っても
  既定の meanScore を上回れない（`chain_iters↑`/`step_ratio↑`/`n_runs↑` は逆効果か ROI 極小）。
- **速度プリセット「tpe-fast」**（独立モードで ~10% 高速・成功率非退行・meanScore ほぼ不変。共有既定では基本不要）:
  ```toml
  [run]
  search            = "tpe"
  scoring           = "grid"
  n_runs            = 8
  tpe_shared        = false
  tpe_ei_candidates = 8    # 既定 25 → 提案あたり密度評価を削減（速度の主レバー）
  tpe_density_reuse = 15   # 既定 6 → モデル再構築を増やし ei 削減の精度劣化を無コスト補償
  ```

### `[screen]` パラメータ（`screen` のみ）

| キー | 既定 | 説明 |
|---|---|---|
| `prune_threshold` | 0.0 | seed の目的関数がこれを上回るクラスタは子を全スキップ（一括棄却）。 |
| `local_iters` | 120 | 子分子の R 基 torsion 局所最適化の最大反復。 |

> **推奨**: 速度重視なら `scoring = "grid"` を明示。grid は受容体ポテンシャルをオンデマンドで補間し、探索を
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
  - 柔軟マクロ環（meeko の `CG0/G0` グルー擬原子）は **対応済み**（`CG0`→脂肪族炭素として採点、`G0`→
    非採点ダミー）。剛体化（`--rigid_macrocycles`）入力も可。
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
CLI 単体ではクラスタサイズ分布の統計を出力する診断用途。`read_ism` / `morgan_fps` / `cluster_by_tanimoto` /
`mcs_of` は `build_library.py` からモジュールとして import されるコア関数。

---

## 6. リポジトリ構成

```
crates/ist-core   原子型・Vina スコア・幾何・grid・SIMD カーネル … 純計算
crates/ist-io     PDBQT パーサ・TOML config・クラスタライブラリ I/O
crates/ist-dock   ligand(torsion木)・optimizer(BFGS)・search(MC)・energy・screen・phases
crates/ist-cli    バイナリ `ist-dock`（score / dock / screen / pack）
tools/             ist_screening.py（平坦/singleton スクリーニング実行, §2.3.2）
tools/preprocess/  クラスタライブラリ前処理スクリプト（build_library.py 等, §5）
configs/           注釈付きサンプル設定（dock.example.toml / screen.example.toml）
```

主要アルゴリズム: Iterated Local Search（MC＋BFGS, 解析的勾配）/ Vina 互換スコア（grid 補間 or 直接 SIMD）/
RMSD ポーズクラスタリング / scaffold 固定ドッキング（Kabsch 重ね合わせ）。
