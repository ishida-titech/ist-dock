#!/usr/bin/env python3
"""MANUAL.md の [run] 既定値表を config.rs の実際の既定と突き合わせる

人が表を目で保守するのをやめ、機械的に検査する。exit 0/1。
2026-11-27 導入時点で `chain_iters` が MANUAL 30 / 実装 35 とずれていた。

enum や Option を既定に持つ項目は値をソースから一意に決められないため、
EXPECT に「何と比較すべきか」を明示する（空なら検査対象外）。
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"],
                           capture_output=True, text=True,
                           check=True).stdout.strip())
CFG = ROOT / "crates/ist-io/src/config.rs"
MAN = ROOT / "MANUAL.md"

# 値がソースから直接読めない項目の期待値。空文字 = 検査しない（理由を併記）。
# モード別既定を持つキー（config.rs の mode_defaults）は別扱いにする:
#   MANUAL が「モード別」と書いていれば mode_defaults にそのキーがあることを検査し、
#   数値を書いていれば（モード別既定があるのに固定値を書いている＝古い）NG にする。
MODE_MARK = "モード別"
# モード別既定の**もう 1 つの経路**: TOML への注入（mode_defaults）ではなく、
# `RunOpts::resolve_*` が実行時に解決するキー。値はモードごとの match 式なので
# 表の 1 セルには書けない。ここではキー名と解決関数の対応だけを持ち、その関数が
# config.rs に実在することを検査する（関数名が変わればこの検査が落ちる）。
MODE_RESOLVED = {
    "skip_local": "resolve_skip_local",
}
EXPECT = {
    "n_runs": "",            # None（モード別。resolve_n_runs で解決）
    "scoring": "grid",       # Scoring::default()
    "ranking": "polish",     # Ranking::default()
    "search": "tpe",         # SearchMode::default()
    "rank_key": "inter",     # None → resolve_rank_key() が Inter
    "temp_init": "",         # 表の 1 行が temp_init/temp_final を兼ねる
    "metal_coord_radius": "1.2",  # ist_core::scoring::DEFAULT_METAL_COORD_RADIUS
}
# 既定値表以外の表にも同名のキーが出るため、既定値表の範囲だけを見る
TABLE_START = "### `[run]` パラメータと既定値"


def mode_default_keys():
    """config.rs の mode_defaults 関数が扱うキー名の集合"""
    src = CFG.read_text(encoding="utf-8")
    m = re.search(r"pub fn mode_defaults\(.*?\n\}", src, re.S)
    if not m:
        sys.exit("config.rs に mode_defaults が無い（検査の前提が崩れている）")
    return set(re.findall(r'\("(\w+)",\s*"', m.group(0)))


def source_defaults():
    src = CFG.read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"fn default_(\w+)\(\)\s*->\s*\w+\s*\{(.*?)\n\}", src, re.S):
        body = [l.strip().rstrip(",") for l in m.group(2).split("\n")
                if l.strip() and not l.strip().startswith("//")]
        if body:
            out[m.group(1)] = body[-1]
    blk = re.search(r"impl Default for RunOpts \{(.*?)\n\}\n", src, re.S)
    if blk:
        for line in blk.group(1).split("\n"):
            m = re.match(r"\s*(\w+):\s*([^,]+),\s*$", line)
            if m and "default_" not in m.group(2):
                out.setdefault(m.group(1), m.group(2).strip())
    return out


def manual_rows():
    man = MAN.read_text(encoding="utf-8")
    i = man.find(TABLE_START)
    if i < 0:
        sys.exit(f"MANUAL.md に見出し {TABLE_START!r} が無い（検査の前提が崩れている）")
    j = man.find("\n#### ", i + 1)  # 次の小見出し（3 段の節）で打ち切る
    seg = man[i:j if j > 0 else len(man)]
    rows, seen = [], set()
    for key, val in re.findall(r"^\|\s*`([a-z_0-9\[\]\.]+)`[^|]*\|\s*([^|]*?)\s*\|", seg, re.M):
        if key not in seen:          # 同名は最初の 1 行だけ見る
            seen.add(key)
            rows.append((key, val))
    return rows


def norm(x):
    """表記ゆれを落とす。MANUAL は TOML 表記で `"grid"` と書き、ソースは grid。"""
    return x.replace("**", "").replace("`", "").strip().strip('"').strip("'")


def prose_default_claims():
    """MANUAL.md / configs の**散文・コメント**にある「既定は X」という主張を拾う

    2026-11-28 に、MANUAL の既定値表は正しいのに設定例のコメントが
    `scoring` の既定を "direct"（実際は grid）と書いていた誤りを見逃した。
    表だけ見ていては足りないので、`既定は "X"` の形の主張も実装と突き合わせる。
    """
    # 「既定は X」を拾う。ただし **ist-dock 自身の既定**に限る。
    # AutoDock Vina など他エンジンの既定を述べている行（「Vina の CLI 既定は 9」）は
    # 比較対象が違うので除く。直前に別エンジン名があるかで判定する。
    pat = re.compile(r'既定は\s*[`"]?([A-Za-z0-9_.]+)[`"]?')
    other_engine = re.compile(r"(Vina|AutoDock|QuickVina|qvina)[^。]{0,24}既定は")
    out = []
    for f in (MAN, ROOT / "configs/dock.example.toml",
              ROOT / "configs/screen.example.toml"):
        if not f.exists():
            continue
        for n, line in enumerate(f.read_text(encoding="utf-8").split("\n"), 1):
            if line.lstrip().startswith("|"):
                continue  # 表は manual_rows 側で検査する
            m = pat.search(line)
            if not m:
                continue
            if other_engine.search(line):
                continue  # 他エンジンの既定を述べている行
            # 同じ行で言及されているキー名を拾う（`key` か key = の形）
            keys = set(re.findall(r"`(\w+)`", line)) | set(
                re.findall(r"^\s*#?\s*(\w+)\s*=", line))
            out.append((f.name, n, m.group(1), keys, line.strip()[:90]))
    return out


def main():
    src, rows = source_defaults(), manual_rows()
    mkeys = mode_default_keys()
    ng, checked, skipped = [], 0, []
    cfgsrc = CFG.read_text(encoding="utf-8")
    for key, man_val in rows:
        # resolve_* が解決するモード別既定: 解決関数の実在と MANUAL の表記を見る
        if key in MODE_RESOLVED:
            checked += 1
            fn = MODE_RESOLVED[key]
            if f"pub fn {fn}(" not in cfgsrc:
                ng.append((key, norm(man_val),
                           f"config.rs に {fn} が無い（検査の前提が崩れている）"))
            elif MODE_MARK not in man_val:
                ng.append((key, norm(man_val),
                           f"モード別（{fn} が解決する）"))
            else:
                skipped.append((key, f"モード別既定あり（{fn} が解決）"))
            continue
        # モード別既定を持つキー: MANUAL と mode_defaults の整合だけを見る
        if key in mkeys or MODE_MARK in man_val:
            checked += 1
            if key in mkeys and MODE_MARK in man_val:
                skipped.append((key, f"モード別既定あり（mode_defaults に登録済み）"))
            elif key in mkeys:
                ng.append((key, norm(man_val), f"モード別（mode_defaults に {key} がある）"))
            else:
                ng.append((key, norm(man_val), "mode_defaults に登録が無い"))
            continue
        want = EXPECT.get(key, src.get(key))
        if want is None:
            skipped.append((key, "config.rs に既定が見つからない"))
            continue
        if want == "":
            skipped.append((key, "EXPECT で検査対象外"))
            continue
        a, b = norm(man_val), norm(want)
        try:
            ok = abs(float(a) - float(b)) < 1e-9
        except ValueError:
            ok = a.lower() == b.lower()
        checked += 1
        if not ok:
            ng.append((key, a, b))
    # 散文・コメント中の「既定は X」を実装と突き合わせる
    mkeys = mkeys  # noqa: F841  (上で定義済み)
    prose_ng = []
    prose_checked = 0
    for fname, n, claimed, keys, text in prose_default_claims():
        cand = [k for k in keys if k in src or k in EXPECT or k in mkeys]
        if not cand:
            continue  # どのキーの既定を指すか決まらない行は対象外
        key = cand[0]
        prose_checked += 1
        if key in mkeys:
            prose_ng.append((fname, n, key, claimed,
                             "モード別既定なのに固定値を主張", text))
            continue
        want = norm(str(EXPECT.get(key, src.get(key, ""))))
        got = norm(claimed)
        try:
            ok = abs(float(got) - float(want)) < 1e-9
        except ValueError:
            ok = got.lower() == want.lower()
        if not ok:
            prose_ng.append((fname, n, key, got, want, text))
    print(f"検査 {checked} 件 / 対象外 {len(skipped)} 件 / 表の行 {len(rows)} 件 "
          f"/ 散文の既定主張 {prose_checked} 件")
    for key, why in skipped:
        print(f"  skip {key}: {why}")
    if ng or prose_ng:
        if ng:
            print(f"\nNG {len(ng)} 件（既定値表が実装と違う）:")
            for key, a, b in ng:
                print(f"  {key}: MANUAL={a} / 実装={b}")
        if prose_ng:
            print(f"\nNG {len(prose_ng)} 件（散文・コメントの既定主張が実装と違う）:")
            for row in prose_ng:
                fname, n, key, got, want, text = row
                print(f"  {fname}:{n} {key}: 主張={got} / 実装={want}")
                print(f"    {text}")
        return 1
    print("\nOK  既定値表と散文の既定主張はどちらも config.rs と一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())
