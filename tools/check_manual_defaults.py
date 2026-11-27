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
EXPECT = {
    "n_runs": "",            # None（モード別。resolve_n_runs で解決）
    "scoring": "grid",       # Scoring::default()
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


def main():
    src, rows = source_defaults(), manual_rows()
    mkeys = mode_default_keys()
    ng, checked, skipped = [], 0, []
    for key, man_val in rows:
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
    print(f"検査 {checked} 件 / 対象外 {len(skipped)} 件 / 表の行 {len(rows)} 件")
    for key, why in skipped:
        print(f"  skip {key}: {why}")
    if ng:
        print(f"\nNG {len(ng)} 件（MANUAL.md の記載が実装と違う）:")
        for key, a, b in ng:
            print(f"  {key}: MANUAL={a} / 実装={b}")
        return 1
    print("\nOK  MANUAL.md の既定値表は config.rs と一致")
    return 0


if __name__ == "__main__":
    sys.exit(main())
