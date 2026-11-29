#!/usr/bin/env python3
"""対称性を考慮した in-place 重原子 RMSD。

**なぜ必要か**: 添字順の RMSD は、分子グラフ上で等価な原子（カルボキシル基の 2 つの
酸素、フェニル環の反転、t-Bu のメチル基など）を区別してしまうため、正しく重なって
いるポーズの RMSD を過大評価する。Astex 85 標的ではこれが成功率を約 3 点
（255 run で 7 run 相当）過小評価する。85 標的のうち 66 標的が非自明な自己同型群を
持つので、例外ではなく常態である。

**方法**: `ligand.pdbqt` には結合情報が無いので、重原子座標から RDKit で結合を復元し
（`rdDetermineBonds.DetermineConnectivity`）、分子グラフの自己同型すべてについて
RMSD を取って最小値を返す。結合次数は推定しないので、カルボキシル酸素などは等価扱い
になる（これは RMSD の用途では望ましい）。

HOLOGAP 側は `rdMolAlign.CalcRMS` を使う。あちらは `ref.sdf` から正しい結合次数を
得られる点が違うが、方針は同じ。Astex 85 標的 × 3 seed の AutoDock Vina で
76.5% (195/255)・中央 0.825 Å と、別サーバでの参照値（75.8 ± 1.3%）に一致する。

**RDKit が無い環境では意図的に失敗する。** 添字順の値を黙って返すと、過小評価された
数字を正しい値と誤認する（実際に一度やった）。診断用に `index_rmsd()` を残してあるが、
`sym_rmsd()` は `NativeRef` 以外を受け取らない。

`bench/*.py` は `.gitignore` で追跡外のため、定義本体は追跡対象の `tools/` に置く
（`bench/symrmsd.py` はここへの薄い再 export）。

自己テスト:
    python tools/symrmsd.py --selftest [case_dir ...]
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

CONDA_HINT = ("RDKit が必要です。例: "
              "/home/ishida/miniconda3/envs/atolis/bin/python <script>")

# AutoDock 原子型 → 元素記号。H 系は重原子でないので読み込み時に除く。
ELEM = {"A": "C", "C": "C", "N": "N", "NA": "N", "NS": "N", "NX": "N",
        "O": "O", "OA": "O", "OS": "O", "OX": "O", "S": "S", "SA": "S",
        "P": "P", "F": "F", "CL": "Cl", "BR": "Br", "I": "I",
        "FE": "Fe", "ZN": "Zn", "MG": "Mg", "MN": "Mn", "CA": "Ca",
        "CU": "Cu", "NI": "Ni", "CO": "Co", "SI": "Si", "B": "B", "SE": "Se"}


def heavy_atoms(pdbqt_text: str, model: int = 1):
    """`(座標, AutoDock 型)` を出現順に返す。`H`/`HD`/`HS` は除く。"""
    out, cur = [], 0
    for ln in pdbqt_text.splitlines():
        if ln.startswith("MODEL"):
            cur = int(ln.split()[1])
        if cur in (0, model) and ln.startswith(("ATOM", "HETATM")):
            t = ln.split()[-1]
            if t in ("H", "HD", "HS"):
                continue
            out.append(((float(ln[30:38]), float(ln[38:46]), float(ln[46:54])), t))
        if ln.startswith("ENDMDL") and cur == model:
            break
    return out


def heavy_coords(pdbqt_text: str, model: int = 1):
    """重原子座標のみ（型を落とす）。ポーズ側はこれで足りる。"""
    return [p for p, _ in heavy_atoms(pdbqt_text, model)]


def n_models(pdbqt_text: str) -> int:
    ms = [int(l.split()[1]) for l in pdbqt_text.splitlines() if l.startswith("MODEL")]
    return max(ms) if ms else 1


@lru_cache(maxsize=512)
def _automorphisms(types: tuple[str, ...], coords: tuple):
    """結合を復元して自己同型写像の一覧を返す。

    復元できない場合は恒等写像のみを返し `False` を併せて返す（呼び出し側が
    「対称性を考慮できなかった」と分かるようにする）。
    """
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdDetermineBonds
    except ImportError as e:
        raise RuntimeError(f"{CONDA_HINT}（元のエラー: {e}）") from e
    RDLogger.DisableLog("rdApp.*")

    m = Chem.RWMol()
    for t in types:
        e = ELEM.get(t.upper())
        if e is None:
            return (tuple(range(len(types))),), False
        m.AddAtom(Chem.Atom(e))
    conf = Chem.Conformer(len(types))
    for i, p in enumerate(coords):
        conf.SetAtomPosition(i, p)
    mol = m.GetMol()
    mol.AddConformer(conf)
    try:
        rdDetermineBonds.DetermineConnectivity(mol)
        Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_SYMMRINGS
                         | Chem.SanitizeFlags.SANITIZE_ADJUSTHS)
    except Exception:
        return (tuple(range(len(types))),), False
    ms = mol.GetSubstructMatches(mol, uniquify=False, useChirality=False,
                                 maxMatches=5000)
    if not ms:
        return (tuple(range(len(types))),), False
    return tuple(ms), True


@dataclass(frozen=True)
class NativeRef:
    """参照（結晶）ポーズ。座標と、分子グラフの自己同型写像を持つ。

    `sym_rmsd()` はこれしか受け取らない。座標の裸のリストを渡すと例外になる
    （添字順 RMSD を黙って使ってしまう事故を防ぐため）。
    """
    coords: tuple
    types: tuple
    maps: tuple
    bonds_ok: bool

    @classmethod
    def from_pdbqt(cls, pdbqt_text: str, model: int = 1) -> "NativeRef":
        nat = heavy_atoms(pdbqt_text, model)
        types = tuple(t for _, t in nat)
        coords = tuple(p for p, _ in nat)
        maps, ok = _automorphisms(types, coords)
        return cls(coords=coords, types=types, maps=maps, bonds_ok=ok)

    @classmethod
    def from_file(cls, path, model: int = 1) -> "NativeRef":
        return cls.from_pdbqt(Path(path).read_text(), model)

    @property
    def n_auto(self) -> int:
        """自己同型の数。1 なら対称性なし（添字順と一致する）。"""
        return len(self.maps)

    @property
    def symmetric(self) -> bool:
        return self.n_auto > 1

    def label(self) -> str:
        """出力ヘッダに出す RMSD の定義。どの定義で測ったかを残すため。"""
        if not self.bonds_ok:
            return "index-order (bond perception failed)"
        return f"symmetry-aware ({self.n_auto} automorphisms)"


def sym_rmsd(probe, ref: NativeRef) -> float:
    """対称性を考慮した in-place RMSD。`probe` は参照と同じ原子順序の座標列。"""
    if not isinstance(ref, NativeRef):
        raise TypeError(
            "sym_rmsd() の ref は NativeRef（NativeRef.from_pdbqt で作る）。"
            "座標のリストを渡すと添字順 RMSD になり、成功率を約 3 点過小評価する。")
    if len(probe) != len(ref.coords):
        raise ValueError(f"原子数が違う: probe {len(probe)} / ref {len(ref.coords)}")
    best = None
    n = len(ref.coords)
    for mp in ref.maps:
        s = 0.0
        for i in range(n):
            a, b = probe[i], ref.coords[mp[i]]
            s += (a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2
        v = math.sqrt(s / n)
        if best is None or v < best:
            best = v
    return best


def index_rmsd(probe, ref) -> float:
    """添字順 RMSD。**診断用**（対称性で何点損するかを見るため）。

    `ref` は `NativeRef` でも座標列でもよい。
    """
    rc = ref.coords if isinstance(ref, NativeRef) else ref
    return math.sqrt(sum((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2
                         for a, b in zip(probe, rc)) / len(rc))


def _selftest(dirs) -> int:
    """結晶ポーズ自身を probe にして検算する。

    - 自分自身との RMSD は、どの定義でも 0 でなければならない
    - 自己同型の数は 1 以上
    - 対称性のある分子では、原子順序を自己同型で入れ替えた座標に対して
      対称性考慮 RMSD = 0、添字順 RMSD > 0 になる（効いていることの確認）
    """
    ok = fail = 0
    n_sym = 0
    for d in dirs:
        lig = Path(d) / "ligand.pdbqt"
        if not lig.exists():
            print(f"  skip {d}（ligand.pdbqt が無い）")
            continue
        ref = NativeRef.from_pdbqt(lig.read_text())
        probe = list(ref.coords)
        r0 = sym_rmsd(probe, ref)
        if r0 > 1e-9:
            print(f"  FAIL {Path(d).name}: 自分自身との RMSD が {r0:.3e}")
            fail += 1
            continue
        if ref.symmetric:
            n_sym += 1
            # 恒等でない自己同型で並べ替えた座標を probe にする
            mp = next(m for m in ref.maps if m != tuple(range(len(probe))))
            perm = [ref.coords[mp[i]] for i in range(len(probe))]
            rs, ri = sym_rmsd(perm, ref), index_rmsd(perm, ref)
            if rs > 1e-9 or ri <= 1e-9:
                print(f"  FAIL {Path(d).name}: 入れ替え後 sym={rs:.3e} index={ri:.3e}"
                      f"（sym は 0、index は 0 より大のはず）")
                fail += 1
                continue
        ok += 1
    print(f"自己テスト: {ok} 件通過 / {fail} 件失敗 "
          f"（非自明な自己同型を持つ分子 {n_sym} 件）")
    return 1 if fail else 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--selftest"]
    if "--selftest" not in sys.argv[1:]:
        print(__doc__)
        sys.exit(0)
    if not args:
        astex = Path(__file__).resolve().parent.parent / "bench" / "data" / "astex"
        args = sorted(str(p) for p in astex.iterdir()
                      if p.is_dir() and (p / "ligand.pdbqt").exists())
    sys.exit(_selftest(args))
