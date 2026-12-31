"""Prepare a manifest for ist-dock augmented from Meeko PDBQT files grouped by scaffold."""
import argparse
import csv
import json
import math
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)


_GRAPH_SANITIZE = Chem.SanitizeFlags.SANITIZE_SYMMRINGS | Chem.SanitizeFlags.SANITIZE_ADJUSTHS


def framework_atoms(mol, in_ring, atoms=None):
    """末端の非環原子を繰り返し剥がして Bemis-Murcko フレームワーク原子集合を返す。

    環原子は常に残り、環どうしを繋ぐリンカーは次数 2 なので残る。行き止まりの側鎖だけが消える。
    `atoms` を与えるとその部分集合に限定して剥がす。
    """
    keep = set(range(mol.GetNumAtoms())) if atoms is None else set(atoms)
    changed = True
    while changed:
        changed = False
        for i in list(keep):
            if in_ring[i]:
                continue
            a = mol.GetAtomWithIdx(i)
            deg = 0
            for nb in a.GetNeighbors():
                if nb.GetIdx() in keep:
                    deg += 1
                    if deg > 1:
                        break
            if deg <= 1:
                keep.discard(i)
                changed = True
    return keep


def _plain_graph(symbols, bonds):
    """元素と結合の有無だけを持つ分子を組む（芳香族・結合次数・キラリティなし）。

    これらを落とすのは意図的。すべて親分子の置換基に依存して変わる量であり、
    残すと同じコアでも分子ごとに違うグラフになって原子対応が壊れる。
    """
    rw = Chem.RWMol()
    for sym in symbols:
        rw.AddAtom(Chem.Atom(sym))
    for i, j in bonds:
        rw.AddBond(int(i), int(j), Chem.BondType.SINGLE)
    g = rw.GetMol()
    for a in g.GetAtoms():
        a.SetNoImplicit(True)
    Chem.SanitizeMol(g, _GRAPH_SANITIZE)
    return g


def framework_graph(mol):
    """フレームワーク原子を「元素のみ・全単結合」のグラフとして切り出す。

    返り値 (グラフ, parent)。グラフの原子 k は親分子の `parent[k]`。
    parent は親インデックスの昇順。順序そのものに意味はない（対応づけは
    `core_orders` がグラフ同型で取る）。
    """
    fw = sorted(framework_atoms(mol, [a.IsInRing() for a in mol.GetAtoms()]))
    if not fw:
        return None, None
    pos = {a: k for k, a in enumerate(fw)}
    bonds = [(pos[b.GetBeginAtomIdx()], pos[b.GetEndAtomIdx()])
             for b in mol.GetBonds()
             if b.GetBeginAtomIdx() in pos and b.GetEndAtomIdx() in pos]
    try:
        g = _plain_graph([mol.GetAtomWithIdx(a).GetSymbol() for a in fw], bonds)
    except Exception:  # noqa: BLE001
        return None, None
    return g, fw


def core_orders(mol, ref, limit=64):
    """基準コア `ref` の原子順に並べた、親分子側のフレームワーク原子インデックス列。

    返り値はグラフ同型ごとの候補リスト（コアに対称性があると複数になる）。
    同型が存在しない＝そのコアではないので空リスト。

    分子ごとに canonical ranking を独立に取ると、置換基によって対応がずれる。
    全分子を同じ基準コアと照合して対応を揃える。
    """
    g, parent = framework_graph(mol)
    if g is None or g.GetNumAtoms() != ref.GetNumAtoms():
        return []
    try:
        ms = g.GetSubstructMatches(ref, uniquify=False, useChirality=False,
                                   maxMatches=limit)
    except Exception:  # noqa: BLE001
        return []
    out = sorted({tuple(m) for m in ms if len(m) == g.GetNumAtoms()})
    return [[parent[i] for i in m] for m in out]


def verify_core_order(mol, order, ref):
    """`order` が `ref` と**結合関係まで**一致しているかを検査する。

    元素と次数だけを見るシグネチャ照合は、同元素・同次数の原子どうしの入れ替えに
    無反応で、実際にバグを素通りさせた。結合集合そのものを比べる。
    """
    pos = {a: k for k, a in enumerate(order)}
    got = {frozenset((pos[b.GetBeginAtomIdx()], pos[b.GetEndAtomIdx()]))
           for b in mol.GetBonds()
           if b.GetBeginAtomIdx() in pos and b.GetEndAtomIdx() in pos}
    want = {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in ref.GetBonds()}
    return got == want


def rows(path):
    with open(path) as f:
        yield from csv.DictReader(f, delimiter="\t")


def identifier(value):
    # Match Rust's u64 and use the same spelling when rereading a shortlist.
    if not (value and value.isascii() and value.isdecimal() and int(value) < 2**64):
        raise ValueError(f"Expected an unsigned decimal cid or core_id, got {value!r}")
    return str(int(value))


def read_box(target):
    info = json.loads((target / "info.json").read_text())
    for key in ("center", "box_size"):
        values = info.get(key)
        if not (isinstance(values, list) and len(values) == 3 and
                all(type(x) in (float, int) and math.isfinite(x) and
                    (key == "center" or x > 0) for x in values)):
            raise ValueError(f"Invalid {key} in {target / 'info.json'}")
    if not (target / "receptor.pdbqt").is_file():
        raise FileNotFoundError(target / "receptor.pdbqt")
    return info


def structures(path):
    # The old mols.tsv predates the graph-matching fix. Rebuild the correspondence
    # from Meeko's index map, including cases where H atoms separate heavy atoms.
    idx, serial = {}, {}
    smiles = None
    for line in path.read_text().splitlines():
        if line.startswith("REMARK SMILES IDX "):
            a = list(map(int, line.split()[3:]))
            for i, j in zip(a[::2], a[1::2], strict=True):
                if i in idx:
                    raise ValueError(f"Duplicate SMILES index {i} in {path}")
                idx[i] = j
        elif line.startswith("REMARK SMILES "):
            smiles = line.split()[2]
        elif line.startswith(("ATOM  ", "HETATM")):
            j = int(line[6:11])
            if j in serial:
                raise ValueError(f"Duplicate atom serial {j} in {path}")
            serial[j] = len(serial)
    if not smiles or not idx or len(set(idx.values())) != len(idx) or not set(idx.values()) <= serial.keys():
        raise ValueError(f"Missing or inconsistent Meeko SMILES / SMILES IDX in {path}")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(path)
    return mol, {i-1: serial[j] for i, j in idx.items()}


def representatives(fps, k, seed):
    """Greedy coverage of sampled fingerprints, then exact similarity to selected reps."""
    n = len(fps)
    sample = np.random.default_rng(seed).choice(n, min(384, n), replace=False)
    sim = np.asarray([DataStructs.BulkTanimotoSimilarity(fps[i], fps) for i in sample], dtype=np.float32)
    best = np.zeros((len(sample), 1), dtype=np.float32)
    chosen = []
    for _ in range(k):
        gain = np.maximum(sim - best, 0).sum(axis=0)
        gain[chosen] = -1
        j = int(gain.argmax())
        chosen.append(j)
        best = np.maximum(best, sim[:, j:j+1])
    sims = np.array([DataStructs.BulkTanimotoSimilarity(fps[j], fps) for j in chosen])
    return chosen, sims


def group_lines(g, members, seed):
    paths, orders, fps = [], [], []
    ref = None
    for cid, path in members:
        mol, indices = structures(path)
        if ref is None:
            ref, _ = framework_graph(mol)
            if ref is None:
                raise ValueError(f'No ring scaffold in {path}')
        matches = core_orders(mol, ref)
        if not matches or not verify_core_order(mol, matches[0], ref):
            raise ValueError(f"Core mismatch in {path}")
        # Keep up to four equivalent atom orders. No Cartesian or score data from docking.
        if not set(matches[0]) <= indices.keys():
            raise ValueError(f'Incomplete SMILES IDX for scaffold in {path}')
        orders.append(";".join(",".join(str(indices[i]) for i in o) for o in matches[:4]))
        fps.append(FP.GetFingerprint(mol))
        paths.append(str(path))
    k = min(16, math.ceil(len(members) / 100))
    total = max(k, min(4, math.ceil(len(members) / 20)))
    chosen, sims = representatives(fps, total, seed + int(g))
    roles = {i: 1 if j < k else 2 for j, i in enumerate(chosen)}
    for i, (cid, _) in enumerate(members):
        near = np.argsort(-sims[:, i], kind="stable")
        links = ",".join(f"{members[chosen[j]][0]}:{sims[j, i]:.6f}" for j in near)
        yield f"{cid}\t{g}\t{roles.get(i, 0)}\t{paths[i]}\t{orders[i]}\t{links}\n"


def render_group(job):
    return "".join(group_lines(*job))


def prepare(args):
    started = time.perf_counter()
    base, target = args.library.resolve(), args.target.resolve()
    box = read_box(target)
    override = {}
    if args.groups:
        for r in rows(args.groups):
            cid = identifier(r["cid"])
            if cid in override:
                raise ValueError(f"Duplicate cid {cid} in {args.groups}")
            override[cid] = identifier(r["core_id"])

    dest = args.out.absolute()
    receptor = target / "receptor.pdbqt"
    if dest in (receptor, target / "info.json", base / "mols.tsv") or (
            args.groups and dest == args.groups.absolute()):
        raise ValueError("Output overlaps an input file")

    groups = defaultdict(list)
    seen = set()
    for r in rows(base / "mols.tsv"):
        cid = identifier(r["cid"])
        if args.groups and cid not in override:
            raise ValueError(f"No core_id for {cid} in {args.groups}")
        g = override[cid] if args.groups else identifier(r["core_id"])
        if args.core_id is not None and args.core_id != g:
            continue
        if cid in seen:
            raise ValueError(f"Duplicate cid {cid}")
        seen.add(cid)
        path = base / r["pdbqt"]
        if path == dest or any(c in str(path) for c in "\r\n\t"):
            raise ValueError(f"Invalid ligand path {path}")
        groups[g].append((cid, path))
    if not seen:
        raise ValueError("No matching ligands")

    jobs = ((g, sorted(members), args.seed) for g, members in groups.items())
    count = min(args.jobs, len(groups))
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=dest.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            print(receptor, *box["center"], *box["box_size"], sep="\t", file=f)
            if count == 1:
                for job in jobs:
                    f.writelines(group_lines(*job))
            else:
                # map preserves file order. Sampling depends only on seed and core_id.
                with ProcessPoolExecutor(count) as pool:
                    f.writelines(pool.map(render_group, jobs))
            f.close()
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"groups={len(groups)} ligands={len(seen)} time={time.perf_counter()-started:.3f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True, help="directory with mols.tsv and PDBQT files")
    parser.add_argument("--target", type=Path, required=True, help="directory with info.json and receptor.pdbqt")
    parser.add_argument("--out", type=Path, required=True, help="output manifest TSV")
    parser.add_argument("--groups", type=Path, help="replace core IDs using an external cid/core_id TSV")
    parser.add_argument("--core-id", type=identifier, help="restrict to one scaffold group")
    parser.add_argument("--jobs", type=int, choices=range(1, 21), default=1, metavar="1..20")
    parser.add_argument("--seed", type=int, default=20261229, help="seed for selecting representatives")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    prepare(args)
