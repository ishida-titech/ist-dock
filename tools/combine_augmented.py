"""Take the lower score of two augmented runs. Keep the winning run for each ID."""
import argparse
import csv
import math
from pathlib import Path


def rows(path):
    data = {}
    with path.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            cid, score = int(row["cid"]), float(row["score"])
            if cid in data or not math.isfinite(score):
                raise ValueError(f"Invalid or duplicate score for {cid}")
            data[cid] = (score, int(row["group"]), int(row["role"]))
    if not data:
        raise ValueError("Empty ranking")
    return data


def merge(first, second, output):
    a, b = rows(first), rows(second)
    if a.keys() != b.keys():
        raise ValueError("Compound IDs differ")
    ranked = []
    for cid, (score, core, role) in a.items():
        value = b[cid]
        if value[1:] != (core, role):
            raise ValueError(f"Different group or role for {cid}")
        other = value[0]
        ranked.append((min(score, other), cid, core, role, 1 if score <= other else 2))
    ranked.sort()
    if output.resolve() in (first.resolve(), second.resolve()):
        raise ValueError("Output would overwrite an input")
    with output.open("w") as out:
        print("rank", "cid", "group", "role", "score", "source", sep="\t", file=out)
        for i, (score, cid, core, role, source) in enumerate(ranked, 1):
            print(i, cid, core, role, f"{score:.6f}", source, sep="\t", file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    merge(opts.first, opts.second, opts.out)
