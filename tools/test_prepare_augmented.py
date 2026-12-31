"""Regression tests for the score-free manifest. Run from the repository root."""
import tempfile
from pathlib import Path
import unittest

from combine_augmented import merge
from prepare_augmented import group_lines, identifier, structures


def benzene(path):
    # Include H before one of the carbons and use non-contiguous PDBQT serials.
    serials = (1, 2, 3, 9, 5, 7, 8)
    index = "1 1 2 2 3 3 4 5 5 7 6 8"
    path.write_text("REMARK SMILES c1ccccc1\nREMARK SMILES IDX " + index + "\n" +
                    "".join(f"ATOM  {i:5d}\n" for i in serials))


class Preparation(unittest.TestCase):
    def test_indices_and_auxiliary_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "benzene.pdbqt"
            benzene(path)
            mol, indices = structures(path)
            self.assertEqual(mol.GetNumAtoms(), 6)
            self.assertEqual(list(indices.values()), [0, 1, 2, 4, 5, 6])
            members = [(str(i), path) for i in range(101, 146)]
            lines = list(group_lines("7", members, 20261229))
            self.assertEqual(lines, list(group_lines("7", members, 20261229)))
            roles = [line.split("\t")[2] for line in lines]
            self.assertEqual([roles.count(v) for v in "012"], [42, 1, 2])
            for line in lines:
                orders = line.split("\t")[4].split(";")
                self.assertEqual(len(orders), 4)
                for order in orders:
                    self.assertEqual(set(map(int, order.split(","))), set(indices.values()))

    def test_input_checks(self):
        for value in ("-3", "X1", str(2**64)):
            with self.assertRaises(ValueError):
                identifier(value)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.pdbqt"
            benzene(path)
            path.write_text(path.read_text().replace("6 8", "6 7"))
            with self.assertRaises(ValueError):
                structures(path)

    def test_combined_ranking_and_input_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b, out = (Path(tmp) / name for name in ("a.tsv", "b.tsv", "both.tsv"))
            header = "cid\tgroup\trole\tscore\n"
            a.write_text(header + "11\t2\t1\t-7\n3\t2\t0\t-6\n")
            b.write_text(header + "3\t2\t0\t-7\n11\t2\t1\t-7\n")
            merge(a, b, out)
            self.assertEqual(out.read_text().splitlines()[1:], [
                "1\t3\t2\t0\t-7.000000\t2",
                "2\t11\t2\t1\t-7.000000\t1",
            ])
            with self.assertRaises(ValueError):
                merge(a, b, a)
            saved = out.read_bytes()
            for row in ("", "11\t2\t1\t-8\n", "3\t9\t0\t-8\n", "3\t2\t0\tNaN\n"):
                b.write_text(header + "11\t2\t1\t-7\n" + row)
                with self.assertRaises(ValueError):
                    merge(a, b, out)
                self.assertEqual(out.read_bytes(), saved)


if __name__ == "__main__":
    unittest.main()
