"""Regression checks for measured acceptance and the frozen protocol."""

import csv
import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


def read_csv(name):
    with (ROOT / "reports" / name).open(encoding="utf-8") as source:
        return list(csv.DictReader(source))


class DeliverablesTest(unittest.TestCase):
    def test_frozen_fixture_and_checkpoints(self):
        summary = json.loads((ROOT / "experiments/E00/summary.json").read_text())
        paths = {ROOT / "experiments/E00/fixture.pt": summary["fixture_sha256"]}
        paths.update({ROOT / "checkpoints" / name: digest for name, digest in summary["checkpoint_hashes"].items()})
        for path, expected in paths.items():
            with self.subTest(path=path):
                with path.open("rb") as data:
                    self.assertEqual(hashlib.file_digest(data, "sha256").hexdigest(), expected)

    def test_n1_and_independence(self):
        checks = read_csv("E01_single_agent_equivalence.csv")
        self.assertEqual(len(checks), 25)
        self.assertTrue(all(row["passed"] == "True" for row in checks))
        checks = read_csv("E01_cross_agent_jacobian.csv")
        counts = (1, 2, 3, 5, 8)
        self.assertEqual(len(checks), sum(n*n for n in counts))
        self.assertTrue(all(float(row["max_abs"]) == 0 for row in checks if row["source"] != row["target"]))

    def test_gradient_and_performance_coverage(self):
        checks = read_csv("E01_gradient_validation.csv")
        self.assertEqual({int(row["horizon"]) for row in checks}, {1, 2, 5, 10, 20})
        self.assertEqual(len(checks), 15)
        self.assertTrue(all(row["passed"] == "True" for row in checks if row["formal"] == "True"))
        profile = read_csv("E01_scalability.csv")
        self.assertEqual(len(profile), 10)
        self.assertEqual({int(row["params"]) for row in profile}, {9144404})
        self.assertTrue(all(float(row["median_ms"]) > 0 for row in profile))

    def test_all_figures_and_protocol(self):
        protocol = ROOT / "configs/e01.json"
        frozen = (ROOT / "experiments/E01/protocol_sha256.txt").read_text().strip()
        self.assertEqual(hashlib.sha256(protocol.read_bytes()).hexdigest(), frozen)
        figures = sorted((ROOT / "experiments/E01/figures").glob("*.png"))
        self.assertEqual(len(figures), 7)
        self.assertTrue(all(p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for p in figures))


if __name__ == "__main__":
    unittest.main()
