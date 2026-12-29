import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("reproduce", ROOT / "scripts/release/reproduce.py")
reproduce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reproduce)


class ReleaseEvidenceTest(unittest.TestCase):
    def test_archived_records_and_headline_rounding(self):
        import statistics
        rows = reproduce.read_rows(ROOT / "artifact/data/comparisons")
        self.assertEqual(len(rows), 15)
        self.assertNotIn("opt_66b", [r["workload"] for r in rows])
        self.assertEqual(round(statistics.mean(r["greensa"] for r in rows), 1), 93.3)
        self.assertEqual(round(statistics.mean(r["regate"] for r in rows), 1), 20.4)
        for row in rows:
            self.assertAlmostEqual(row["on"] + row["ds"] + row["off"], 100)
            self.assertAlmostEqual(row["mapping"] + row["retention"] + row["final_off"], row["greensa"])

    def test_imported_checksums(self):
        import hashlib
        base = ROOT / "artifact/data"
        doc = json.loads((base / "provenance.json").read_text())
        for relative, expected in doc["files"].items():
            self.assertEqual(hashlib.sha256((base / relative).read_bytes()).hexdigest(), expected)

    def test_no_data_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                reproduce.read_rows(Path(directory))

    def test_false_validation_flag_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model/comparison.json"
            path.parent.mkdir()
            path.write_text('{"matched_sa_work_validation_pass": false}')
            with self.assertRaises(ValueError):
                reproduce.read_rows(Path(directory))


if __name__ == "__main__":
    unittest.main()
