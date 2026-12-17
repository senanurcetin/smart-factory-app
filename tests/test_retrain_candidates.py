"""Offline retraining-to-registry tests on small synthetic fixtures (#50).

No downloads, no real datasets and no change to the served model files.
"""

import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import retrain_candidates
from analysis.model_registry import verify_candidate
from analysis.retrain_candidates import RetrainError, retrain

REPO = Path(__file__).resolve().parents[1]
EVALUATED_AT = "2026-12-17T12:00:00+00:00"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_ai4i_fixture(path: Path, rows: int = 400) -> Path:
    rng = np.random.default_rng(7)
    torque = rng.normal(40, 10, rows).clip(5, 80)
    wear = rng.integers(0, 250, rows)
    failure = ((torque > 55) & (wear > 150)) | (rng.random(rows) < 0.03)
    frame = pd.DataFrame(
        {
            "UDI": np.arange(1, rows + 1),
            "Product ID": [f"M{i:05d}" for i in range(rows)],
            "Type": rng.choice(["L", "M", "H"], rows),
            "Air temperature [K]": rng.normal(300, 2, rows),
            "Process temperature [K]": rng.normal(310, 1.5, rows),
            "Rotational speed [rpm]": rng.normal(1500, 150, rows),
            "Torque [Nm]": torque,
            "Tool wear [min]": wear,
            "Machine failure": failure.astype(int),
        }
    )
    frame.to_csv(path, index=False)
    return path


def write_fd001_fixture(folder: Path, units: int = 12) -> list[Path]:
    rng = np.random.default_rng(11)

    def engine_rows(unit: int, cycles: int) -> list[list[float]]:
        rows = []
        for cycle in range(1, cycles + 1):
            wear = cycle / cycles
            sensors = [
                (500 + 30 * wear + rng.normal(0, 0.5)) if i % 3 else 100.0 for i in range(21)
            ]
            rows.append([unit, cycle, 0.0, 0.0, 100.0, *sensors])
        return rows

    train, test, truth = [], [], []
    for unit in range(1, units + 1):
        life = int(rng.integers(60, 110))
        train.extend(engine_rows(unit, life))
        cut = int(rng.integers(20, life - 5))
        test.extend(engine_rows(unit, life)[:cut])
        truth.append(life - cut)
    paths = []
    for name, data in (("train_FD001.txt", train), ("test_FD001.txt", test)):
        path = folder / name
        path.write_text("\n".join(" ".join(f"{v:.4f}" for v in row) for row in data) + "\n")
        paths.append(path)
    rul = folder / "RUL_FD001.txt"
    rul.write_text("\n".join(str(v) for v in truth) + "\n")
    paths.append(rul)
    return paths


class RetrainCandidateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.data = self.base / "data"
        self.data.mkdir()

    def make_repo(self, name: str) -> Path:
        root = self.base / name
        for relative in retrain_candidates.PARAM_FILES.values():
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / relative, root / relative)
        artifacts = root / "analysis" / "artifacts"
        artifacts.mkdir(parents=True)
        (artifacts / "model.pkl").write_bytes(b"served-ai4i-model")
        (artifacts / "rul_model.pkl").write_bytes(b"served-rul-model")
        return root

    def test_ai4i_same_data_gives_same_candidate_and_served_model_is_untouched(self):
        csv = write_ai4i_fixture(self.data / "ai4i2020.csv")
        first_root, second_root = self.make_repo("one"), self.make_repo("two")
        served = first_root / "analysis" / "artifacts" / "model.pkl"
        before = _sha(served)

        first = retrain("ai4i_failure", [csv], repo_root=first_root, evaluated_at=EVALUATED_AT)
        second = retrain("ai4i_failure", [csv], repo_root=second_root, evaluated_at=EVALUATED_AT)

        self.assertEqual(first["model_sha256"], second["model_sha256"])
        self.assertEqual(first, second)
        self.assertEqual(_sha(served), before)
        self.assertEqual(first["schema_version"], 2)
        self.assertEqual(first["status"], "candidate")
        self.assertEqual(verify_candidate(first_root, first), first)
        provenance = first["provenance"]
        self.assertEqual(provenance["seed"], 42)
        self.assertEqual(provenance["data_files"], {"ai4i2020.csv": _sha(csv)})
        self.assertIn("scikit-learn", provenance["library_versions"])
        self.assertEqual(provenance["training_params"]["learning_rate"], 0.03)
        self.assertTrue(0.0 <= first["metrics"]["pr_auc"] <= 1.0)
        # Re-running into the same registry is idempotent.
        self.assertEqual(
            retrain("ai4i_failure", [csv], repo_root=first_root, evaluated_at=EVALUATED_AT),
            first,
        )

    def test_changed_data_changes_dataset_hash(self):
        csv = write_ai4i_fixture(self.data / "ai4i2020.csv")
        root = self.make_repo("repo")
        original = retrain("ai4i_failure", [csv], repo_root=root, evaluated_at=EVALUATED_AT)
        write_ai4i_fixture(csv, rows=420)
        changed = retrain("ai4i_failure", [csv], repo_root=root, evaluated_at=EVALUATED_AT)
        self.assertNotEqual(original["dataset_sha256"], changed["dataset_sha256"])

    def test_fd001_candidate_is_reproducible_and_keeps_served_rul_model(self):
        files = write_fd001_fixture(self.data)
        first_root, second_root = self.make_repo("one"), self.make_repo("two")
        served = first_root / "analysis" / "artifacts" / "rul_model.pkl"
        before = _sha(served)
        first = retrain("cmapss_fd001_rul", files, repo_root=first_root, evaluated_at=EVALUATED_AT)
        second = retrain(
            "cmapss_fd001_rul",
            list(reversed(files)),
            repo_root=second_root,
            evaluated_at=EVALUATED_AT,
        )
        self.assertEqual(first, second)
        self.assertEqual(_sha(served), before)
        self.assertGreaterEqual(first["metrics"]["rmse"], 0.0)
        self.assertEqual(sorted(first["provenance"]["data_files"]), sorted(f.name for f in files))

    def test_inputs_are_checked_before_training(self):
        root = self.make_repo("repo")
        csv = write_ai4i_fixture(self.data / "ai4i2020.csv")
        with self.assertRaises(RetrainError):
            retrain("ai4i_failure", [csv, csv], repo_root=root)
        with self.assertRaises(RetrainError):
            retrain("cmapss_fd001_rul", [csv], repo_root=root)
        link = self.data / "link.csv"
        link.symlink_to(csv)
        with self.assertRaises(RetrainError):
            retrain("ai4i_failure", [link], repo_root=root)

    def test_cli_reports_errors_without_traceback(self):
        root = self.make_repo("repo")
        code = retrain_candidates.main(
            ["ai4i_failure", "--data", str(self.data / "missing.csv"), "--repo-root", str(root)]
        )
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
