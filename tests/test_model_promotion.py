"""Promote-then-rollback rehearsal in a temporary directory (#51). No pickles loaded."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from analysis import model_promotion
from analysis.model_promotion import PromotionError, promote, rollback
from analysis.model_registry import stage_candidate

EVALUATED_AT = "2026-12-17T12:00:00+00:00"
DATASET_SHA = "c" * 64


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PromotionRehearsalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        artifacts = self.root / "analysis" / "artifacts"
        artifacts.mkdir(parents=True)
        self.served = artifacts / "model.pkl"
        self.served.write_bytes(b"served-model-v1")
        self.original_hash = _sha(self.served)
        # The served model is staged first, so it can be the baseline and restored.
        self.baseline = stage_candidate(
            self.root,
            "ai4i_failure",
            dataset_sha256=DATASET_SHA,
            metrics={"pr_auc": 0.90},
            evaluated_at=EVALUATED_AT,
        )

    def stage_new(self, payload: bytes, pr_auc: float) -> dict:
        source = self.root / ("candidate-" + str(pr_auc) + ".pkl")
        source.write_bytes(payload)
        return stage_candidate(
            self.root,
            "ai4i_failure",
            dataset_sha256=DATASET_SHA,
            metrics={"pr_auc": pr_auc},
            evaluated_at=EVALUATED_AT,
            source_path=source,
        )

    def test_promote_then_rollback_restores_original_served_bytes(self):
        candidate = self.stage_new(b"served-model-v2", 0.93)
        result = promote(
            self.root,
            "ai4i_failure",
            candidate=candidate["model_sha256"],
            baseline=self.baseline["model_sha256"],
        )
        self.assertEqual(result["action"], "promoted")
        self.assertEqual(_sha(self.served), candidate["model_sha256"])
        self.assertEqual(result["state"]["previous"], self.original_hash)

        restored = rollback(self.root, "ai4i_failure")
        self.assertEqual(restored["action"], "rolled_back")
        self.assertEqual(_sha(self.served), self.original_hash)
        state = json.loads(
            (self.root / "analysis/artifacts/registry/ai4i_failure/served.json").read_text()
        )
        self.assertEqual(state["current"], self.original_hash)
        self.assertIsNone(state["previous"], "a rollback cannot be undone without a new promotion")
        # Both versions stay in the registry, untouched.
        self.assertTrue((self.root / candidate["relative_path"]).is_file())
        self.assertTrue((self.root / self.baseline["relative_path"]).is_file())

    def test_rollback_without_promotion_is_refused(self):
        with self.assertRaises(PromotionError):
            rollback(self.root, "ai4i_failure")
        self.assertEqual(_sha(self.served), self.original_hash)

    def test_worse_candidate_is_not_promoted(self):
        worse = self.stage_new(b"served-model-worse", 0.80)
        with self.assertRaisesRegex(PromotionError, "assessment"):
            promote(
                self.root,
                "ai4i_failure",
                candidate=worse["model_sha256"],
                baseline=self.baseline["model_sha256"],
            )
        self.assertEqual(_sha(self.served), self.original_hash)

    def test_promotion_requires_explicit_staged_ids(self):
        candidate = self.stage_new(b"served-model-v2", 0.93)
        for bad_candidate in ("", "f" * 64, "not-a-sha"):
            with self.subTest(candidate=bad_candidate), self.assertRaises(PromotionError):
                promote(
                    self.root,
                    "ai4i_failure",
                    candidate=bad_candidate,
                    baseline=self.baseline["model_sha256"],
                )
        with self.assertRaises(PromotionError):
            promote(
                self.root,
                "ai4i_failure",
                candidate=self.baseline["model_sha256"],
                baseline=self.baseline["model_sha256"],
            )
        self.assertEqual(_sha(self.served), self.original_hash)
        self.assertTrue(candidate)

    def test_baseline_must_be_the_served_model(self):
        candidate = self.stage_new(b"served-model-v2", 0.93)
        self.served.write_bytes(b"changed-by-hand")
        with self.assertRaisesRegex(PromotionError, "served now"):
            promote(
                self.root,
                "ai4i_failure",
                candidate=candidate["model_sha256"],
                baseline=self.baseline["model_sha256"],
            )
        self.assertEqual(self.served.read_bytes(), b"changed-by-hand")

    def test_rollback_refuses_when_served_file_changed_by_hand(self):
        candidate = self.stage_new(b"served-model-v2", 0.93)
        promote(
            self.root,
            "ai4i_failure",
            candidate=candidate["model_sha256"],
            baseline=self.baseline["model_sha256"],
        )
        self.served.write_bytes(b"hotfix-by-hand")
        with self.assertRaises(PromotionError):
            rollback(self.root, "ai4i_failure")
        self.assertEqual(self.served.read_bytes(), b"hotfix-by-hand")

    def test_cli_promote_and_rollback(self):
        candidate = self.stage_new(b"served-model-v2", 0.93)
        root = ["--repo-root", str(self.root)]
        code = model_promotion.main(
            [
                "promote",
                "ai4i_failure",
                "--candidate",
                candidate["model_sha256"],
                "--baseline",
                self.baseline["model_sha256"],
                *root,
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual(model_promotion.main(["rollback", "ai4i_failure", *root]), 0)
        self.assertEqual(_sha(self.served), self.original_hash)
        self.assertEqual(model_promotion.main(["rollback", "ai4i_failure", *root]), 2)
        self.assertEqual(_sha(self.served), self.original_hash)


if __name__ == "__main__":
    unittest.main()
