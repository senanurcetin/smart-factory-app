"""Explicit, offline retraining of the served models into registry candidates (#50).

Run only by hand. It reads local data files you name, retrains with the tuned
hyperparameters recorded in docs/data/*/model-selection.json and fixed seeds,
evaluates on the same holdout protocol as the case studies, and stages the
result with analysis/model_registry.py. It never downloads data, never touches
the served model files (analysis/artifacts/model.pkl, rul_model.pkl) and never
promotes anything.

    python -m analysis.retrain_candidates ai4i_failure --data path/to/ai4i2020.csv
    python -m analysis.retrain_candidates cmapss_fd001_rul \\
        --data train_FD001.txt --data test_FD001.txt --data RUL_FD001.txt

The same input files and library versions produce the same candidate hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

try:
    from analysis import model_registry
    from analysis import run_ai4i_case_study as ai4i
    from analysis import run_cmapss_rul_case_study as cmapss
except ImportError:  # pragma: no cover - script run from inside analysis/
    import model_registry
    import run_ai4i_case_study as ai4i
    import run_cmapss_rul_case_study as cmapss

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
LIBRARIES = ("scikit-learn", "numpy", "pandas", "joblib")
PARAM_FILES = {
    "ai4i_failure": Path("docs/data/ai4i-case-study/model-selection.json"),
    "cmapss_fd001_rul": Path("docs/data/cmapss-rul-case-study/model-selection.json"),
}
FD001_FILE_NAMES = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")


class RetrainError(ValueError):
    """Invalid retraining input."""


def file_sha256(path: Path) -> str:
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise RetrainError(f"Input must be a regular non-symlink file: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def dataset_sha256(file_hashes: dict[str, str]) -> str:
    """One digest over the named input files, independent of argument order."""
    digest = hashlib.sha256()
    for name in sorted(file_hashes):
        digest.update(f"{name}\0{file_hashes[name]}\n".encode())
    return digest.hexdigest()


def library_versions() -> dict[str, str]:
    return {name: metadata.version(name) for name in LIBRARIES}


def tuned_params(repo_root: Path, model_id: str) -> dict:
    path = Path(repo_root) / PARAM_FILES[model_id]
    payload = json.loads(path.read_text(encoding="utf-8"))
    params = payload["hyperparameter_tuning"]["best_params"]
    if not isinstance(params, dict) or not params:
        raise RetrainError("Recorded best_params missing")
    return dict(sorted(params.items()))


def train_ai4i(csv_path: Path, params: dict) -> tuple[Pipeline, dict[str, float]]:
    df = ai4i.add_derived_features(pd.read_csv(csv_path))
    features = df[ai4i.MODEL_FEATURES_ENHANCED]
    target = df["Machine failure"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.20, random_state=SEED, stratify=target
    )
    pipeline = Pipeline(
        [
            ("pre", ai4i.build_preprocessor_enhanced()),
            ("model", HistGradientBoostingClassifier(random_state=SEED, **params)),
        ]
    )
    pipeline.fit(x_train, y_train)
    proba = pipeline.predict_proba(x_test)[:, 1]
    predictions = (proba >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="binary", zero_division=0
    )
    metrics = {
        "pr_auc": float(average_precision_score(y_test, proba)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
    }
    return pipeline, {key: round(value, 6) for key, value in metrics.items()}


def train_fd001(paths: dict[str, Path], params: dict) -> tuple[Pipeline, dict[str, float]]:
    train_df = cmapss._load_raw(paths["train_FD001.txt"])
    test_df = cmapss._load_raw(paths["test_FD001.txt"])
    truth = pd.read_csv(paths["RUL_FD001.txt"], sep=r"\s+", header=None, names=["RUL"])["RUL"]
    sensors = cmapss.select_informative_sensors(train_df)
    columns = (
        cmapss.SETTING_COLUMNS
        + sensors
        + [f"{col}_roll_mean" for col in sensors]
        + [f"{col}_roll_std" for col in sensors]
    )
    train = cmapss.add_train_rul(cmapss.add_rolling_features(train_df, sensors))
    official = cmapss.build_official_test_rows(cmapss.add_rolling_features(test_df, sensors))
    if len(official) != len(truth):
        raise RetrainError("Test units and RUL truth rows differ")
    pipeline = cmapss.build_pipeline({**params, "random_state": SEED})
    pipeline.fit(train[columns], train["RUL"])
    predictions = pipeline.predict(official[columns])
    y_true = np.asarray(truth.values, dtype=float)
    metrics = {
        "rmse": cmapss.rmse(y_true, predictions),
        "phm08_score": cmapss.phm08_score(y_true, predictions),
    }
    return pipeline, {key: round(value, 6) for key, value in metrics.items()}


def _named_inputs(model_id: str, data: Sequence[Path]) -> dict[str, Path]:
    paths = [Path(item) for item in data]
    if model_id == "ai4i_failure":
        if len(paths) != 1:
            raise RetrainError("ai4i_failure takes exactly one CSV file")
        return {paths[0].name: paths[0]}
    named = {path.name: path for path in paths}
    if sorted(named) != sorted(FD001_FILE_NAMES) or len(paths) != len(FD001_FILE_NAMES):
        raise RetrainError("cmapss_fd001_rul needs train_FD001.txt, test_FD001.txt, RUL_FD001.txt")
    return named


def retrain(
    model_id: str,
    data: Sequence[Path],
    *,
    repo_root: Path = ROOT,
    evaluated_at: str | None = None,
) -> dict:
    """Train one candidate from local files and stage it. Returns its manifest."""
    if model_id not in model_registry.MODEL_NAMES:
        raise RetrainError("Unsupported model_id")
    repo_root = Path(repo_root).resolve()
    inputs = _named_inputs(model_id, data)
    file_hashes = {name: file_sha256(path) for name, path in inputs.items()}
    params = tuned_params(repo_root, model_id)
    if model_id == "ai4i_failure":
        pipeline, metrics = train_ai4i(next(iter(inputs.values())), params)
    else:
        pipeline, metrics = train_fd001(inputs, params)
    provenance = {
        "seed": SEED,
        "library_versions": library_versions(),
        "training_params": params,
        "data_files": file_hashes,
    }
    when = evaluated_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    with tempfile.TemporaryDirectory(prefix="retrain-") as scratch:
        model_file = Path(scratch) / model_registry.MODEL_NAMES[model_id]
        joblib.dump(pipeline, model_file)
        return model_registry.stage_candidate(
            repo_root,
            model_id,
            dataset_sha256=dataset_sha256(file_hashes),
            metrics=metrics,
            evaluated_at=when,
            source_path=model_file,
            provenance=provenance,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_id", choices=sorted(model_registry.MODEL_NAMES))
    parser.add_argument("--data", action="append", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--evaluated-at", default=None)
    args = parser.parse_args(argv)
    try:
        manifest = retrain(
            args.model_id, args.data, repo_root=args.repo_root, evaluated_at=args.evaluated_at
        )
    except (RetrainError, model_registry.RegistryError) as exc:
        print(f"retrain failed: {exc}", file=sys.stderr)
        return 2
    json.dump(manifest, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
