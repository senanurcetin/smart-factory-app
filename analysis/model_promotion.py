"""Manual promotion of a verified candidate to the served model, with rollback (#51).

Nothing here runs on its own. A promotion needs an explicit candidate ID (its
model SHA-256), the staged manifest of the model that is served right now as
the baseline, and a passing assessment of the candidate against it. The
previous model stays in the immutable registry, so one command restores it.

    python -m analysis.model_promotion promote ai4i_failure \\
        --candidate <sha256> --baseline <sha256>
    python -m analysis.model_promotion rollback ai4i_failure

No model is unpickled. Served files are replaced atomically.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

try:
    from analysis import model_registry as registry
except ImportError:  # pragma: no cover - script run from inside analysis/
    import model_registry as registry

ROOT = Path(__file__).resolve().parents[1]
STATE_NAME = "served.json"


class PromotionError(ValueError):
    """Promotion or rollback refused."""


def _served_path(root: Path, model_id: str) -> Path:
    if model_id not in registry.MODEL_NAMES:
        raise PromotionError("Unsupported model_id")
    return root / "analysis" / "artifacts" / registry.MODEL_NAMES[model_id]


def _state_path(root: Path, model_id: str) -> Path:
    return registry._registry_dir(root, model_id) / STATE_NAME


def load_manifest(repo_root: Path, model_id: str, model_sha256: str) -> dict:
    """Read and verify a staged manifest by its model SHA-256."""
    if not isinstance(model_sha256, str) or not registry.SHA256_RE.fullmatch(model_sha256):
        raise PromotionError("Candidate ID must be a model SHA-256")
    root = Path(repo_root).resolve()
    path = registry._registry_dir(root, model_id) / (model_sha256 + ".json")
    if not path.is_file() or path.is_symlink():
        raise PromotionError("No staged manifest for that model")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PromotionError("Staged manifest is unreadable") from exc
    if manifest.get("model_id") != model_id:
        raise PromotionError("Manifest belongs to another model family")
    return registry.verify_candidate(root, manifest)


def _read_state(root: Path, model_id: str) -> dict | None:
    path = _state_path(root, model_id)
    if not path.exists():
        return None
    if path.is_symlink() or not path.is_file():
        raise PromotionError("Promotion state must be a regular file")
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PromotionError("Promotion state is unreadable") from exc
    if not isinstance(state, dict) or set(state) != {"current", "previous", "changed_at"}:
        raise PromotionError("Promotion state has unexpected fields")
    return state


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".swap-", delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def _serve(root: Path, manifest: Mapping[str, object]) -> None:
    """Copy verified registry bytes over the served file, then re-check them."""
    source = root / str(manifest["relative_path"])
    target = _served_path(root, str(manifest["model_id"]))
    if target.is_symlink():
        raise PromotionError("Served model must not be a symlink")
    _write_atomic(target, source.read_bytes())
    if registry._sha256(target) != manifest["model_sha256"]:
        raise PromotionError("Served model bytes do not match after the swap")


def _record(root: Path, model_id: str, current: str, previous: str | None) -> dict:
    state = {
        "current": current,
        "previous": previous,
        "changed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    payload = (json.dumps(state, indent=2, sort_keys=True) + "\n").encode()
    _write_atomic(_state_path(root, model_id), payload)
    return state


def promote(repo_root: Path, model_id: str, *, candidate: str, baseline: str) -> dict:
    """Serve ``candidate`` in place of ``baseline`` after a passing assessment."""
    root = Path(repo_root).resolve()
    served = _served_path(root, model_id)
    baseline_manifest = load_manifest(root, model_id, baseline)
    candidate_manifest = load_manifest(root, model_id, candidate)
    if candidate == baseline:
        raise PromotionError("Candidate is already the baseline")
    if registry._sha256(served) != baseline:
        raise PromotionError("Baseline is not the model that is served now")
    review = registry.assess_candidate(root, baseline_manifest, candidate_manifest)
    if review["status"] != "manual_review_required":
        raise PromotionError("Candidate did not pass the assessment against the baseline")
    _serve(root, candidate_manifest)
    state = _record(root, model_id, current=candidate, previous=baseline)
    return {"action": "promoted", "model_id": model_id, "review": review, "state": state}


def rollback(repo_root: Path, model_id: str) -> dict:
    """Restore the model that was served before the last promotion."""
    root = Path(repo_root).resolve()
    state = _read_state(root, model_id)
    if not state or not state.get("previous"):
        raise PromotionError("Nothing to roll back to")
    served = _served_path(root, model_id)
    if registry._sha256(served) != state["current"]:
        raise PromotionError("Served model changed outside promotion; refusing to roll back")
    previous_manifest = load_manifest(root, model_id, state["previous"])
    _serve(root, previous_manifest)
    # A rollback is final: going forward again needs a fresh, assessed promotion.
    new_state = _record(root, model_id, current=state["previous"], previous=None)
    return {"action": "rolled_back", "model_id": model_id, "state": new_state}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    up = sub.add_parser("promote")
    up.add_argument("model_id", choices=sorted(registry.MODEL_NAMES))
    up.add_argument("--candidate", required=True)
    up.add_argument("--baseline", required=True)
    back = sub.add_parser("rollback")
    back.add_argument("model_id", choices=sorted(registry.MODEL_NAMES))
    for command in (up, back):
        command.add_argument("--repo-root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    try:
        if args.command == "promote":
            result = promote(
                args.repo_root, args.model_id, candidate=args.candidate, baseline=args.baseline
            )
        else:
            result = rollback(args.repo_root, args.model_id)
    except (PromotionError, registry.RegistryError) as exc:
        print(f"{args.command} refused: {exc}", file=sys.stderr)
        return 2
    json.dump(result, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
