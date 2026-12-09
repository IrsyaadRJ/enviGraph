"""Resolve and validate complete enviGraph / enviFormer run bundles without moving artifacts.

Combines bundle resolution, architecture/tokenizer verification, output guards,
run-identity manifests, and lightweight checkpoint pin protection with zero
external notebook dependencies.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import uuid

from envigraph.utils.model_identity import (
    canonical_model_name,
    is_envigraph_model,
    model_storage_names,
)

PIN_DIRECTORY = ".checkpoint_references"

ARCHITECTURE_KEYS = (
    "d_model",
    "n_heads",
    "n_layers",
    "d_feedforward",
    "encoder_hidden_size",
    "encoder_num_layers",
    "encoder_attn_heads",
    "attn_enc_num_layers",
    "attn_enc_hidden_size",
    "attn_enc_heads",
    "attn_enc_filter_size",
    "rel_pos_buckets",
    "rel_pos_type",
    "decoder_rel_pos_buckets",
    "decoder_rel_pos_type",
    "compute_graph_distance",
)


def atomic_json(path: str | Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def is_initialization_snapshot(path: str | Path) -> bool:
    """Frozen downstream sources are not automatic training resume candidates."""
    return bool(re.fullmatch(r"source-[0-9a-f]{64}\.ckpt", Path(path).name))


def _pin_sha(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Checkpoint reference requires a SHA-256 digest")
    return value


def _pin_name(value: str) -> str:
    if (
        not isinstance(value, str)
        or Path(value).name != value
        or ":" in value
        or "\\" in value
        or not value.endswith(".ckpt")
    ):
        raise ValueError("Checkpoint reference requires a direct checkpoint filename")
    return value


def _pin_directory(checkpoint: str | Path) -> Path:
    checkpoint = Path(checkpoint)
    key = hashlib.sha256(_pin_name(checkpoint.name).encode()).hexdigest()
    return checkpoint.parent / PIN_DIRECTORY / key


def pin_checkpoint(checkpoint: str | Path, digest: str, reference_id: str) -> None:
    """Publish an independent immutable pin protecting checkpoint weights from cleanup."""
    checkpoint = Path(checkpoint)
    payload = {
        "schema_version": 1,
        "checkpoint": _pin_name(checkpoint.name),
        "checkpoint_sha256": _pin_sha(digest),
        "reference_id": _pin_sha(reference_id),
    }
    path = _pin_directory(checkpoint) / f"{reference_id}.json"
    if path.exists():
        if path.is_symlink() or json.loads(path.read_text(encoding="utf-8")) != payload:
            raise ValueError(f"Checkpoint protection record changed: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint_is_pinned(checkpoint: str | Path, *, other_directories=()) -> bool:
    """Protect a checkpoint filename when a pin record exists beside it."""
    checkpoint = Path(checkpoint)
    for path in (checkpoint, *(Path(root) / checkpoint.name for root in other_directories)):
        directory = _pin_directory(path)
        if directory.is_symlink():
            return True
        try:
            if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
                return True
        except OSError:
            return True
    return False


def assert_checkpoint_replaceable(checkpoint: str | Path, *, other_directories=()) -> None:
    checkpoint = Path(checkpoint)
    if checkpoint.exists() and checkpoint_is_pinned(checkpoint, other_directories=other_directories):
        raise ValueError(f"Checkpoint is referenced by downstream results and cannot be overwritten: {checkpoint}")


def _effective_architecture(config: dict) -> dict:
    defaults = {
        "encoder_hidden_size": config.get("d_model"),
        "encoder_num_layers": 3,
        "encoder_attn_heads": config.get("n_heads"),
        "attn_enc_num_layers": 2,
        "attn_enc_hidden_size": config.get("d_model"),
        "attn_enc_heads": config.get("n_heads"),
        "attn_enc_filter_size": config.get("d_feedforward"),
        "rel_pos_buckets": 11,
        "rel_pos_type": "emb_only",
        "decoder_rel_pos_buckets": 0,
        "decoder_rel_pos_type": "emb_only",
        "compute_graph_distance": True,
    }
    return {key: config.get(key, defaults.get(key)) for key in ARCHITECTURE_KEYS}


def validated_checkpoint_config(checkpoint: dict, saved_config: dict | None) -> dict:
    embedded = checkpoint.get("hyper_parameters", {}).get("config")
    if not embedded:
        if not saved_config:
            raise ValueError("Checkpoint has no saved architecture configuration.")
        return dict(saved_config)
    if saved_config:
        old, sidecar = _effective_architecture(embedded), _effective_architecture(saved_config)
        conflicts = [key for key in ARCHITECTURE_KEYS if old[key] != sidecar[key]]
        if conflicts:
            details = ", ".join(
                f"{key}: checkpoint={old[key]!r}, config.json={sidecar[key]!r}" for key in conflicts
            )
            raise ValueError(f"Conflicting checkpoint architecture: {details}")
    return {**(saved_config or {}), **embedded}


def result_dir(args) -> Path:
    explicit = getattr(args, "output_dir", None)
    return (
        Path(explicit)
        if explicit
        else Path("results") / model_storage_names(args.model_name)[0] / f"{args.data_name}_{args.preprocessor}"
    )


def fold_result_dir(args, fold: int) -> Path:
    base = result_dir(args)
    return base.with_name(f"{base.name}_fold_{fold}")


def _read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bundle_directory(path: str | Path) -> Path:
    """Accept a run directory, its checkpoints directory, or an exact checkpoint file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Explicit run/checkpoint does not exist: {path}")
    if path.is_file() and path.suffix != ".ckpt":
        raise ValueError(f"Expected a .ckpt checkpoint or run directory: {path}")
    current = path.parent if path.is_file() else path
    if current.name == "checkpoints":
        current = current.parent
    if re.fullmatch(r"fold_\d+", current.name):
        return current.parent
    match = re.fullmatch(r"(.+)_fold_\d+", current.name)
    if match:
        aggregate = current.with_name(match.group(1))
        if aggregate.is_dir():
            return aggregate
    return current


def resolve_run_dir(
    model_name: str,
    data_name: str,
    preprocessor: str,
    source_path: str | Path | None = None,
    search_aliases: bool = True,
    required: bool = True,
    results_root: str | Path = "results",
) -> Path | None:
    if source_path:
        return _bundle_directory(source_path)
    names = model_storage_names(model_name)
    if not search_aliases:
        names = names[:1]
    candidates = [Path(results_root) / name / f"{data_name}_{preprocessor}" for name in names]
    existing = list(dict.fromkeys(path.resolve() for path in candidates if path.is_dir()))
    if len(existing) > 1:
        raise ValueError(
            "Ambiguous model runs; select --source-run-dir or --pretrained-path explicitly: "
            + ", ".join(str(path) for path in existing)
        )
    if existing:
        return existing[0]
    if required:
        raise FileNotFoundError("No matching model run. Checked: " + ", ".join(map(str, candidates)))
    return None


def select_checkpoint(checkpoint_dir: str | Path, policy: str = "best") -> Path:
    if policy not in {"best", "last", "latest"}:
        raise ValueError(f"Unknown checkpoint selection policy: {policy}")
    path = Path(checkpoint_dir)
    candidates = [
        candidate
        for candidate in sorted(path.glob("*.ckpt"))
        if not is_initialization_snapshot(candidate)
    ]
    if not candidates:
        raise FileNotFoundError(f"No checkpoints in {path}")
    if policy in {"last", "latest"} and (path / "last.ckpt").is_file():
        return path / "last.ckpt"
    if policy == "best":
        candidates = [candidate for candidate in candidates if "best" in candidate.name] or candidates

    def order(candidate: Path):
        epoch = re.search(r"epoch[=_-]?(\d+)", candidate.stem)
        step = re.search(r"step[=_-]?(\d+)", candidate.stem)
        return (int(step[1]) if step else -1, int(epoch[1]) if epoch else -1, candidate.name)

    return max(candidates, key=order)


@dataclass(frozen=True)
class RunBundle:
    run_dir: Path
    checkpoint_path: Path
    requested_model_name: str
    data_name: str
    preprocessor: str
    fold: int | None = None

    @property
    def config_path(self) -> Path:
        return self.run_dir / "config.json"

    @property
    def tokens_path(self) -> Path:
        return self.run_dir / "tokens.json"

    @cached_property
    def checkpoint(self) -> dict:
        import torch
        import torch.serialization

        torch.serialization.add_safe_globals([argparse.Namespace])
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        if "state_dict" not in checkpoint:
            raise ValueError(f"Checkpoint has no state_dict: {self.checkpoint_path}")
        saved_args = checkpoint.get("hyper_parameters", {}).get("p_args", {})

        def field(key: str):
            return saved_args.get(key) if isinstance(saved_args, dict) else getattr(saved_args, key, None)

        name = field("model_name")
        if name and canonical_model_name(name) != canonical_model_name(self.requested_model_name):
            raise ValueError(f"Checkpoint model {name!r} does not match {self.requested_model_name!r}")
        for key, expected in (("data_name", self.data_name), ("preprocessor", self.preprocessor)):
            actual = field(key)
            if actual and actual != expected:
                raise ValueError(f"Checkpoint {key}={actual!r}, requested {expected!r}")
        return checkpoint

    @cached_property
    def source_model_name(self) -> str:
        args = self.checkpoint.get("hyper_parameters", {}).get("p_args", {})
        name = args.get("model_name") if isinstance(args, dict) else getattr(args, "model_name", None)
        return name or (
            self.run_dir.parent.name if is_envigraph_model(self.run_dir.parent.name) else self.requested_model_name
        )

    @property
    def recorded_model_name(self) -> str:
        return self.source_model_name

    @cached_property
    def config(self) -> dict:
        return validated_checkpoint_config(self.checkpoint, _read_json(self.config_path))

    @cached_property
    def tokenizer(self) -> tuple[dict[str, int], dict[int, str]]:
        tokens = _read_json(self.tokens_path)
        if not isinstance(tokens, list) or len(tokens) != 2:
            raise ValueError(f"Expected [token_to_id, id_to_token] tokenizer: {self.tokens_path}")
        forward, inverse = tokens[0], {int(key): value for key, value in tokens[1].items()}
        if set(forward.values()) != set(range(len(forward))) or inverse != {
            index: token for token, index in forward.items()
        }:
            raise ValueError(f"Tokenizer mappings are inconsistent: {self.tokens_path}")
        for key in ("embedding.weight", "linear.weight", "linear.bias"):
            value = self.checkpoint["state_dict"].get(key)
            if value is not None and value.shape[0] != len(forward):
                raise ValueError(f"Tokenizer size does not match checkpoint {key}: {self.tokens_path}")
        return forward, inverse


def resolve_bundle(
    model_name: str,
    data_name: str,
    preprocessor: str,
    source_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    fold: int | None = None,
    policy: str = "best",
    required: bool = True,
    search_aliases: bool = True,
    results_root: str | Path = "results",
    require_splits: bool = False,
    explicit_path: str | Path | None = None,
) -> RunBundle | None:
    source_path = source_path or explicit_path
    if checkpoint_path and not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f"Explicit checkpoint does not exist: {checkpoint_path}")
    if source_path and Path(source_path).is_file():
        if checkpoint_path and Path(checkpoint_path).resolve() != Path(source_path).resolve():
            raise ValueError("Source path and checkpoint path select different checkpoints.")
        checkpoint_path = source_path
    run_dir = resolve_run_dir(
        model_name,
        data_name,
        preprocessor,
        source_path or checkpoint_path,
        search_aliases,
        required,
        results_root,
    )
    if run_dir is None:
        return None
    if checkpoint_path:
        checkpoint_path = Path(checkpoint_path)
        if _bundle_directory(checkpoint_path).resolve() != run_dir.resolve():
            raise ValueError("Checkpoint and config/tokenizer must belong to the same run bundle.")
        if fold is not None and not any(re.search(rf"(?:^|_)fold_{fold}$", part) for part in checkpoint_path.parts):
            raise ValueError(f"Explicit checkpoint is not in fold_{fold}: {checkpoint_path}")
    else:
        checkpoint_dirs = (
            [run_dir / "checkpoints"]
            if fold is None
            else [
                run_dir / f"fold_{fold}" / "checkpoints",
                run_dir.with_name(f"{run_dir.name}_fold_{fold}") / "checkpoints",
            ]
        )
        existing = [path for path in checkpoint_dirs if any(path.glob("*.ckpt"))]
        if len(existing) > 1:
            raise ValueError(
                "Ambiguous fold checkpoint layouts; select an exact checkpoint: " + ", ".join(map(str, existing))
            )
        if not existing:
            if not required and not source_path:
                return None
            raise FileNotFoundError("No checkpoints found. Checked: " + ", ".join(map(str, checkpoint_dirs)))
        checkpoint_path = select_checkpoint(existing[0], policy)
    for filename in ("config.json", "tokens.json"):
        if not (run_dir / filename).is_file():
            raise FileNotFoundError(f"Incomplete run bundle: missing {run_dir / filename}")
    if require_splits:
        split = run_dir / (f"fold_{fold}_splits.json" if fold is not None else "split.json")
        if not split.is_file():
            raise FileNotFoundError(f"Missing historical split file: {split}")
    bundle = RunBundle(run_dir, checkpoint_path, model_name, data_name, preprocessor, fold)
    # Validate before model construction can create directories or write caches.
    _ = bundle.config
    _ = bundle.tokenizer
    manifest_path = run_dir / "run_identity.json"
    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        for filename, expected in manifest.get("artifact_digests", {}).items():
            artifact = run_dir / filename
            if (
                filename in {"config.json", "tokens.json", "split.json"}
                or re.fullmatch(r"fold_\d+_splits\.json", filename)
                or re.fullmatch(r"fold_\d+/training_split\.json", filename)
            ):
                if not artifact.is_file() or file_digest(artifact) != expected:
                    raise ValueError(f"Run artifact digest mismatch: {artifact}")
    return bundle


resolve_run_bundle = resolve_bundle


def restore_source_preprocessing(args, bundle: RunBundle):
    """Use checkpoint-coupled sequence limits/tokenization without overwriting local output_dir."""
    saved = bundle.checkpoint.get("hyper_parameters", {}).get("p_args", {})
    for key in ("max_len", "min_len", "tokenizer"):
        value = saved.get(key) if isinstance(saved, dict) else getattr(saved, key, None)
        if value is not None:
            if getattr(args, key, None) != value:
                print(f"Using saved checkpoint {key}={value!r}")
            setattr(args, key, value)
    return args


def guard_output_dir(args, source: RunBundle | None = None, operation: str = "fresh", config=None, fold=None) -> Path:
    destination = result_dir(args)
    resuming = operation == "resume"
    if source and resuming and destination.resolve() != source.run_dir.resolve():
        raise ValueError("Resume must continue the selected source run directory; use fine-tuning for a new run.")
    if (
        source
        and not resuming
        and operation in {"fresh", "pretrain", "finetune", "scratch"}
        and destination.resolve() == source.run_dir.resolve()
    ):
        raise ValueError("A new training run cannot overwrite its source run.")
    if operation in {"fresh", "pretrain", "finetune", "scratch"}:
        roots = [destination] if fold is None else [destination / f"fold_{fold}", fold_result_dir(args, fold)]
        occupied = [path for root in roots if root.exists() for path in root.rglob("*.ckpt")]
        if occupied:
            raise FileExistsError(
                f"Training destination already contains checkpoints: {occupied[0]}. Select --output-dir or resume explicitly."
            )
    identity = destination / "run_identity.json"
    if identity.is_file():
        previous = _read_json(identity)
        for key, expected in (
            ("canonical_model_name", canonical_model_name(args.model_name)),
            ("data_name", args.data_name),
            ("preprocessor", args.preprocessor),
        ):
            prev_val = previous.get(key)
            if prev_val is not None:
                comparable_prev = canonical_model_name(prev_val) if key == "canonical_model_name" else prev_val
                if comparable_prev != expected:
                    raise ValueError(f"Output directory belongs to a different {key}: {destination}")
        old_source = previous.get("source", {})
        if source is None and old_source and operation in {"fresh", "pretrain", "finetune", "scratch"}:
            raise ValueError(
                f"Scratch training cannot reuse an output directory initialized from pretrained weights: {destination}"
            )
        if (
            source is not None
            and not old_source
            and previous.get("operation") in {"finetune", "scratch"}
            and operation == "finetune"
        ):
            raise ValueError(f"Pretrained fine-tuning cannot reuse an existing scratch run: {destination}")
        if (
            source
            and old_source.get("run_dir")
            and operation == "evaluate"
            and destination.resolve() != source.run_dir.resolve()
        ):
            if Path(old_source["run_dir"]).resolve() != source.run_dir.resolve():
                raise ValueError(
                    f"Evaluation destination belongs to another source run: {destination}. Select a new --output-dir."
                )
        if source and old_source.get("checkpoint_sha256") and operation == "finetune":
            if old_source["checkpoint_sha256"] != file_digest(source.checkpoint_path):
                raise ValueError(f"Output directory contains folds from another pretrained checkpoint: {destination}")
    if config and (destination / "config.json").is_file():
        existing = _read_json(destination / "config.json")
        if _effective_architecture(existing) != _effective_architecture(config):
            raise ValueError(f"Output directory has a conflicting saved architecture: {destination}")
    return destination


def write_run_identity(args, source: RunBundle | None = None, operation: str = "fresh", config=None) -> dict:
    destination = result_dir(args)
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "run_identity.json"
    previous = _read_json(manifest_path) if manifest_path.is_file() else {}
    payload = {
        **previous,
        "schema_version": 1,
        "run_id": previous.get("run_id") or str(uuid.uuid4()),
        "canonical_model_name": canonical_model_name(args.model_name),
        "recorded_model_name": previous.get(
            "recorded_model_name",
            source.source_model_name if source and operation == "resume" else args.model_name,
        ),
        "data_name": args.data_name,
        "preprocessor": args.preprocessor,
        "operation": operation,
        "output_dir": str(destination.resolve()),
    }
    if source:
        record = {
            "recorded_model_name": source.source_model_name,
            "run_dir": str(source.run_dir.resolve()),
            "checkpoint_path": str(source.checkpoint_path.resolve()),
            "checkpoint_sha256": file_digest(source.checkpoint_path),
        }
        if operation == "resume":
            payload["resume_source"] = record
        elif operation == "evaluate" and destination.resolve() == source.run_dir.resolve():
            payload["evaluation_source"] = record
        else:
            payload["source"] = record
    if config is not None:
        payload["architecture"] = _effective_architecture(config)
    payload["preprocessing"] = {
        key: getattr(args, key, None) for key in ("preprocessor", "tokenizer", "max_len", "min_len")
    }
    for field in ("start_fold", "end_fold", "weights_dataset"):
        value = getattr(args, field, None)
        if value is not None:
            payload[field] = value
    files = [destination / name for name in ("config.json", "tokens.json", "split.json", "dataset_provenance.json")]
    files.extend(destination.glob("fold_*_splits.json"))
    files.extend(destination.glob("fold_*/training_split.json"))
    payload["artifact_digests"] = {
        path.relative_to(destination).as_posix(): file_digest(path) for path in files if path.is_file()
    }
    repo = Path(__file__).resolve().parents[2]
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True, timeout=10
        )
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        payload["code_revision"], payload["code_dirty"] = revision.stdout.strip(), bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        payload["code_revision"], payload["code_dirty"] = None, None
    atomic_json(manifest_path, payload)
    return payload


def validate_fresh_pretraining_artifacts(args, tokenizer) -> None:
    """Do not reinterpret old encoded token IDs using a changed registry."""
    destination = result_dir(args)
    tokens_path = destination / "tokens.json"
    if tokens_path.is_file():
        saved = _read_json(tokens_path)
        normalized = (saved[0], {int(key): value for key, value in saved[1].items()})
        if normalized != (tokenizer[0], tokenizer[1]):
            raise ValueError(
                f"Existing tokenizer differs from fresh-training tokenizer: {tokens_path}. Select a new --output-dir."
            )
    encoded = list(destination.glob("*_encoded.pt"))
    if encoded:
        identity_path = destination / "run_identity.json"
        if not identity_path.is_file():
            raise ValueError(
                f"Encoded caches have no validated preprocessing provenance: {destination}. Select a new --output-dir."
            )
        identity = _read_json(identity_path)
        expected = {key: getattr(args, key, None) for key in ("preprocessor", "tokenizer", "max_len", "min_len")}
        if identity.get("preprocessing") != expected:
            raise ValueError(
                f"Encoded caches have incompatible preprocessing provenance: {destination}. Select a new --output-dir."
            )
        for filename in ("tokens.json", "split.json"):
            expected_digest = identity.get("artifact_digests", {}).get(filename)
            if (
                not expected_digest
                or not (destination / filename).is_file()
                or file_digest(destination / filename) != expected_digest
            ):
                raise ValueError(f"Encoded cache provenance cannot authenticate {filename}: {destination}")


def is_scoped_run(args) -> bool:
    return bool(
        getattr(args, "output_dir", "")
        or getattr(args, "source_run_dir", "")
        or getattr(args, "progress_save_dir", "")
        or getattr(args, "_explicit_resume", False)
    )


def resolve_envi_bundle(*args, **kwargs) -> RunBundle | None:
    bundle = resolve_bundle(*args, **kwargs)
    if bundle is None:
        return None
    embedded = bundle.checkpoint.get("hyper_parameters", {}).get("config", {})
    sidecar = _read_json(bundle.config_path)
    keys = {"d_model", "n_heads", "d_feedforward", "n_layers", "dropout", "embed_dropout", "smoothing"}
    conflicts = [key for key in keys if key in embedded and key in sidecar and embedded[key] != sidecar[key]]
    if conflicts:
        raise ValueError("Conflicting checkpoint architecture: " + ", ".join(sorted(conflicts)))
    return bundle


def prepare_pretraining_run(args) -> RunBundle | None:
    from envigraph.utils.training_run_state import restore_training_settings

    explicit = getattr(args, "source_run_dir", "") or getattr(args, "resume_from", "")
    resume = getattr(args, "resume", True)
    if explicit and not resume:
        raise ValueError("--source-run-dir/--resume-from selects a resume; remove --no-resume")
    if getattr(args, "initialize_from", "") and explicit:
        raise ValueError("Weights-only initialization and full-state resume are mutually exclusive")
    source = None
    if resume and not getattr(args, "initialize_from", ""):
        source = (
            resolve_envi_bundle(
                args.model_name,
                args.data_name,
                args.preprocessor,
                source_path=explicit or None,
                checkpoint_path=getattr(args, "resume_from", "") or None,
                results_root="results",
                search_aliases=False,
                required=bool(explicit),
                require_splits=True,
                policy="last",
            )
            if explicit
            else None
        )
        if source is None and not explicit and (result_dir(args) / "checkpoints").is_dir():
            if any((result_dir(args) / "checkpoints").glob("*.ckpt")):
                source = resolve_envi_bundle(
                    args.model_name,
                    args.data_name,
                    args.preprocessor,
                    source_path=result_dir(args),
                    require_splits=True,
                    policy="last",
                )
    if source:
        if getattr(args, "output_dir", "") and result_dir(args).resolve() != source.run_dir.resolve():
            raise ValueError("Full-state resume must continue the selected source run directory")
        args.output_dir = str(source.run_dir)
        restore_source_preprocessing(args, source)
        restore_training_settings(args, source)
        args._validated_pretraining_split = str(source.run_dir / "split.json")
    return source


def preserve_bundle_sidecars(args, source, config, tokenizer, *, resuming: bool = False) -> None:
    destination = result_dir(args)
    destination.mkdir(parents=True, exist_ok=True)
    if not resuming:
        atomic_json(destination / "config.json", config)
        atomic_json(destination / "tokens.json", tokenizer)


def resolve_training_split(bundle: RunBundle, fold: int) -> Path:
    candidates = [
        bundle.run_dir / f"fold_{fold}" / "training_split.json",
        bundle.checkpoint_path.parent.parent / "training_split.json",
    ]
    existing = list(dict.fromkeys(path.resolve() for path in candidates if path.is_file()))
    if not existing:
        raise FileNotFoundError(
            f"Exact fine-tuning resume requires the saved internal train/validation split: {candidates[0]}"
        )
    if len(existing) > 1 and _read_json(existing[0]) != _read_json(existing[1]):
        raise ValueError("Conflicting internal training splits in nested and sibling fold layouts")
    return existing[0]


def preserve_evaluation_bundle(args, source: RunBundle, fold: int) -> None:
    destination = guard_output_dir(args, source=source, operation="evaluate", config=source.config)
    record = {
        "source_run_dir": str(source.run_dir.resolve()),
        "checkpoint_path": str(source.checkpoint_path.resolve()),
        "checkpoint_sha256": file_digest(source.checkpoint_path),
        "recorded_model_name": source.source_model_name,
    }
    path = destination / "evaluation_sources.json"
    existing = _read_json(path) if path.is_file() else {}
    if str(fold) in existing and existing[str(fold)]["checkpoint_sha256"] != record["checkpoint_sha256"]:
        raise ValueError(f"Evaluation fold {fold} contains another checkpoint; select a new --output-dir")
    for name, payload in (("config.json", source.config), ("tokens.json", source.tokenizer)):
        target = destination / name
        if (
            destination.resolve() != source.run_dir.resolve()
            and target.is_file()
            and _read_json(target) != json.loads(json.dumps(payload))
        ):
            raise ValueError(f"Evaluation destination has different saved artifacts: {target}")
        if not target.exists():
            atomic_json(target, payload)
    existing[str(fold)] = record
    atomic_json(path, existing)
    write_run_identity(args, source=source, operation="evaluate", config=source.config)
