"""Recovery sidecars and checkpoint-boundary copies for explicit training runs."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import shutil
import uuid

from pytorch_lightning.callbacks import ModelCheckpoint

from envigraph.utils.artifacts import (
    assert_checkpoint_replaceable,
    atomic_json,
    checkpoint_is_pinned,
    file_digest,
    is_initialization_snapshot,
    result_dir,
)

__all__ = [
    "atomic_json",
    "saved_arguments",
    "restore_training_settings",
    "write_training_config",
    "write_pretraining_evaluation",
    "progress_diagnostic_files",
    "save_progress_bundle",
    "RunModelCheckpoint",
    "checkpoint_callback",
    "is_initialization_snapshot",
    "checkpoint_is_pinned",
    "assert_checkpoint_replaceable",
]


def saved_arguments(bundle) -> dict:
    saved = bundle.checkpoint.get("hyper_parameters", {}).get("p_args", {})
    return dict(saved) if isinstance(saved, dict) else vars(saved).copy()


def restore_training_settings(args, bundle):
    """Restore checkpoint-coupled settings; epochs remains a total training budget."""
    saved = saved_arguments(bundle)
    checkpoint = bundle.checkpoint
    for key in ("optimizer_states", "lr_schedulers", "callbacks", "loops"):
        if not checkpoint.get(key):
            raise ValueError(f"Full-state resume requires saved {key}: {bundle.checkpoint_path}")
    if getattr(args, "lr", None) is not None and args.lr != bundle.config.get("lr"):
        raise ValueError("Full-state resume must preserve the checkpoint learning-rate scale")
    args.lr = bundle.config.get("lr")
    for key in (
        "batch_size",
        "batch_type",
        "accumulation_count",
        "patience",
        "patience_intervals",
        "monitor_metric",
        "augment_count",
        "debug",
        "tokenizer",
        "max_len",
        "min_len",
        "max_steps",
        "val_check_interval",
        "save_interval",
        "log_every_n_steps",
    ):
        if key in saved:
            setattr(args, key, saved[key])
    if "batch_size" not in saved:
        raise ValueError("Full-state resume requires the checkpoint's actual loader batch_size")
    args.checkpoint_retention = saved.get("checkpoint_retention")
    args._preserve_resume_callbacks = True
    return args


def write_training_config(args, config, stage, fold=None, trainer=None):
    """Record effective loader settings separately from architectural reference batch size."""
    fields = (
        "model_name",
        "base_model_name",
        "data_name",
        "weights_dataset",
        "preprocessor",
        "tokenizer",
        "max_len",
        "min_len",
        "batch_size",
        "batch_type",
        "epochs",
        "patience",
        "monitor_metric",
        "augment_count",
        "debug",
        "accumulation_count",
        "data_file",
        "data_sha256",
        "max_steps",
        "val_check_interval",
        "save_interval",
        "patience_intervals",
        "checkpoint_retention",
    )
    payload = {key: getattr(args, key) for key in fields if hasattr(args, key)}
    payload.update(
        schema_version=1,
        stage=stage,
        fold=fold,
        lr=config.get("lr"),
        model_reference_batch_size=config.get("batch_size"),
        warm_up=config.get("warm_up"),
        dropout=config.get("dropout"),
    )
    if trainer is not None:
        for key in ("accumulate_grad_batches", "max_epochs", "max_steps", "precision"):
            value = getattr(trainer, key, None)
            if isinstance(value, (str, int, float, bool, dict)) or value is None:
                payload[key] = value
    destination = result_dir(args)
    split_path = destination / "split.json"
    if stage == "pretraining" and split_path.is_file():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        payload["split_sha256"] = file_digest(split_path)
        payload["split_sizes"] = {
            key: len(split[key]) for key in ("train", "val", "test") if isinstance(split.get(key), list)
        }
    provenance_path = destination / "dataset_provenance.json"
    if provenance_path.is_file():
        payload["dataset_provenance"] = json.loads(provenance_path.read_text(encoding="utf-8"))
    atomic_json(destination / "run_training_config.json", payload)
    if fold is not None:
        atomic_json(destination / f"fold_{fold}" / "run_training_config.json", payload)
    return payload


def write_pretraining_evaluation(args, checkpoint_path, *, trainer=None):
    """Persist which weights actually produced the held-out pretraining metrics."""
    path = Path(checkpoint_path) if checkpoint_path else None
    payload = {
        "schema_version": 1,
        "stage": "pretraining_heldout",
        "dataset_id": args.data_name,
        "checkpoint_path": str(path) if path else None,
        "checkpoint_sha256": file_digest(path) if path and path.is_file() else None,
        "weights_source": "checkpoint" if path else "in_memory_weights",
        "fallback": not bool(path),
    }
    if trainer is not None:
        payload["global_step"] = getattr(trainer, "global_step", None)
        payload["epoch"] = getattr(trainer, "current_epoch", None)
    atomic_json(result_dir(args) / "pretraining_evaluation.json", payload)
    return payload


def progress_diagnostic_files(root):
    """Yield portable metadata and flushed training diagnostics, excluding caches."""
    root = Path(root)
    for path in root.rglob("*"):
        if (
            not path.is_file()
            or path.name == "progress_manifest.json"
            or any(part.startswith(".") for part in path.relative_to(root).parts)
            or path.suffix == ".tmp"
        ):
            continue
        if (
            path.suffix == ".json"
            or path.name in {"train_metrics.png", "hparams.yaml"}
            or path.name.startswith("events.out.tfevents.")
        ):
            yield path


def save_progress_bundle(run_dir, checkpoint_path, progress_save_dir, fold=None, checkpoint_state=None):
    """Copy completed checkpoint files, then commit a manifest of verified bytes."""
    run_dir, checkpoint_path, destination = map(Path, (run_dir, checkpoint_path, progress_save_dir))
    if destination.resolve() == run_dir.resolve() or run_dir.resolve() in destination.resolve().parents:
        raise ValueError("progress_save_dir must be separate from the local run directory")
    required = [run_dir / name for name in ("config.json", "tokens.json", "run_training_config.json")]
    required.append(run_dir / ("split.json" if fold is None else f"fold_{fold}_splits.json"))
    internal_split = None
    if fold is not None:
        internal_split = run_dir / f"fold_{fold}" / "training_split.json"
        if not internal_split.is_file():
            internal_split = checkpoint_path.parent.parent / "training_split.json"
        required.append(internal_split)
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Cannot save recoverable progress: missing {path}")
    if fold is None:
        files = {path.relative_to(run_dir).as_posix(): path for path in progress_diagnostic_files(run_dir)}
    else:
        aggregate_metadata = (
            "config.json",
            "tokens.json",
            "run_training_config.json",
            "run_identity.json",
            "dataset_provenance.json",
            "data_provenance.json",
            f"fold_{fold}_splits.json",
        )
        files = {name: run_dir / name for name in aggregate_metadata if (run_dir / name).is_file()}
        fold_dir = checkpoint_path.parent.parent
        for path in progress_diagnostic_files(fold_dir):
            files[(Path(f"fold_{fold}") / path.relative_to(fold_dir)).as_posix()] = path
        identity_path = run_dir / "run_identity.json"
        if identity_path.is_file():
            identity = json.loads(identity_path.read_text(encoding="utf-8"))
            saved_identity = destination / "run_identity.json"
            if saved_identity.is_file():
                previous_identity = json.loads(saved_identity.read_text(encoding="utf-8"))
                if (
                    identity.get("run_id")
                    and previous_identity.get("run_id")
                    and identity["run_id"] != previous_identity["run_id"]
                ):
                    raise ValueError("Progress destination belongs to another run")
            for relative, expected in identity.get("artifact_digests", {}).items():
                if (
                    relative not in {"config.json", "tokens.json", "split.json", "dataset_provenance.json"}
                    and not re.fullmatch(r"fold_\d+_splits\.json", relative)
                    and not re.fullmatch(r"fold_\d+/training_split\.json", relative)
                ):
                    continue
                source = (run_dir / relative).resolve()
                target = (destination / relative).resolve()
                if (
                    not source.is_relative_to(run_dir.resolve())
                    or not source.is_file()
                    or file_digest(source) != expected
                ):
                    raise ValueError(f"Authenticated recovery artifact is missing or changed locally: {source}")
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError(f"Authenticated recovery artifact leaves the saved run: {target}")
                if target.exists() and (not target.is_file() or file_digest(target) != expected):
                    raise ValueError(f"Authenticated recovery artifact differs from the saved run: {target}")
                files[relative] = source
    if internal_split is not None:
        files[f"fold_{fold}/training_split.json"] = internal_split
    checkpoint_state = checkpoint_state or {}
    policy = checkpoint_state.get("checkpoint_retention")
    if policy not in (None, "best", "all_best"):
        raise ValueError(f"Unsupported checkpoint retention: {policy}")
    checkpoint_relative = "checkpoints" if fold is None else f"fold_{fold}/checkpoints"
    checkpoint_dir = checkpoint_path.parent.resolve()

    def checkpoint_relative_path(value):
        if not value:
            return None
        path = Path(value)
        if path.parent.resolve() != checkpoint_dir or not path.is_file():
            return None
        return f"{checkpoint_relative}/{path.name}"

    selected_relative = f"{checkpoint_relative}/{checkpoint_path.name}"
    best = checkpoint_relative_path(checkpoint_state.get("best_model_path"))
    last = checkpoint_relative_path(checkpoint_state.get("last_model_path"))
    current = {selected_relative}
    current.update(
        relative
        for value in checkpoint_state.get("best_k_models", [])
        if (relative := checkpoint_relative_path(value))
    )
    current.update(value for value in (best, last) if value)
    retained_best = [
        relative
        for value in checkpoint_state.get("retained_best_checkpoints", [])
        if (relative := checkpoint_relative_path(value))
    ]
    if policy == "all_best":
        current.update(retained_best)
    for path in checkpoint_path.parent.glob("*.ckpt"):
        relative = f"{checkpoint_relative}/{path.name}"
        if (
            not policy
            or relative in current
            or checkpoint_is_pinned(path, other_directories=(destination / checkpoint_relative,))
        ):
            files[relative] = path
    if selected_relative not in files:
        raise FileNotFoundError(checkpoint_path)
    destination.mkdir(parents=True, exist_ok=True)
    previous_path = destination / "progress_manifest.json"
    previous_bytes = previous_path.read_bytes() if previous_path.is_file() else None
    previous = json.loads(previous_bytes) if previous_bytes is not None else {}
    if previous.get("source_run_dir") and Path(previous["source_run_dir"]).resolve() != run_dir.resolve():
        old_identity = destination / "run_identity.json"
        new_identity = run_dir / "run_identity.json"
        old_id = json.loads(old_identity.read_text(encoding="utf-8")).get("run_id") if old_identity.is_file() else None
        new_id = json.loads(new_identity.read_text(encoding="utf-8")).get("run_id") if new_identity.is_file() else None
        if not old_id or old_id != new_id:
            raise ValueError("Progress destination belongs to another run")
    digests = dict(previous.get("artifact_digests", {}))
    set_key = "pretraining" if fold is None else f"fold_{fold}"
    previous_set = previous.get("checkpoint_sets", {}).get(set_key, {})
    if policy == "all_best" and previous_set.get("checkpoint_retention") == "all_best":
        for relative in previous_set.get("retained_best_checkpoints", []):
            if (
                relative in current
                or Path(relative).parent.as_posix() != checkpoint_relative
                or not relative.endswith(".ckpt")
            ):
                continue
            expected = previous.get("artifact_digests", {}).get(relative)
            candidates = (checkpoint_dir / Path(relative).name, destination / relative)
            source = next(
                (path for path in candidates if expected and path.is_file() and file_digest(path) == expected),
                None,
            )
            if source is None:
                raise ValueError(f"Cannot preserve previously retained best checkpoint: {relative}")
            files[relative] = source
            current.add(relative)
            retained_best.append(relative)
    owned = (
        {
            relative: digest
            for relative, digest in previous_set.get("owned_checkpoint_digests", {}).items()
            if Path(relative).parent.as_posix() == checkpoint_relative and relative.endswith(".ckpt")
        }
        if policy
        else {}
    )
    if policy:
        for name, digest in checkpoint_state.get("owned_checkpoint_digests", {}).items():
            if Path(name).name == name and name.endswith(".ckpt"):
                owned[f"{checkpoint_relative}/{name}"] = digest
    obsolete = {
        relative: digest
        for relative, digest in owned.items()
        if relative not in current
        and not checkpoint_is_pinned(destination / relative, other_directories=(checkpoint_dir,))
    }
    for relative in obsolete:
        digests.pop(relative, None)
    staged, backups, promoted = {}, {}, []
    cleanup_backups = False
    try:
        for relative, source in files.items():
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            expected = file_digest(source)
            if not target.is_file() or file_digest(target) != expected:
                if target.suffix == ".ckpt":
                    assert_checkpoint_replaceable(target, other_directories=(checkpoint_dir,))
                temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".tmp")
                staged[relative] = temporary
                shutil.copy2(source, temporary)
                if file_digest(temporary) != expected:
                    raise OSError(f"Progress copy failed verification: {target}")
            digests[relative] = expected
        if previous_bytes is not None:
            backup = previous_path.with_name(previous_path.name + "." + uuid.uuid4().hex + ".tmp")
            backup.write_bytes(previous_bytes)
            backups["progress_manifest.json"] = backup
        for relative, temporary in staged.items():
            target = destination / relative
            if target.exists():
                backup = target.with_name(target.name + "." + uuid.uuid4().hex + ".tmp")
                os.replace(target, backup)
                backups[relative] = backup
            os.replace(temporary, target)
            promoted.append(relative)
        sets = dict(previous.get("checkpoint_sets", {}))
        sets[set_key] = {
            "best_checkpoint": best,
            "last_checkpoint": last,
            "current_checkpoint_files": sorted(current),
            "latest_completed_checkpoint": selected_relative,
        }
        if policy:
            sets[set_key].update(
                checkpoint_retention=policy,
                retained_best_checkpoints=sorted(retained_best),
                owned_checkpoint_digests=owned,
                obsolete_checkpoint_digests=obsolete,
            )
        payload = {
            "schema_version": 1,
            "source_run_dir": str(run_dir.resolve()),
            "checkpoint": selected_relative,
            "fold": fold,
            "artifact_digests": digests,
            "checkpoint_sets": sets,
        }
        atomic_json(previous_path, payload)
        cleanup_backups = True
    except BaseException as exc:
        try:
            for relative in reversed(promoted):
                (destination / relative).unlink(missing_ok=True)
            for relative, backup in reversed(list(backups.items())):
                os.replace(backup, destination / relative)
            if previous_bytes is None:
                previous_path.unlink(missing_ok=True)
            cleanup_backups = True
        except BaseException as rollback_error:
            print(
                f"Progress rollback could not finish; recovery backups remain in {destination}: {rollback_error}",
                flush=True,
            )
        if isinstance(exc, Exception):
            raise RuntimeError(f"Progress save failed; local checkpoint remains at {checkpoint_path}: {exc}") from exc
        raise
    finally:
        for path in (*staged.values(), *(backups.values() if cleanup_backups else ())):
            path.unlink(missing_ok=True)
    if policy:
        _prune_owned_checkpoints(
            destination / checkpoint_relative,
            {
                Path(relative).name: digest
                for relative, digest in obsolete.items()
                if Path(relative).parent.as_posix() == checkpoint_relative
            },
        )
    print(f"Saved verified checkpoint progress: {destination / selected_relative}", flush=True)
    return payload


def _prune_owned_checkpoints(checkpoint_dir, obsolete, *, other_directories=()):
    """Delete only named, unchanged files inside this one checkpoint directory."""
    checkpoint_dir = Path(checkpoint_dir).resolve()
    for name, expected in obsolete.items():
        if Path(name).name != name or not name.endswith(".ckpt"):
            continue
        path = checkpoint_dir / name
        if checkpoint_is_pinned(path, other_directories=other_directories):
            continue
        if path.is_symlink() or path.resolve().parent != checkpoint_dir:
            continue
        try:
            if path.is_file() and file_digest(path) == expected:
                path.unlink()
        except OSError as exc:
            print(f"Checkpoint saved; cleanup will retry for {path}: {exc}", flush=True)


class RunModelCheckpoint(ModelCheckpoint):
    """ModelCheckpoint with compatible state keys and optional durable copies."""

    def __init__(
        self,
        *args,
        run_dir=None,
        progress_save_dir=None,
        fold=None,
        preserve_resume_state=False,
        checkpoint_retention=None,
        **kwargs,
    ):
        self.run_dir = run_dir
        self.progress_save_dir = progress_save_dir
        self.fold = fold
        self.preserve_resume_state = preserve_resume_state
        if checkpoint_retention not in (None, "best", "all_best"):
            raise ValueError(f"Unsupported checkpoint retention: {checkpoint_retention}")
        if checkpoint_retention and (kwargs.get("save_top_k", 1) != 1 or not kwargs.get("monitor")):
            raise ValueError("Checkpoint retention requires one monitored validation best")
        self.checkpoint_retention = checkpoint_retention
        self._retained_best = []
        self._owned_checkpoint_digests = {}
        self._owned_checkpoint_files = set()
        self._retention_dirty = False
        super().__init__(*args, **kwargs)

    @property
    def state_key(self):
        return super().state_key.replace(type(self).__qualname__, "ModelCheckpoint", 1)

    def state_dict(self):
        state = super().state_dict()
        if self.checkpoint_retention:
            state.update(
                checkpoint_retention=self.checkpoint_retention,
                retained_best_checkpoints=list(self._retained_best),
                owned_checkpoint_files=sorted(self._owned_checkpoint_files),
                owned_checkpoint_digests=dict(self._owned_checkpoint_digests),
            )
        return state

    def load_state_dict(self, state_dict):
        self.checkpoint_retention = state_dict.get("checkpoint_retention")
        if self.checkpoint_retention not in (None, "best", "all_best"):
            raise ValueError("Saved checkpoint has an unsupported retention policy")
        self._retained_best = list(state_dict.get("retained_best_checkpoints", []))
        self._owned_checkpoint_files = set(state_dict.get("owned_checkpoint_files", []))
        self._owned_checkpoint_digests = dict(state_dict.get("owned_checkpoint_digests", {}))
        if self.preserve_resume_state and state_dict.get("dirpath") != self.dirpath:
            state_dict = deepcopy(state_dict)

            def relocated(path):
                if not path:
                    return path
                target = Path(self.dirpath) / str(path).replace("\\", "/").rsplit("/", 1)[-1]
                if not target.is_file():
                    raise FileNotFoundError(f"Full-state callback recovery requires saved checkpoint: {target}")
                return str(target)

            for field in ("best_model_path", "kth_best_model_path", "last_model_path"):
                state_dict[field] = relocated(state_dict.get(field, ""))
            state_dict["best_k_models"] = {
                relocated(path): score for path, score in state_dict.get("best_k_models", {}).items()
            }
            state_dict["dirpath"] = self.dirpath
        super().load_state_dict(state_dict)
        if self.checkpoint_retention:
            if self.checkpoint_retention == "all_best":
                selection_path = Path(self.dirpath).parent / "checkpoint_selection.json"
                selection = (
                    json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.is_file() else {}
                )
                if selection.get("checkpoint_retention") == "all_best":
                    for name in selection.get("retained_best_checkpoints", []):
                        if Path(name).name != name or not name.endswith(".ckpt"):
                            continue
                        path = Path(self.dirpath) / name
                        expected = selection.get("artifact_digests", {}).get(name)
                        if expected and path.is_file() and file_digest(path) == expected:
                            if name not in self._retained_best:
                                self._retained_best.append(name)
                            self._owned_checkpoint_files.add(name)
                            self._owned_checkpoint_digests[name] = expected
            for value in (self.best_model_path, self.last_model_path):
                path = Path(value) if value else None
                if (
                    path
                    and path.name in self._owned_checkpoint_files
                    and path.parent.resolve() == Path(self.dirpath).resolve()
                    and path.is_file()
                ):
                    self._owned_checkpoint_digests[path.name] = file_digest(path)
        if self.preserve_resume_state:
            self._write_local_selection()

    def check_monitor_top_k(self, trainer, current=None):
        if self.checkpoint_retention and current is not None and not math.isfinite(float(current)):
            return False
        return super().check_monitor_top_k(trainer, current)

    def _remove_checkpoint(self, trainer, filepath):
        if checkpoint_is_pinned(filepath, other_directories=self._pin_directories()):
            return
        if not self.checkpoint_retention:
            return super()._remove_checkpoint(trainer, filepath)

    def _pin_directories(self):
        if not self.progress_save_dir:
            return ()
        root = Path(self.progress_save_dir)
        if self.fold is not None:
            root /= f"fold_{self.fold}"
        return (root / "checkpoints",)

    def _write_local_selection(self, filepath=None):
        checkpoint_dir = Path(self.dirpath)

        def existing_name(value):
            if not value:
                return None
            path = Path(value)
            if path.parent.resolve() != checkpoint_dir.resolve() or not path.is_file():
                return None
            return path.name

        best = existing_name(self.best_model_path)
        last = existing_name(self.last_model_path)
        latest = existing_name(filepath or self._last_checkpoint_saved)
        current = {name for name in (best, last, latest) if name}
        current.update(name for value in self.best_k_models if (name := existing_name(value)))
        if self.checkpoint_retention == "all_best":
            current.update(name for name in self._retained_best if existing_name(checkpoint_dir / name))
        if not current:
            return
        payload = {
            "schema_version": 1,
            "best_checkpoint": best,
            "last_checkpoint": last,
            "latest_completed_checkpoint": latest,
            "current_checkpoint_files": sorted(current),
            "artifact_digests": {name: file_digest(checkpoint_dir / name) for name in sorted(current)},
        }
        if self.checkpoint_retention:
            payload.update(
                checkpoint_retention=self.checkpoint_retention,
                retained_best_checkpoints=[name for name in self._retained_best if name in current],
                owned_checkpoint_digests=dict(self._owned_checkpoint_digests),
            )
        atomic_json(checkpoint_dir.parent / "checkpoint_selection.json", payload)
        return payload

    def _save_checkpoint(self, trainer, filepath):
        assert_checkpoint_replaceable(filepath, other_directories=self._pin_directories())
        if self.checkpoint_retention:
            name = Path(filepath).name
            self._owned_checkpoint_files.add(name)
            if filepath == self.best_model_path and name not in self._retained_best:
                if self.checkpoint_retention == "best":
                    self._retained_best = [name]
                else:
                    self._retained_best.append(name)
        super()._save_checkpoint(trainer, filepath)
        if self.checkpoint_retention:
            if trainer.is_global_zero:
                self._owned_checkpoint_digests[Path(filepath).name] = file_digest(filepath)
            self._retention_dirty = True
            return
        if trainer.is_global_zero:
            self._write_local_selection(filepath)
        if self.progress_save_dir and trainer.is_global_zero:
            for logger in trainer.loggers:
                logger.save()
            state = {
                "best_model_path": self.best_model_path,
                "last_model_path": self.last_model_path,
                "best_k_models": list(self.best_k_models),
            }
            save_progress_bundle(self.run_dir, filepath, self.progress_save_dir, self.fold, state)

    def _sync_retention(self, trainer):
        if not self.checkpoint_retention or not self._retention_dirty or not trainer.is_global_zero:
            return
        selection = self._write_local_selection()
        if not selection:
            return
        checkpoint_dir = Path(self.dirpath)
        if self.progress_save_dir:
            for logger in trainer.loggers:
                logger.save()
            state = {
                "best_model_path": self.best_model_path,
                "last_model_path": self.last_model_path,
                "best_k_models": list(self.best_k_models),
                "checkpoint_retention": self.checkpoint_retention,
                "retained_best_checkpoints": [
                    str(checkpoint_dir / name) for name in selection["retained_best_checkpoints"]
                ],
                "owned_checkpoint_digests": self._owned_checkpoint_digests,
            }
            save_progress_bundle(self.run_dir, self._last_checkpoint_saved, self.progress_save_dir, self.fold, state)
        obsolete = {
            name: digest
            for name, digest in self._owned_checkpoint_digests.items()
            if name not in selection["current_checkpoint_files"]
        }
        _prune_owned_checkpoints(checkpoint_dir, obsolete, other_directories=self._pin_directories())
        self._retention_dirty = False

    def on_train_start(self, trainer, pl_module):
        super().on_train_start(trainer, pl_module)
        if self.checkpoint_retention and trainer.is_global_zero:
            description = (
                "every new validation best"
                if self.checkpoint_retention == "all_best"
                else "best validation checkpoint only"
            )
            print(f"Checkpoint retention: {description}; latest recovery checkpoint kept separately.", flush=True)
        if self.preserve_resume_state and trainer.is_global_zero:
            self._write_local_selection()

    def on_train_end(self, trainer, pl_module):
        super().on_train_end(trainer, pl_module)
        self._sync_retention(trainer)
        if trainer.is_global_zero:
            self._write_local_selection()

    def on_validation_end(self, trainer, pl_module):
        super().on_validation_end(trainer, pl_module)
        if (
            not self._should_save_on_train_epoch_end(trainer)
            and (self.progress_save_dir or self.checkpoint_retention)
            and self.save_last
            and not trainer.sanity_checking
            and trainer.global_step > 0
            and self._last_global_step_saved != trainer.global_step
        ):
            self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))
        self._sync_retention(trainer)

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)
        if (
            self._should_save_on_train_epoch_end(trainer)
            and (self.progress_save_dir or self.checkpoint_retention)
            and self.save_last
            and not trainer.sanity_checking
            and trainer.global_step > 0
            and self._last_global_step_saved != trainer.global_step
        ):
            self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))
        self._sync_retention(trainer)


def checkpoint_callback(args, *, fold=None, **kwargs):
    """Return RunModelCheckpoint when scoped recovery/retention is enabled, else ModelCheckpoint."""
    progress = getattr(args, "progress_save_dir", "")
    preserve = getattr(args, "_preserve_resume_callbacks", False)
    policy = getattr(args, "checkpoint_retention", None)
    if not progress and not preserve and not policy:
        return ModelCheckpoint(**kwargs)
    if progress or policy:
        kwargs["save_last"] = True
    return RunModelCheckpoint(
        run_dir=result_dir(args),
        progress_save_dir=progress,
        fold=fold,
        preserve_resume_state=preserve,
        checkpoint_retention=policy,
        **kwargs,
    )
