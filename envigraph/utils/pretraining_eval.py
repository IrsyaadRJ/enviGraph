"""Run held-out pretraining evaluation from a complete saved bundle, without fitting."""

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil

from envigraph.utils.artifacts import (
    atomic_json,
    file_digest,
    guard_output_dir,
    resolve_envi_bundle,
    resolve_run_dir,
    restore_source_preprocessing,
    result_dir,
)
from envigraph.utils.training_run_state import write_pretraining_evaluation


def _best_checkpoint(run_dir: str | Path) -> Path:
    """Honor recorded validation selection; never silently substitute last weights."""
    run_dir = Path(run_dir)
    selection = run_dir / "checkpoint_selection.json"
    workflow = run_dir / "workflow_checkpoint.json"
    progress = run_dir / "progress_manifest.json"
    for path in (selection, workflow, progress):
        if not path.is_file():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if path == progress:
            name = record.get("checkpoint_sets", {}).get("pretraining", {}).get("best_checkpoint")
            target = run_dir / name if name else None
            expected = record.get("artifact_digests", {}).get(name)
        else:
            name = record.get("best_checkpoint")
            target = run_dir / "checkpoints" / name if name else None
            expected = record.get("sha256") if path == workflow else record.get("artifact_digests", {}).get(name)
        if target is None:
            continue
        if (
            target.resolve().parent != (run_dir / "checkpoints").resolve()
            or not target.is_file()
            or not expected
            or file_digest(target) != expected
        ):
            raise ValueError(f"Saved best-checkpoint selection is missing or changed: {path}")
        return target
    candidates = [
        path for path in (run_dir / "checkpoints").glob("*.ckpt") if re.match(r"best(?:-|\.)", path.name)
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"Cannot identify one best checkpoint in {run_dir}; supply --checkpoint with exact saved weights"
        )
    return candidates[0]


def prepare_test_bundle(args):
    """Validate checkpoint, tokenizer, architecture and the exact saved test membership."""
    if getattr(args, "initialize_from", ""):
        raise ValueError("--test-only cannot use --initialize-from; select --checkpoint or --source-run-dir")
    explicit = getattr(args, "checkpoint", "") or getattr(args, "resume_from", "")
    if (
        getattr(args, "checkpoint", "")
        and getattr(args, "resume_from", "")
        and Path(args.checkpoint).resolve() != Path(args.resume_from).resolve()
    ):
        raise ValueError("--checkpoint and --resume-from select different weights")
    source_path = getattr(args, "source_run_dir", "")
    if source_path and Path(source_path).is_file():
        if explicit and Path(explicit).resolve() != Path(source_path).resolve():
            raise ValueError("--source-run-dir and --checkpoint select different weights")
        explicit = source_path
    run = resolve_run_dir(
        args.model_name,
        args.data_name,
        args.preprocessor,
        source_path=source_path or explicit or result_dir(args),
        search_aliases=False,
    )
    selected = Path(explicit) if explicit else _best_checkpoint(run)
    source = resolve_envi_bundle(
        args.model_name,
        args.data_name,
        args.preprocessor,
        source_path=run,
        checkpoint_path=selected,
        require_splits=True,
        search_aliases=False,
    )
    split_path = source.run_dir / "split.json"
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    if (
        not isinstance(splits, dict)
        or any(not isinstance(splits.get(key), list) for key in ("train", "val", "test"))
        or not splits["test"]
    ):
        raise ValueError(
            f"Saved pretraining split must contain train/val/test lists and a nonempty test set: {split_path}"
        )
    if any(not isinstance(row, str) or ">>" not in row for row in splits["test"]):
        raise ValueError(f"Invalid held-out reaction in saved split: {split_path}")
    training_config = source.run_dir / "run_training_config.json"
    if training_config.is_file():
        expected = json.loads(training_config.read_text(encoding="utf-8")).get("split_sha256")
        if expected and expected != file_digest(split_path):
            raise ValueError(f"Saved split differs from its training configuration: {split_path}")
    if not getattr(args, "output_dir", ""):
        args.output_dir = str(source.run_dir)
    restore_source_preprocessing(args, source)
    args._validated_pretraining_split = str(split_path)
    guard_output_dir(args, source=source, operation="evaluate", config=source.config)
    for name in ("config.json", "tokens.json", "split.json"):
        target = result_dir(args) / name
        original = source.run_dir / name
        if (
            target.is_file()
            and target.resolve() != original.resolve()
            and json.loads(target.read_text(encoding="utf-8")) != json.loads(original.read_text(encoding="utf-8"))
        ):
            raise ValueError(f"Held-out destination has different saved metadata: {target}")
    return source, splits["test"]


def build_heldout_loader(args, source, model, heldout, *, graph: bool = False):
    """Encode only saved held-out reactions, with training-time sequence limits."""
    import torch

    print(f"Encoding saved held-out split: {len(heldout):,} reactions", flush=True)
    if graph:
        from envigraph.utils.graph_features import encode_g2s_reactions

        encoded = encode_g2s_reactions(heldout, source.tokenizer[0], args, cache_path=None)
        return model._create_loader_from_encoded(encoded, shuffle=False), len(encoded)
    from torch.utils.data import DataLoader

    from envigraph.utils.format_data import encode_reactions, get_workers

    encoded = encode_reactions(heldout, source.tokenizer[0], args)
    loader = DataLoader(
        encoded,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=get_workers(args.debug),
        persistent_workers=False,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, len(encoded)


def build_heldout_trainer(args):
    """Use a logger path for model exports without rewriting historical training logs."""
    import pytorch_lightning as pl
    from pytorch_lightning.loggers.logger import Logger
    import torch

    class HeldoutLogger(Logger):
        @property
        def name(self):
            return "heldout"

        @property
        def version(self):
            return ""

        @property
        def log_dir(self):
            return str(result_dir(args).resolve())

        def log_hyperparams(self, params):
            pass

        def log_metrics(self, metrics, step=None):
            pass

    return pl.Trainer(
        accelerator="auto",
        devices=args.gpus,
        logger=HeldoutLogger(),
        enable_checkpointing=False,
        deterministic="warn",
        precision="16-mixed" if torch.cuda.is_available() else "32",
        default_root_dir=str(result_dir(args)),
    )


def evaluate_saved_pretraining(args, model_class, *, graph: bool = False):
    """Evaluate selected saved weights; no optimizer restore, raw data lookup or fitting."""
    if not isinstance(args.batch_size, int) or isinstance(args.batch_size, bool) or args.batch_size < 1:
        raise ValueError("Held-out batch size must be a positive integer")
    print("Loading saved pretraining checkpoint, tokenizer, and held-out split...", flush=True)
    source, heldout = prepare_test_bundle(args)
    beams = getattr(args, "top_k", None)
    if beams is None:
        beams = source.config.get("beam_size", 5) if graph else 8
    if not isinstance(beams, int) or isinstance(beams, bool) or beams < 1:
        raise ValueError("Held-out --top-k must be a positive integer")
    args.top_k = beams
    destination = result_dir(args)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokens.json", "split.json"):
        target = destination / name
        if not target.exists():
            shutil.copy2(source.run_dir / name, target)
    config = deepcopy(source.config)
    if graph:
        config["batch_size"] = args.batch_size
        config["batch_type"] = getattr(args, "batch_type", "samples")
        config["beam_size"] = beams
    record = {
        "schema_version": 2,
        "stage": "pretraining_heldout",
        "status": "running",
        "dataset_id": args.data_name,
        "checkpoint_path": str(source.checkpoint_path.resolve()),
        "checkpoint_sha256": file_digest(source.checkpoint_path),
        "split_sha256": file_digest(source.run_dir / "split.json"),
        "heldout_size": len(heldout),
        "batch_size": args.batch_size,
        "top_k": 3 if args.debug else beams,
        "batch_type": config.get("batch_type", "samples") if graph else "samples",
        "checkpoint_epoch": source.checkpoint.get("epoch"),
        "checkpoint_global_step": source.checkpoint.get("global_step"),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "weights_source": "checkpoint",
        "fallback": False,
    }
    print(f"Held-out evaluation checkpoint: {source.checkpoint_path}", flush=True)
    print(f"Using original saved test membership ({len(heldout):,} reactions); destination: {destination}", flush=True)
    prior_plots = {path.name: file_digest(path) for path in destination.glob("precision_recall*.png")}
    atomic_json(destination / "pretraining_evaluation.json", record)
    try:
        model = model_class(config=config, vocab=source.tokenizer, p_args=args)
        model.load_state_dict(source.checkpoint["state_dict"], strict=True)
        loader, encoded_size = build_heldout_loader(args, source, model, heldout, graph=graph)
        if not encoded_size:
            raise ValueError("The saved held-out split contains no encodable reactions")
        record["encoded_size"] = encoded_size
        print(
            f"Held-out generation: {encoded_size:,} encoded reactions, {len(loader):,} batches, "
            f"{record['top_k']} beams",
            flush=True,
        )
        trainer = build_heldout_trainer(args)
        trainer.test(model, loader)
        output = destination / "test_output.json"
        if not output.is_file():
            raise FileNotFoundError(f"Held-out evaluation did not produce its test metrics: {output}")
        if (
            file_digest(source.checkpoint_path) != record["checkpoint_sha256"]
            or file_digest(source.run_dir / "split.json") != record["split_sha256"]
        ):
            raise ValueError("Source checkpoint or held-out split changed during evaluation")
        plots = {
            path.name: file_digest(path)
            for path in destination.glob("precision_recall*.png")
            if path.name not in prior_plots or file_digest(path) != prior_plots[path.name]
        }
        if not plots:
            raise FileNotFoundError("Held-out evaluation did not produce a new precision-recall plot")
        saved = write_pretraining_evaluation(args, source.checkpoint_path, trainer=trainer)
        record = {
            **saved,
            **record,
            "status": "complete",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "test_output_sha256": file_digest(output),
            "artifact_digests": plots,
        }
        atomic_json(destination / "pretraining_evaluation.json", record)
    except BaseException as exc:
        record.update(status="failed", error=str(exc))
        atomic_json(destination / "pretraining_evaluation.json", record)
        raise
    print(f"Held-out evaluation complete. Metrics and plots saved to: {destination}", flush=True)
    return record
