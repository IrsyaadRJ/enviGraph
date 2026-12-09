"""
EnviFormer a transformer based method for the prediction of biodegradation products and pathways
Copyright (C) 2024  Liam Brydon
Contact at: lbry121@aucklanduni.ac.nz

Modified 2025-2026 by the enviGraph authors (University of Auckland) for
package integration, cross-platform Java gateway lifecycle management,
and config-driven CLI execution.

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as
published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""
from __future__ import annotations

from argparse import ArgumentParser, Namespace
import gc
import json
import math
import os
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
import torch
import torch.serialization

torch.serialization.add_safe_globals([Namespace])

from envigraph.models.base import BaseModel
from envigraph.models.enviformer import EnviFormerModel
from envigraph.utils.artifacts import (
    guard_output_dir,
    is_initialization_snapshot,
    is_scoped_run,
    prepare_pretraining_run,
    preserve_bundle_sidecars,
    result_dir,
    validate_fresh_pretraining_artifacts,
    write_run_identity,
)
from envigraph.utils.cleanup import (
    default_envirule_jar_path,
    setup_cleanup_handlers,
    start_java_gateway,
    stop_java_gateway,
)
from envigraph.utils.format_data import get_dataset
from envigraph.utils.model_identity import canonical_model_name, is_enviformer_model
from envigraph.utils.training_callbacks import EpochTimerCallback
from envigraph.utils.training_run_state import (
    checkpoint_callback,
    write_pretraining_evaluation,
    write_training_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def build_trainer(
    args: Namespace, config: dict, monitor_value: str = "val_seq_acc", fold: int | None = None
) -> pl.Trainer:
    """Build a PyTorch Lightning Trainer for enviFormer pretraining or fine-tuning."""
    version = args.data_name + "_" + args.preprocessor
    if fold is not None:
        version = f"{version}_fold_{fold}"
    save_dir = result_dir(args)
    fold_dir = Path(
        getattr(args, "_resume_fold_dir", "")
        or (
            save_dir / f"fold_{fold}"
            if fold is not None and getattr(args, "output_dir", "")
            else save_dir.with_name(f"{save_dir.name}_fold_{fold}")
            if fold is not None
            else save_dir
        )
    )
    logger = (
        TensorBoardLogger(str(fold_dir), name="", version="")
        if is_scoped_run(args)
        else TensorBoardLogger("results/", name=args.model_name, version=version)
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    patience = getattr(args, "patience", 10)
    monitor_value = getattr(args, "monitor_metric", monitor_value)
    monitor_mode = "max" if "acc" in monitor_value else "min"
    early_stopping = EarlyStopping(
        monitor=monitor_value, mode=monitor_mode, patience=patience, check_on_train_epoch_end=False
    )
    ckpt_dir = str(fold_dir / "checkpoints")
    ckpt_filename = "best-{epoch:03d}-{step:06d}"
    if fold is not None:
        ckpt_filename = f"fold_{fold}-" + ckpt_filename
    checkpoint_cb = checkpoint_callback(
        args,
        fold=fold,
        dirpath=ckpt_dir,
        filename=ckpt_filename,
        monitor=monitor_value,
        mode=monitor_mode,
        save_top_k=1,
        save_last=False,
        verbose=True,
    )
    callbacks = [lr_monitor, checkpoint_cb, early_stopping, EpochTimerCallback()]
    acc_grad_batch = max(1, int(args.batch_size / config["batch_size"]))
    print(
        f"Training batch size: {args.batch_size} samples per device; "
        f"gradient accumulation: {acc_grad_batch} step(s)"
    )

    precision = "16-mixed" if torch.cuda.is_available() else "32"
    return pl.Trainer(
        accelerator="auto",
        logger=logger,
        strategy="auto",
        devices=args.gpus,
        callbacks=callbacks,
        default_root_dir=str(save_dir),
        max_epochs=4 if args.debug else args.epochs,
        gradient_clip_val=1.0,
        accumulate_grad_batches=acc_grad_batch,
        log_every_n_steps=10,
        num_sanity_val_steps=2 if args.debug else 0,
        deterministic="warn",
        precision=precision,
    )


def setup_model(args: Namespace, config_override: dict | None = None) -> tuple[type[BaseModel], dict]:
    base_model_name = canonical_model_name(getattr(args, "base_model_name", "") or args.model_name)
    if not is_enviformer_model(base_model_name):
        raise ValueError(f"Unsupported sequence model class '{base_model_name}'")

    if config_override is not None:
        return EnviFormerModel, dict(config_override)

    model_config = getattr(args, "model_config", "")
    candidates = []
    if model_config:
        candidates.append(Path(model_config))
        candidates.append(REPO_ROOT / model_config)
        if not os.path.dirname(model_config):
            candidates.append(Path("configs/enviformer") / model_config)
            candidates.append(REPO_ROOT / "configs" / "enviformer" / model_config)
    else:
        candidates.extend(
            [
                Path("configs/enviformer/model.json"),
                REPO_ROOT / "configs" / "enviformer" / "model.json",
                Path(f"config/{args.model_name}_model.json"),
            ]
        )

    config_path = next((p for p in candidates if p.is_file()), None)
    if config_path is None:
        raise FileNotFoundError(
            f"Could not find a config file for {args.model_name}. Checked: {', '.join(map(str, candidates))}"
        )

    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    print(f"Loaded model config from: {config_path}")
    displayed_defaults = dict(config)
    reference_batch_size = displayed_defaults.pop("batch_size", None)
    print(f"Model architecture and optimizer defaults: {displayed_defaults}")
    print(f"Model reference batch size: {reference_batch_size} (used to calculate gradient accumulation)")
    return EnviFormerModel, config


def find_latest_ckpt(filename: str) -> int:
    """Extract epoch number from checkpoint filename for sorting."""
    try:
        epoch = filename.split("=")[1].split("-")[0]
        return int(epoch)
    except (IndexError, ValueError):
        return 0


def get_checkpoint_path(args: Namespace) -> tuple[str | None, str]:
    """Determine the checkpoint path based on resume settings."""
    if getattr(args, "initialize_from", ""):
        return None, "Using initialized weights with fresh optimizer and scheduler state"

    if getattr(args, "resume_from", ""):
        if os.path.exists(args.resume_from):
            return args.resume_from, f"Using explicit checkpoint: {args.resume_from}"
        print(f"WARNING: Specified checkpoint not found: {args.resume_from}")
        return None, "Checkpoint not found, starting fresh"

    if hasattr(args, "resume") and not args.resume:
        return None, "Resume disabled, starting fresh"

    ckpt_dir = str(result_dir(args) / "checkpoints")
    if os.path.exists(ckpt_dir):
        ckpt_files = [
            f for f in os.listdir(ckpt_dir) if f.endswith(".ckpt") and not is_initialization_snapshot(f)
        ]
        if ckpt_files:
            latest_ckpt = max(ckpt_files, key=find_latest_ckpt)
            ckpt_path = os.path.join(ckpt_dir, latest_ckpt)
            return ckpt_path, f"Found checkpoint: {ckpt_path}"

    return None, "No checkpoint found, starting fresh"


def initialize_from_checkpoint(model: BaseModel, checkpoint_path: str) -> None:
    """Load model weights without restoring optimizer, scheduler, or callback state."""
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Initialization checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint does not contain a state_dict: {checkpoint_path}")

    model.load_state_dict(state_dict, strict=True)
    print(f"Initialized model weights from: {checkpoint_path}")
    print("Optimizer, scheduler, epoch, and callback state will start fresh.")


def apply_learning_rate_override(args: Namespace, config: dict, checkpoint_path=None) -> None:
    """Apply an explicit schedule scale without changing a full-state resume."""
    value = getattr(args, "lr", None)
    if value is None:
        return
    if not math.isfinite(value) or value <= 0:
        raise ValueError("--lr must be a finite positive learning-rate scale")
    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        saved_config = checkpoint.get("hyper_parameters", {}).get("config", {})
        saved_lr = saved_config.get("lr")
        if saved_lr is None:
            raise ValueError("Cannot validate --lr for resume: the checkpoint has no saved learning-rate scale")
        if value != saved_lr:
            raise ValueError(
                f"Full-state resume must preserve the checkpoint learning-rate scale ({saved_lr}); "
                "keep that value or use --initialize-from for weights-only initialization in a separate run."
            )
    print(f"Learning-rate scale override: {config['lr']} -> {value}")
    config["lr"] = value


def run_pretraining(args: Namespace):
    if getattr(args, "train_only", False) and getattr(args, "test_only", False):
        raise ValueError("--train-only and --test-only are mutually exclusive")
    if getattr(args, "test_only", False):
        from envigraph.utils.pretraining_eval import evaluate_saved_pretraining

        model_name = getattr(args, "base_model_name", "") or args.model_name
        if not is_enviformer_model(model_name):
            raise ValueError(f"Unsupported sequence model: {model_name}")
        return evaluate_saved_pretraining(args, EnviFormerModel)
    if getattr(args, "checkpoint", ""):
        raise ValueError("--checkpoint selects held-out test weights; use it with --test-only")

    print(
        f"Debug: {args.debug}\nModel: {args.model_name}\nDataset: {args.data_name}\nPreprocessor: {args.preprocessor}"
    )
    print("Setting up")
    pl.seed_everything(2)
    torch.set_float32_matmul_precision("high")

    if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        print("Flash Attention / Memory-Efficient Attention enabled")

    source = prepare_pretraining_run(args) if is_scoped_run(args) else None
    model_class, config = setup_model(args, config_override=source.config) if source else setup_model(args)
    ckpt_path, resume_info = get_checkpoint_path(args)
    if source:
        ckpt_path, resume_info = str(source.checkpoint_path), "Restoring the selected complete training state"
    apply_learning_rate_override(args, config, checkpoint_path=ckpt_path)

    settings_source = "saved checkpoint" if source else "run configuration"
    print(
        f"Effective pretraining settings ({settings_source}): "
        f"loader batch size={args.batch_size} samples per device, "
        f"LR scale={config['lr']}, epochs={args.epochs}, patience={args.patience}"
    )
    if is_scoped_run(args):
        guard_output_dir(args, source=source, operation="resume" if source else "pretrain", config=config)

    data, tokenizer = get_dataset(args, tokenizer_override=source.tokenizer) if source else get_dataset(args)
    if is_scoped_run(args) and not source:
        validate_fresh_pretraining_artifacts(args, tokenizer)
    model = model_class(config, vocab=tokenizer, p_args=args)

    initialize_from = getattr(args, "initialize_from", "")
    if initialize_from:
        if getattr(args, "resume_from", ""):
            raise ValueError("--initialize-from and --resume-from are mutually exclusive.")
        initialize_from_checkpoint(model, initialize_from)

    if getattr(args, "compile", False) and hasattr(torch, "compile"):
        print("Compiling model with torch.compile()...")
        model = torch.compile(model, mode="default")

    trainer = build_trainer(args, config)
    train_loader, val_loader, test_loader = model.encode_data(data)
    print(
        f"Actual DataLoader batch sizes: train={train_loader.batch_size}, "
        f"validation={val_loader.batch_size}, test={test_loader.batch_size}"
    )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    save_dir = str(result_dir(args))
    os.makedirs(save_dir, exist_ok=True)
    preserve_bundle_sidecars(args, source, config, tokenizer, resuming=bool(source))
    write_training_config(args, config, "pretraining", trainer=trainer)
    if is_scoped_run(args):
        write_run_identity(args, source=source, operation="resume" if source else "pretrain", config=config)

    print("\n" + "=" * 50)
    print("=== Resume Training Status ===")
    print(f"Resume enabled: {getattr(args, 'resume', True)}")
    print(f"Resume from: {getattr(args, 'resume_from', 'auto-detect')}")
    print(f"Status: {resume_info}")
    if ckpt_path:
        print(f"Checkpoint: {ckpt_path}")
    print("=" * 50 + "\n")

    print("Beginning training")
    trainer.fit(model, train_loader, val_loader, ckpt_path=ckpt_path, weights_only=False)

    if getattr(args, "train_only", False):
        print(f"Pretraining complete. Checkpoints and training artifacts saved to: {result_dir(args)}", flush=True)
        print("Held-out evaluation is a separate step; run --test-only when ready.", flush=True)
        return

    print("Evaluating on test set")
    trainer.test(model, test_loader, ckpt_path=trainer.checkpoint_callback.best_model_path, weights_only=False)
    write_pretraining_evaluation(args, trainer.checkpoint_callback.best_model_path, trainer=trainer)


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Pretrain enviFormer sequence-to-sequence baseline.")
    parser.add_argument("--config", type=str, default="", help="Optional JSON run configuration file")
    parser.add_argument(
        "--model_name",
        "--model-name",
        dest="model_name",
        type=str,
        default="EnviFormerModel",
        help="Model identifier (EnviFormerModel)",
    )
    parser.add_argument("--base-model-name", type=str, default="")
    parser.add_argument("--model-config", type=str, default="")
    parser.add_argument("--preprocessor", type=str, default="envipath")
    parser.add_argument(
        "--data_name",
        "--data-name",
        dest="data_name",
        type=str,
        default="merged_xenobiotics_v1_depth1__qc_final",
    )
    parser.add_argument("--data-file", default="")
    parser.add_argument("--data-sha256", default="")
    parser.add_argument("--tokenizer", type=str, default="regex")
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--min-len", type=int, default=0)
    parser.add_argument("--test-mapping", action="store_true")
    parser.add_argument("--score-all", action="store_true")
    parser.add_argument("--augment-count", type=int, default=-1)
    parser.add_argument("--debug", action="store_true", default=False)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weights-dataset", type=str, default="")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--monitor-metric", type=str, default="val_seq_acc")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--resume-from", type=str, default="")
    parser.add_argument("--initialize-from", type=str, default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--source-run-dir", default="")
    parser.add_argument("--progress-save-dir", default="")
    parser.add_argument("--checkpoint-retention", choices=["best", "all_best"], default=None)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--train-only", action="store_true")
    stage.add_argument("--test-only", action="store_true")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--jar-path", type=str, default=str(default_envirule_jar_path()))
    return parser


def _parse_with_config(parser: ArgumentParser, argv: list[str] | None) -> Namespace:
    prelim = ArgumentParser(add_help=False)
    prelim.add_argument("--config", type=str, default="")
    known, _ = prelim.parse_known_args(argv)
    if known.config:
        cfg_path = Path(known.config)
        if not cfg_path.is_file():
            cfg_path = REPO_ROOT / known.config
        with cfg_path.open(encoding="utf-8") as stream:
            raw = json.load(stream)
        valid_dests = {action.dest for action in parser._actions}
        overrides = {k: v for k, v in raw.items() if not k.startswith("_") and k in valid_dests}
        parser.set_defaults(**overrides)
    return parser.parse_args(argv)


def main(argv: list[str] | Namespace | None = None):
    if isinstance(argv, Namespace):
        return run_pretraining(argv)

    parser = build_parser()
    args = _parse_with_config(parser, argv)
    setup_cleanup_handlers()

    proc = None
    if args.preprocessor == "envipath":
        proc = start_java_gateway(args.jar_path)

    try:
        return run_pretraining(args)
    finally:
        stop_java_gateway(proc)


if __name__ == "__main__":
    main()
