"""
Pretraining script for enviGraph (directed graph-to-sequence model).

Usage:
    envigraph-pretrain --data_name merged_xenobiotics_v1_depth1__qc_final --preprocessor envipath
    envigraph-pretrain --config configs/envigraph/pretrain_synthetic.json
"""
from __future__ import annotations

from argparse import ArgumentParser, Namespace
import gc
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import warnings

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
import torch
import torch.serialization

# PyTorch 2.6+ compat: allow argparse.Namespace in checkpoints
torch.serialization.add_safe_globals([Namespace])

warnings.filterwarnings("ignore", message=".*nll_loss2d_forward_out_cuda_template.*")
warnings.filterwarnings("ignore", message=".*Memory Efficient attention.*")

from envigraph.models.envigraph import EnviGraphModel
from envigraph.utils.artifacts import (
    guard_output_dir,
    is_initialization_snapshot,
    resolve_bundle,
    restore_source_preprocessing,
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
from envigraph.utils.model_identity import canonical_model_name, is_envigraph_model
from envigraph.utils.training_callbacks import EpochTimerCallback
from envigraph.utils.training_run_state import (
    checkpoint_callback,
    restore_training_settings,
    write_pretraining_evaluation,
    write_training_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(model_name: str = "enviGraph", model_config: str = "") -> dict:
    """Load enviGraph model architecture/optimizer configuration from JSON."""
    candidates = []
    if model_config:
        candidates.append(Path(model_config))
        candidates.append(REPO_ROOT / model_config)
    else:
        candidates.extend(
            [
                Path("configs/envigraph/model.json"),
                REPO_ROOT / "configs" / "envigraph" / "model.json",
                Path(f"config/{model_name}_model.json"),
            ]
        )
    for path in candidates:
        if path.is_file():
            with path.open(encoding="utf-8") as stream:
                config = json.load(stream)
            print(f"Loaded config from {path}")
            return config
    raise FileNotFoundError(
        f"Could not find model config file. Checked: {', '.join(str(p) for p in candidates)}"
    )


def build_trainer(
    args: Namespace,
    config: dict,
    monitor_value: str = "val_seq_acc",
    num_train_batches: int | None = None,
) -> pl.Trainer:
    """Build PyTorch Lightning Trainer supporting epoch-based and step-based pretraining."""
    save_dir = result_dir(args)
    ckpt_dir = str(save_dir / "checkpoints")

    logger = TensorBoardLogger(str(save_dir.resolve()), name="", version="")
    lr_monitor = LearningRateMonitor(logging_interval="step")

    max_steps = config.get("max_steps", None)
    use_step_based = max_steps is not None and max_steps > 0

    if use_step_based:
        if num_train_batches and num_train_batches > 0:
            accumulation = getattr(args, "accumulation_count", None) or config.get("accumulation_count", 1)
            calculated_epochs = math.ceil(max_steps * accumulation / num_train_batches) + 5
            print(
                f"Step-based training: {max_steps} steps over ~{calculated_epochs} epochs "
                f"({num_train_batches} batches/epoch)"
            )
            max_epochs_val = 10 if args.debug else calculated_epochs
        else:
            print(f"Step-based training: max_steps={max_steps} (epochs not calculated)")
            max_epochs_val = 10 if args.debug else 1000000

        val_check_interval = 50 if args.debug else config.get("val_check_interval", 500)
        monitor_mode = "max" if "acc" in monitor_value else "min"
        best_checkpoint_cb = checkpoint_callback(
            args,
            dirpath=ckpt_dir,
            filename="best-step-{step:06d}-{val_seq_acc:.4f}",
            monitor=monitor_value,
            mode=monitor_mode,
            save_top_k=1,
            save_last=True,
            verbose=True,
        )
        patience_steps = getattr(args, "patience_intervals", None) or config.get("patience_intervals", 20)
        early_stopping = EarlyStopping(
            monitor=monitor_value,
            mode=monitor_mode,
            patience=patience_steps,
            check_on_train_epoch_end=False,
            verbose=True,
        )
        callbacks = [lr_monitor, best_checkpoint_cb, early_stopping, EpochTimerCallback()]
        check_val_every_n_epoch = None
    else:
        print(f"Epoch-based training: max_epochs={args.epochs}")
        max_epochs_val = 10 if args.debug else args.epochs
        patience = getattr(args, "patience", 10)
        print(f"EarlyStopping initialized with patience={patience}")

        monitor_mode = "max" if "acc" in monitor_value else "min"
        early_stopping = EarlyStopping(
            monitor=monitor_value,
            mode=monitor_mode,
            patience=patience,
            check_on_train_epoch_end=False,
        )
        checkpoint_cb = checkpoint_callback(
            args,
            dirpath=ckpt_dir,
            filename="best-{epoch:03d}-{step:06d}",
            monitor=monitor_value,
            mode=monitor_mode,
            save_top_k=1,
            save_last=False,
            verbose=True,
        )
        callbacks = [lr_monitor, checkpoint_cb, early_stopping, EpochTimerCallback()]
        val_check_interval = None
        check_val_every_n_epoch = 1

    batch_type = config.get("batch_type", "samples")
    if batch_type == "tokens":
        acc_grad_batch = getattr(args, "accumulation_count", None) or config.get("accumulation_count", 4)
    elif getattr(args, "accumulation_count", 0) > 0:
        acc_grad_batch = args.accumulation_count
    else:
        acc_grad_batch = max(1, int(args.batch_size / config.get("batch_size", 64)))

    precision = "16-mixed" if torch.cuda.is_available() else "32"

    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        print("Enabling TensorFloat-32 (TF32) for faster training on Ampere+ GPUs")
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    return pl.Trainer(
        accelerator="auto",
        logger=logger,
        devices=args.gpus,
        callbacks=callbacks,
        default_root_dir=str(save_dir),
        max_epochs=max_epochs_val,
        max_steps=max_steps if use_step_based else -1,
        val_check_interval=val_check_interval,
        check_val_every_n_epoch=check_val_every_n_epoch,
        gradient_clip_val=1.0,
        accumulate_grad_batches=acc_grad_batch,
        log_every_n_steps=config.get("log_every_n_steps", 50),
        num_sanity_val_steps=2,
        deterministic="warn",
        precision=precision,
    )


def find_latest_ckpt(filename: str) -> float:
    """Extract epoch/step number from checkpoint filename."""
    if filename == "last.ckpt":
        return float("inf")
    try:
        if filename.startswith("step-"):
            return int(filename.replace("step-", "").replace(".ckpt", ""))
        if "epoch=" in filename:
            return int(filename.split("epoch=")[1].split("-")[0])
        numbers = re.findall(r"\d+", filename)
        if numbers:
            return max(int(n) for n in numbers)
    except (IndexError, ValueError):
        pass
    return 0


def get_checkpoint_path(args: Namespace) -> tuple[str | None, str]:
    """Determine checkpoint path for resuming training."""
    if getattr(args, "resume_from", ""):
        if os.path.exists(args.resume_from):
            return args.resume_from, f"Using explicit checkpoint: {args.resume_from}"
        raise FileNotFoundError(f"Specified checkpoint not found: {args.resume_from}")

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


def resolve_pretraining_source(args: Namespace):
    """Resolve resume intent before dataset caches or saved sidecars are written."""
    source_path = getattr(args, "source_run_dir", "")
    checkpoint_path = getattr(args, "resume_from", "")
    resume = getattr(args, "resume", True)
    test_only = getattr(args, "test_only", False)
    if not resume and not test_only:
        if source_path or checkpoint_path:
            raise ValueError("--no-resume cannot be combined with a resume source")
        return None
    explicit = bool(source_path or checkpoint_path)
    if not explicit:
        checkpoint_path, _ = get_checkpoint_path(args)
        if not checkpoint_path:
            if test_only:
                raise FileNotFoundError("--test-only requires an existing checkpoint")
            return None
    bundle = resolve_bundle(
        args.model_name,
        args.data_name,
        args.preprocessor,
        source_path=source_path or None,
        checkpoint_path=checkpoint_path or None,
        policy="best" if test_only else "last",
        search_aliases=False,
        require_splits=True,
    )
    if not test_only:
        if getattr(args, "output_dir", "") and result_dir(args).resolve() != bundle.run_dir.resolve():
            raise ValueError("A full-state resume must keep the source run directory as its output")
        args.output_dir = str(bundle.run_dir)
    return bundle


def restore_resume_batching(args: Namespace, source) -> None:
    """Full-state continuation keeps the saved microbatch and accumulation protocol."""
    saved = source.checkpoint.get("hyper_parameters", {}).get("p_args", {})
    saved = saved if isinstance(saved, dict) else vars(saved)
    for key in ("batch_size", "batch_type", "accumulation_count"):
        value = saved.get(key, source.config.get(key))
        if value is not None:
            if getattr(args, key, None) != value:
                print(
                    f"Resume preserves saved {key}={value}; requested/default value was {getattr(args, key, None)}"
                )
            setattr(args, key, value)


def apply_learning_rate_override(args: Namespace, config: dict, *, resuming: bool = False) -> None:
    """Apply an explicit schedule scale; full-state resume keeps its saved scale."""
    value = getattr(args, "lr", None)
    if value is None:
        return
    if not math.isfinite(value) or value <= 0:
        raise ValueError("--lr must be a finite positive learning-rate scale")
    if resuming and value != config["lr"]:
        raise ValueError("Full-state resume must preserve the checkpoint learning-rate scale")
    print(f"Learning-rate scale override: {config['lr']} -> {value}")
    config["lr"] = value


def run_pretraining(args: Namespace):
    if getattr(args, "train_only", False) and getattr(args, "test_only", False):
        raise ValueError("--train-only and --test-only are mutually exclusive")
    if getattr(args, "test_only", False):
        from envigraph.utils.pretraining_eval import evaluate_saved_pretraining

        return evaluate_saved_pretraining(args, EnviGraphModel, graph=True)
    if getattr(args, "checkpoint", ""):
        raise ValueError("--checkpoint selects held-out test weights; use it with --test-only")

    print("=" * 60)
    print(f"{args.model_name} Pretraining")
    print("=" * 60)
    print(f"Model: {args.model_name}")
    print(f"Dataset: {args.data_name}")
    print(f"Preprocessor: {args.preprocessor}")
    print(f"Debug: {args.debug}")
    print("=" * 60 + "\n")

    pl.seed_everything(2)
    torch.set_float32_matmul_precision("high")

    if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        print("Flash Attention / Memory-Efficient Attention enabled")

    source = resolve_pretraining_source(args)
    if source and getattr(args, "progress_save_dir", "") and not args.test_only:
        restore_training_settings(args, source)
    if source:
        restore_source_preprocessing(args, source)
        if not args.test_only:
            restore_resume_batching(args, source)
        args._validated_pretraining_split = str(source.run_dir / "split.json")

    config = (
        dict(source.config)
        if source
        else load_config(args.model_name, getattr(args, "model_config", ""))
    )
    apply_learning_rate_override(args, config, resuming=source is not None and not args.test_only)
    operation = "evaluate" if args.test_only else ("resume" if source else "pretrain")
    guard_output_dir(args, source=source, operation=operation)
    ckpt_path = str(source.checkpoint_path) if source else None
    print(f"Source: {source.run_dir if source else '(fresh initialization)'}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Destination: {result_dir(args)}")

    if getattr(args, "max_steps", -1) > 0:
        config["max_steps"] = args.max_steps
        config["val_check_interval"] = getattr(args, "val_check_interval", 2000)
        config["save_interval"] = getattr(args, "save_interval", 5000)

    if not source and hasattr(args, "batch_type"):
        config["batch_type"] = args.batch_type
    if not source and hasattr(args, "batch_size"):
        config["batch_size"] = args.batch_size

    for key in ("decoder_rel_pos_buckets", "decoder_rel_pos_type"):
        value = getattr(args, key, None)
        if value is not None:
            if source and value != config.get(key, 0 if key.endswith("buckets") else "emb_only"):
                raise ValueError(f"Requested {key}={value} conflicts with the resume checkpoint")
            config[key] = value

    print(f"Config: {config}")
    guard_output_dir(args, source=source, operation=operation, config=config)

    if source and result_dir(args).resolve() != source.run_dir.resolve():
        split_source = source.run_dir / "split.json"
        split_destination = result_dir(args) / "split.json"
        if split_destination.exists() and json.loads(split_destination.read_text(encoding="utf-8")) != json.loads(
            split_source.read_text(encoding="utf-8")
        ):
            raise ValueError(f"Destination has a different saved split: {split_destination}")
        if not split_destination.exists():
            split_destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(split_source, split_destination)

    data, tokenizer = get_dataset(args, tokenizer_override=source.tokenizer if source else None)
    if not source:
        validate_fresh_pretraining_artifacts(args, tokenizer)
    print(f"Loaded {len(data)} reactions")

    if args.debug:
        import random

        random.seed(42)
        debug_size = max(100, len(data) // 10)
        data = random.sample(data, min(debug_size, len(data)))
        print(f"Debug mode: using {len(data)} samples (10% or min 100)")

    model = EnviGraphModel(config, vocab=tokenizer, p_args=args)

    if getattr(args, "compile", False) and hasattr(torch, "compile"):
        print("Compiling model with torch.compile()...")
        model = torch.compile(model, mode="default")
        print("Model compiled successfully")

    print("\nEncoding data...")
    train_loader, val_loader, test_loader = model.encode_data(data)
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, Test batches: {len(test_loader)}")

    max_steps = config.get("max_steps", 0)
    use_step_based = max_steps > 0
    if config.get("val_check_interval") and isinstance(config.get("val_check_interval"), int):
        num_train_batches = len(train_loader)
        if not use_step_based and num_train_batches > 0 and config["val_check_interval"] > num_train_batches:
            print(
                f"Adjusting val_check_interval from {config['val_check_interval']} "
                f"to {num_train_batches} (batches per epoch)"
            )
            config["val_check_interval"] = num_train_batches

    trainer = build_trainer(args, config, monitor_value=args.monitor_metric, num_train_batches=len(train_loader))

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    save_dir = str(result_dir(args))
    os.makedirs(save_dir, exist_ok=True)

    if not source or result_dir(args).resolve() != source.run_dir.resolve():
        with open(os.path.join(save_dir, "tokens.json"), "w", encoding="utf-8") as f:
            json.dump(tokenizer, f, indent=4)
        with open(os.path.join(save_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4)
    write_training_config(args, config, "pretraining", trainer=trainer)
    write_run_identity(args, source=source, operation=operation, config=config)

    resume_info = f"Selected checkpoint: {ckpt_path}" if ckpt_path else "Fresh initialization"
    print(f"\n{'=' * 50}")
    print("=== Resume Training Status ===")
    print(f"Resume enabled: {getattr(args, 'resume', True)}")
    print(f"Status: {resume_info}")
    if ckpt_path:
        print(f"Checkpoint: {ckpt_path}")
    print(f"{'=' * 50}\n")

    if not args.test_only:
        print("Beginning training...")
        restore_kwargs = (
            {"weights_only": False} if "weights_only" in inspect.signature(trainer.fit).parameters else {}
        )
        trainer.fit(model, train_loader, val_loader, ckpt_path=ckpt_path, **restore_kwargs)

        if getattr(args, "train_only", False):
            print(f"Pretraining complete. Checkpoints and training artifacts saved to: {result_dir(args)}", flush=True)
            print("Held-out evaluation is a separate step; run --test-only when ready.", flush=True)
            return

        test_ckpt_path = None
        for callback in trainer.callbacks:
            if isinstance(callback, ModelCheckpoint):
                if hasattr(callback, "monitor") and callback.monitor and callback.best_model_path:
                    test_ckpt_path = callback.best_model_path
                    break
        if not test_ckpt_path:
            test_ckpt_path = trainer.checkpoint_callback.best_model_path
        if not test_ckpt_path and hasattr(trainer.checkpoint_callback, "last_model_path"):
            test_ckpt_path = trainer.checkpoint_callback.last_model_path
        if not test_ckpt_path:
            print("WARNING: No checkpoint found for testing! Using current model weights.")
    else:
        print("Skipping training (--test-only provided)")
        test_ckpt_path = ckpt_path

    print("\nEvaluating on test set...")
    if test_ckpt_path:
        model = EnviGraphModel.load_from_checkpoint(
            test_ckpt_path,
            config=config,
            vocab=(model.char_to_i, model.i_to_char),
            p_args=args,
            weights_only=False,
        )
    trainer.test(model, test_loader)
    write_pretraining_evaluation(args, test_ckpt_path, trainer=trainer)
    print(f"\nTraining/Testing complete. Results saved to: {save_dir}")


def build_parser(default_model_name: str = "enviGraph") -> ArgumentParser:
    parser = ArgumentParser(description="Pretrain enviGraph directed graph-to-sequence model.")
    parser.add_argument("--config", type=str, default="", help="Optional JSON run configuration file")
    parser.add_argument(
        "--model_name",
        "--model-name",
        dest="model_name",
        type=str,
        default=default_model_name,
        help="Model ID: enviGraph (or historical aliases enviGraphFormer / Graph2SMILESOriginal)",
    )
    parser.add_argument(
        "--preprocessor",
        type=str,
        default="envipath",
        help="SMILES standardization: envipath or rdkit",
    )
    parser.add_argument(
        "--data_name",
        "--data-name",
        dest="data_name",
        type=str,
        default="merged_xenobiotics_v1_depth1__qc_final",
        help="Dataset identifier (e.g. merged_xenobiotics_v1_depth1__qc_final, uspto_50k, uspto_mit, uspto_stereo)",
    )
    parser.add_argument("--data-file", default="", help="Read this exact reaction payload; bypass dataset path lookup")
    parser.add_argument("--data-sha256", default="", help="Expected SHA-256 of the explicitly selected payload")
    parser.add_argument("--model-config", default="", help="Explicit fresh model architecture/optimizer JSON")
    parser.add_argument("--tokenizer", type=str, default="regex", help="Tokenizer type: regex")
    parser.add_argument("--max-len", type=int, default=256, help="Maximum encoded sequence length")
    parser.add_argument("--min-len", type=int, default=0, help="Minimum encoded sequence length")
    parser.add_argument("--debug", action="store_true", default=False, help="Enable debug mode")
    parser.add_argument("--gpus", type=int, default=1, help="Number of GPUs")
    parser.add_argument("--epochs", type=int, default=200, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Target batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning-rate schedule scale")
    parser.add_argument("--batch-type", type=str, default="samples", help="Batching strategy: samples or tokens")
    parser.add_argument("--accumulation-count", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--monitor-metric", type=str, default="val_seq_acc", help="Metric for early stopping")
    parser.add_argument("--test-mapping", action="store_true", help="Remove atom mapping before accuracy")
    parser.add_argument("--score-all", action="store_true", help="Group same reactants together")
    parser.add_argument("--augment-count", type=int, default=-1, help="SMILES augmentation count (-1 disables)")

    parser.add_argument("--resume", action="store_true", default=True, help="Enable checkpoint resume")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Disable checkpoint resume")
    parser.add_argument("--resume-from", type=str, default="", help="Path to specific checkpoint")

    parser.add_argument("--max-steps", type=int, default=-1, help="Max training steps (-1 for epoch-based)")
    parser.add_argument("--val-check-interval", type=int, default=500, help="Validate every N steps")
    parser.add_argument("--save-interval", type=int, default=10000, help="Save checkpoint every N steps")
    parser.add_argument("--patience-intervals", type=int, default=None, help="Early stopping patience in intervals")
    parser.add_argument("--log-every-n-steps", type=int, default=10, help="Log metrics every N steps")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile() for faster training")

    parser.add_argument(
        "--decoder-rel-pos-buckets",
        type=int,
        default=None,
        help="Max relative position for decoder (4=canonical TransformerDecoderXL, 0=legacy absolute)",
    )
    parser.add_argument(
        "--decoder-rel-pos-type",
        type=str,
        default=None,
        choices=["emb_only", "enc_only"],
        help="Decoder relative PE type: emb_only or enc_only",
    )

    parser.add_argument("--source-run-dir", default="", help="Explicit source run directory")
    parser.add_argument("--output-dir", default="", help="Explicit destination run directory")
    parser.add_argument("--progress-save-dir", default="", help="Copy verified recovery bundles after checkpoints")
    parser.add_argument(
        "--checkpoint-retention",
        choices=["best", "all_best"],
        default=None,
        help="Checkpoint retention policy",
    )
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--train-only", action="store_true", help="Train and save checkpoints without held-out test")
    stage.add_argument("--test-only", action="store_true", help="Evaluate saved checkpoint on saved held-out split")
    parser.add_argument("--checkpoint", default="", help="Exact checkpoint for --test-only")
    parser.add_argument("--top-k", type=int, default=None, help="Beam count for held-out test evaluation")
    parser.add_argument(
        "--jar-path",
        type=str,
        default=str(default_envirule_jar_path()),
        help="Path to envirule-2.6.0-jar-with-dependencies.jar (used when --preprocessor envipath)",
    )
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
    if not is_envigraph_model(args.model_name):
        raise ValueError(f"Unsupported graph model: {args.model_name}")
    if args.model_name not in {"Graph2SMILESOriginal", "enviGraphFormer"}:
        args.model_name = canonical_model_name(args.model_name)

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
