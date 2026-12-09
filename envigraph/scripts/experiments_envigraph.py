"""
10-fold pathway-aware fine-tuning and evaluation script for enviGraph.

Usage:
    envigraph-eval bbd --config configs/envigraph/finetune.json --weights-dataset merged_xenobiotics_v1_depth1__qc_final --gpus 1
    envigraph-eval soil --mode eval-only --source-run-dir results/enviGraph/soil_envipath
    envigraph-eval soil --mode baseline --weights-dataset uspto_50k
"""
from __future__ import annotations

from argparse import ArgumentParser, Namespace
import gc
import inspect
import json
import os
from pathlib import Path
import random
import re
import shutil

from joblib import Parallel, delayed
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from sklearn.model_selection import train_test_split
import torch
import torch.serialization
from torch.utils.data import DataLoader
from tqdm import tqdm

torch.serialization.add_safe_globals([Namespace])

from envigraph.data.download_envipath import check_envipath_data
from envigraph.models.envigraph import EnviGraphModel
from envigraph.scripts.pretrain_envigraph import load_config, restore_resume_batching
from envigraph.utils.artifacts import (
    file_digest,
    guard_output_dir,
    resolve_bundle,
    resolve_run_dir,
    restore_source_preprocessing,
    result_dir,
    write_run_identity,
)
from envigraph.utils.cleanup import (
    default_envirule_jar_path,
    setup_cleanup_handlers,
    start_java_gateway,
    stop_java_gateway,
)
from envigraph.utils.eval_functions import predict_multigen, predict_singlegen
from envigraph.utils.evaluation_metrics import mean_fold_metrics
from envigraph.utils.format_data import (
    REACTION_FILE_DATASETS,
    canon_smirk,
    encode_mol,
    get_all_envipath_smirks,
    get_canon_func,
    get_raw_envipath,
    get_thresholds,
    get_workers,
    load_registered_tokenizer,
    pathways_split,
    plot_pr_curve,
    reaction_file_folds,
    remove_mapping,
    sort_recall_precision,
    standardise_pathways,
)
from envigraph.utils.graph_features import (
    G2SBatch,
    collate_graph_distances,
    collate_graph_features,
    get_graph_features_from_smi,
)
from envigraph.utils.model_identity import canonical_model_name, is_envigraph_model
from envigraph.utils.training_run_state import (
    checkpoint_callback,
    restore_training_settings,
    write_training_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_MODES = ["all", "finetune", "single-only", "multi-only", "eval-only", "baseline", "recalc-metrics"]


def build_trainer(args: Namespace, config: dict, fold: int | None = None) -> pl.Trainer:
    """Build PyTorch Lightning Trainer for fine-tuning."""
    save_dir = result_dir(args)
    fold_dir = Path(
        getattr(args, "_resume_fold_dir", "") or (save_dir / f"fold_{fold}" if fold is not None else save_dir)
    )
    version = os.path.relpath(fold_dir, "results")
    ckpt_dir = str(fold_dir / "checkpoints")

    logger = TensorBoardLogger("results/", name="", version=version)
    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    patience = getattr(args, "patience", 15)
    monitor_value = getattr(args, "monitor_metric", "val_seq_acc")
    monitor_mode = "max" if "acc" in monitor_value else "min"

    early_stopping = EarlyStopping(
        monitor=monitor_value,
        mode=monitor_mode,
        patience=patience,
        check_on_train_epoch_end=False,
    )

    ckpt_filename = (
        f"fold_{fold}-best-{{epoch:03d}}-{{step:06d}}" if fold is not None else "best-{epoch:03d}-{step:06d}"
    )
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

    callbacks = [lr_monitor, checkpoint_cb, early_stopping]
    acc_grad_batch = max(1, int(args.batch_size / config.get("batch_size", 64)))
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


def encode_reactions_g2s(
    smiles_list: list,
    char_to_i: dict,
    max_len: int,
    compute_distance: bool = True,
    args=None,
) -> list:
    """Encode reactions into G2SBatch-compatible format."""
    n_jobs = get_workers(args.debug if args else True)

    def encode_single(smirks):
        try:
            parts = smirks.split(">>")
            if len(parts) != 2:
                return {"error": f"Invalid SMIRKS format (got {len(parts)} parts)", "smirks": smirks}
            reactant = remove_mapping(parts[0])
            product = remove_mapping(parts[1])

            gf = get_graph_features_from_smi(reactant)
            if gf is None:
                return {"error": "RDKit failed to parse reactant SMILES", "smirks": smirks}

            product_tokens = encode_mol(product, char_to_i, args)
            if product_tokens is None:
                return {"error": "Failed to tokenize product SMILES", "smirks": smirks}

            src_tokens = encode_mol(reactant, char_to_i, args)
            if src_tokens is None:
                return {"error": "Failed to tokenize reactant SMILES", "smirks": smirks}

            (
                a_scope,
                _a_scope_len,
                b_scope,
                _b_scope_len,
                a_features,
                a_features_len,
                b_features,
                _b_features_len,
                a_graph,
                b_graph,
            ) = gf

            return {
                "graph_features": (a_scope, b_scope, a_features, b_features, a_graph, b_graph),
                "a_length": a_features_len,
                "product_tokens": product_tokens,
                "src_tokens": src_tokens,
            }
        except Exception as exc:
            return {"error": str(exc), "smirks": smirks}

    print(f"Encoding {len(smiles_list)} reactions...")
    results = Parallel(n_jobs=n_jobs)(
        delayed(encode_single)(smi) for smi in tqdm(smiles_list, desc="Encoding")
    )

    valid_results = []
    errors = []
    for r in results:
        if r is None:
            continue
        if isinstance(r, dict) and "error" in r:
            errors.append(r)
        else:
            valid_results.append(r)

    print(f"Successfully encoded: {len(valid_results)}/{len(smiles_list)}")
    if errors:
        print(f"Encoding errors: {len(errors)}")
        for err in errors[:3]:
            print(f"  - {err['smirks'][:60]}... -> {err['error']}")
    return valid_results


def create_g2s_loader(
    encoded_data: list,
    char_to_i: dict,
    batch_size: int,
    shuffle: bool,
    compute_distance: bool = True,
) -> DataLoader:
    """Create DataLoader yielding G2SBatch tuples."""
    if not encoded_data:
        raise ValueError(
            "Cannot create DataLoader: encoded_data is empty. "
            "All reactions failed to encode. Check SMILES format and graph feature extraction."
        )

    data_for_dataset = [
        (item["graph_features"], item["a_length"], item["product_tokens"], item["src_tokens"])
        for item in encoded_data
    ]

    def collate_fn(batch):
        graph_features_list = [item[0] for item in batch]
        a_lengths = [item[1] for item in batch]
        product_tokens = [item[2].clone().detach() for item in batch]
        src_tokens_list = [item[3].clone().detach() for item in batch]

        fnode, fmess, agraph, bgraph, atom_scope, bond_scope = collate_graph_features(
            graph_features_list, directed=True
        )
        tgt_token_ids = torch.nn.utils.rnn.pad_sequence(
            product_tokens, batch_first=True, padding_value=char_to_i["[nop]"]
        )
        tgt_lengths = torch.tensor([len(t) for t in product_tokens], dtype=torch.long)
        src_token_ids = torch.nn.utils.rnn.pad_sequence(
            src_tokens_list, batch_first=True, padding_value=char_to_i["[nop]"]
        )
        distances = collate_graph_distances(graph_features_list, a_lengths) if compute_distance else None

        g2s_batch = G2SBatch(
            fnode=fnode,
            fmess=fmess,
            agraph=agraph,
            bgraph=bgraph,
            atom_scope=atom_scope,
            bond_scope=bond_scope,
            tgt_token_ids=tgt_token_ids,
            tgt_lengths=tgt_lengths,
            distances=distances,
        )
        return g2s_batch, tgt_token_ids, src_token_ids

    class SimpleDataset:
        def __init__(self, data):
            self.data = data

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            return self.data[idx]

    return DataLoader(
        SimpleDataset(data_for_dataset),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )


def training_source(args: Namespace, fold: int = 0):
    """Distinguish a full-state fold resume from pretrained initialization."""
    resuming = bool(getattr(args, "resume", False) or getattr(args, "resume_from", ""))
    if resuming:
        source = resolve_bundle(
            args.model_name,
            args.data_name,
            args.preprocessor,
            source_path=getattr(args, "source_run_dir", "") or str(result_dir(args)),
            checkpoint_path=getattr(args, "resume_from", "") or None,
            fold=fold,
            policy="last",
            search_aliases=False,
            require_splits=True,
        )
        return source, True
    if getattr(args, "no_pretrained", False):
        return None, False
    return (
        resolve_bundle(
            args.model_name,
            args.weights_dataset,
            args.preprocessor,
            source_path=getattr(args, "pretrained_path", "") or None,
        ),
        False,
    )


def setup_finetune(args: Namespace, train_data: list, fold: int = 0):
    """Set up and fine-tune enviGraph for a single pathway fold."""
    print(f"\n{'=' * 60}")
    print(f"Setting up finetuning for fold {fold}")
    print(f"{'=' * 60}")

    pl.seed_everything(2)
    torch.set_float32_matmul_precision("high")

    if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    source, resuming = training_source(args, fold)
    if resuming and getattr(args, "progress_save_dir", ""):
        restore_training_settings(args, source)
    if source:
        restore_source_preprocessing(args, source)
        if resuming:
            restore_resume_batching(args, source)

    config = dict(source.config) if source else load_config(args.model_name, getattr(args, "model_config", ""))
    if source and not resuming:
        config["pretrained_step_offset"] = source.checkpoint.get("global_step", 0)
    elif not source:
        config["pretrained_step_offset"] = 0
    elif "pretrained_step_offset" not in config:
        raise ValueError("Exact fine-tuning resume requires a saved pretrained_step_offset in config")

    if getattr(args, "lr", None) is not None:
        if resuming and args.lr != config["lr"]:
            raise ValueError("Full-state resume must preserve the checkpoint learning-rate scale")
        config["lr"] = args.lr

    if not source:
        for key in ("decoder_rel_pos_buckets", "decoder_rel_pos_type"):
            value = getattr(args, key, None)
            if value is not None:
                config[key] = value

    tokenizer = source.tokenizer if source else list(load_registered_tokenizer(args.tokenizer))
    print(f"Source: {source.run_dir if source else '(scratch initialization)'}")
    print(f"Checkpoint: {source.checkpoint_path if source else None}")
    print(f"Destination: {result_dir(args)}")
    print(f"Decoder relative-position buckets: {config.get('decoder_rel_pos_buckets', 0)}")

    guard_output_dir(args, source=source, operation="resume" if resuming else "finetune", config=config, fold=fold)
    model = EnviGraphModel(config, vocab=tokenizer, p_args=args)
    if source:
        model.load_state_dict(source.checkpoint["state_dict"], strict=True)
        if not resuming:
            model.pretrained_step_offset = source.checkpoint.get("global_step", 0)
        else:
            args._resume_fold_dir = str(source.checkpoint_path.parent.parent)
    else:
        args._resume_fold_dir = ""

    training_split_path = result_dir(args) / f"fold_{fold}" / "training_split.json"
    if resuming and training_split_path.is_file():
        split = json.loads(training_split_path.read_text(encoding="utf-8"))
        train_split, val_split = split["train"], split["val"]
        if sorted(train_split + val_split) != sorted(train_data):
            raise ValueError("Saved training/validation split differs from the selected pathway fold")
    else:
        if resuming:
            raise FileNotFoundError(
                f"Exact fine-tuning resume requires {training_split_path}."
            )
        train_reactants = list({r.split(">>")[0] for r in train_data})
        train_r, val_r = train_test_split(train_reactants, train_size=0.9, random_state=1)
        train_r, val_r = set(train_r), set(val_r)
        train_split = [r for r in train_data if r.split(">>")[0] in train_r]
        val_split = [r for r in train_data if r.split(">>")[0] in val_r]
        training_split_path.parent.mkdir(parents=True, exist_ok=True)
        training_split_path.write_text(
            json.dumps({"train": train_split, "val": val_split}, indent=2), encoding="utf-8"
        )

    print(f"Train: {len(train_split)}, Val: {len(val_split)}")

    char_to_i = tokenizer[0]
    max_len = args.max_len + 20
    compute_distance = config.get("compute_graph_distance", True)

    train_encoded = encode_reactions_g2s(train_split, char_to_i, max_len, compute_distance, args)
    val_encoded = encode_reactions_g2s(val_split, char_to_i, max_len, compute_distance, args)

    batch_size = args.batch_size if hasattr(args, "batch_size") else config.get("batch_size", 64)
    print(f"Using batch size: {batch_size}")

    train_loader = create_g2s_loader(train_encoded, char_to_i, batch_size, shuffle=True, compute_distance=compute_distance)
    val_loader = create_g2s_loader(val_encoded, char_to_i, batch_size, shuffle=False, compute_distance=compute_distance)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    trainer = build_trainer(args, config, fold=fold)

    save_dir = result_dir(args)
    save_dir.mkdir(parents=True, exist_ok=True)
    if not resuming:
        (save_dir / "tokens.json").write_text(json.dumps(tokenizer, indent=4), encoding="utf-8")
        (save_dir / "config.json").write_text(json.dumps(config, indent=4), encoding="utf-8")
    write_training_config(args, config, "finetuning", fold=fold, trainer=trainer)
    write_run_identity(args, source=source, operation="resume" if resuming else "finetune", config=config)

    print("Beginning finetuning...")
    restore_kwargs = (
        {"weights_only": False} if "weights_only" in inspect.signature(trainer.fit).parameters else {}
    )
    trainer.fit(
        model,
        train_loader,
        val_loader,
        ckpt_path=str(source.checkpoint_path) if resuming else None,
        **restore_kwargs,
    )

    best_ckpt = trainer.checkpoint_callback.best_model_path
    if not best_ckpt and resuming:
        best_ckpt = str(source.checkpoint_path)
    model = EnviGraphModel.load_from_checkpoint(
        best_ckpt, config=config, vocab=tokenizer, p_args=args, weights_only=False, strict=True
    )
    return model, trainer, tokenizer, config


def load_finetuned_checkpoint(args: Namespace, fold: int):
    """Load one complete historical or current fine-tuned bundle strictly."""
    source = resolve_bundle(
        args.model_name,
        args.data_name,
        args.preprocessor,
        source_path=getattr(args, "source_run_dir", "") or None,
        fold=fold,
        require_splits=True,
    )
    config, tokenizer = source.config, source.tokenizer
    restore_source_preprocessing(args, source)
    print(f"Loading fine-tuned checkpoint: {source.checkpoint_path}")
    model = EnviGraphModel(config, vocab=tokenizer, p_args=args)
    model.load_state_dict(source.checkpoint["state_dict"], strict=True)
    return model, tokenizer


def load_pretrained_checkpoint(args: Namespace):
    """Load pretrained checkpoint/config/tokenizer together, including legacy namespaces."""
    source = resolve_bundle(
        args.model_name,
        args.weights_dataset,
        args.preprocessor,
        source_path=getattr(args, "pretrained_path", "") or getattr(args, "source_run_dir", "") or None,
    )
    print(f"Loading pretrained checkpoint: {source.checkpoint_path}")
    config, tokenizer = source.config, source.tokenizer
    restore_source_preprocessing(args, source)
    model = EnviGraphModel(config, vocab=tokenizer, p_args=args)
    model.load_state_dict(source.checkpoint["state_dict"], strict=True)
    return model, tokenizer


def mean_dicts(results: list) -> dict:
    return mean_fold_metrics(results)


def load_folds(path: str | Path) -> list:
    fold_paths = sorted(
        (p for p in os.listdir(path) if re.fullmatch(r"fold_\d+_splits\.json", p)),
        key=lambda p: int(p.split("_")[1]),
    )
    folds = []
    for p in fold_paths:
        with open(os.path.join(path, p), encoding="utf-8") as f:
            data = json.load(f)
            index = int(p.split("_")[1])
            while len(folds) <= index:
                folds.append(None)
            folds[index] = [data["train"], data["test"], data["test_reactions"]]
    return folds


def expected_fold_count(args: Namespace, flat_reaction_file: bool = False) -> int:
    return 1 if "leave" in args.data_name else 10


def should_regenerate_partial_folds(args: Namespace, folds: list, expected_count: int) -> bool:
    if not folds:
        return False
    requested_end = getattr(args, "end_fold", -1)
    if requested_end == -1:
        requested_end = expected_count - 1
    start = getattr(args, "start_fold", 0)
    return should_finetune(args.mode) and any(
        index >= len(folds) or folds[index] is None for index in range(start, requested_end + 1)
    )


def should_finetune(mode: str) -> bool:
    return mode in ["all", "finetune"]


def should_eval_single(mode: str, scope: str = "both") -> bool:
    return scope in {"single", "both"} and mode in ["all", "single-only", "eval-only", "baseline"]


def should_eval_multi(mode: str, scope: str = "both") -> bool:
    return scope in {"multi", "both"} and mode in ["all", "multi-only", "eval-only", "baseline"]


def needs_finetuned_checkpoint(mode: str) -> bool:
    return mode in ["single-only", "multi-only", "eval-only"]


def needs_pretrained_checkpoint(mode: str) -> bool:
    return mode == "baseline"


def should_load_existing_eval_results(mode: str) -> bool:
    return mode in ["single-only", "multi-only", "eval-only", "recalc-metrics"]


def prepare_experiment_context(args: Namespace):
    """Preflight the selected source and destination before data preprocessing."""
    resuming = bool(getattr(args, "resume", False) or getattr(args, "resume_from", ""))
    if getattr(args, "no_pretrained", False) and needs_pretrained_checkpoint(args.mode):
        raise ValueError("--no-pretrained cannot be used with baseline mode")
    if resuming and not should_finetune(args.mode):
        raise ValueError("--resume/--resume-from requires finetune or all mode")
    source = None
    split_source = None
    if resuming:
        explicit = (
            getattr(args, "source_run_dir", "") or getattr(args, "resume_from", "") or str(result_dir(args))
        )
        split_source = resolve_run_dir(
            args.model_name, args.data_name, args.preprocessor, source_path=explicit, search_aliases=False
        )
        if getattr(args, "output_dir", "") and result_dir(args).resolve() != split_source.resolve():
            raise ValueError("A full-state resume must keep the selected historical output directory")
        args.output_dir = str(split_source)
        args.source_run_dir = str(split_source)
        source, _ = training_source(args, getattr(args, "start_fold", 0))
        training_split = split_source / f"fold_{getattr(args, 'start_fold', 0)}" / "training_split.json"
        if not training_split.is_file():
            raise FileNotFoundError(f"Exact fine-tuning resume requires {training_split}.")
    elif needs_finetuned_checkpoint(args.mode) or args.mode == "recalc-metrics":
        explicit_source = getattr(args, "source_run_dir", "")
        exact_checkpoint = bool(explicit_source and Path(explicit_source).suffix == ".ckpt")
        if exact_checkpoint and (getattr(args, "end_fold", -1) != getattr(args, "start_fold", 0)):
            raise ValueError("An exact checkpoint requires --start-fold and --end-fold selecting its single fold")
        split_source = resolve_run_dir(
            args.model_name,
            args.data_name,
            args.preprocessor,
            source_path=getattr(args, "source_run_dir", "") or None,
        )
        args.source_run_dir = explicit_source if exact_checkpoint else str(split_source)
        if args.mode == "recalc-metrics" and not getattr(args, "output_dir", ""):
            args.output_dir = str(split_source)
        if needs_finetuned_checkpoint(args.mode):
            source = resolve_bundle(
                args.model_name,
                args.data_name,
                args.preprocessor,
                source_path=args.source_run_dir,
                fold=getattr(args, "start_fold", 0),
                require_splits=True,
            )
    elif should_finetune(args.mode):
        source, _ = training_source(args, getattr(args, "start_fold", 0))
        split_source = resolve_run_dir(
            args.model_name,
            args.data_name,
            args.preprocessor,
            source_path=getattr(args, "source_run_dir", "") or None,
            required=False,
        )
    elif needs_pretrained_checkpoint(args.mode):
        source = resolve_bundle(
            args.model_name,
            args.weights_dataset,
            args.preprocessor,
            source_path=getattr(args, "pretrained_path", "") or getattr(args, "source_run_dir", "") or None,
        )
        split_source = resolve_run_dir(args.model_name, args.data_name, args.preprocessor, required=False)

    operation = "resume" if resuming else ("finetune" if should_finetune(args.mode) else "evaluate")
    selected_config = (
        source.config
        if source
        else (load_config(args.model_name, getattr(args, "model_config", "")) if should_finetune(args.mode) else None)
    )
    if not source and selected_config is not None:
        for key in ("decoder_rel_pos_buckets", "decoder_rel_pos_type"):
            if getattr(args, key, None) is not None:
                selected_config[key] = getattr(args, key)
    guard_output_dir(
        args,
        source=source,
        operation=operation,
        config=selected_config,
        fold=getattr(args, "start_fold", 0) if should_finetune(args.mode) else None,
    )
    print(f"Source: {source.run_dir if source else split_source}")
    print(f"Checkpoint: {source.checkpoint_path if source else None}")
    print(f"Destination: {result_dir(args)}")
    return source, split_source, operation


def preserve_evaluation_bundle(args: Namespace, source, fold: int) -> None:
    destination = result_dir(args)
    guard_output_dir(args, source=source, operation="evaluate", config=source.config)
    record = {
        "source_run_dir": str(source.run_dir.resolve()),
        "checkpoint_path": str(source.checkpoint_path.resolve()),
        "checkpoint_sha256": file_digest(source.checkpoint_path),
        "recorded_model_name": source.source_model_name,
    }
    index_path = destination / "evaluation_sources.json"
    records = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else {}
    key = str(fold)
    if key in records and records[key]["checkpoint_sha256"] != record["checkpoint_sha256"]:
        raise ValueError(
            f"Evaluation fold {fold} already contains outputs from another checkpoint; select --output-dir"
        )
    payloads = {"config.json": source.config, "tokens.json": source.tokenizer}
    if destination.resolve() != source.run_dir.resolve():
        for filename, payload in payloads.items():
            path = destination / filename
            if path.exists() and json.loads(path.read_text(encoding="utf-8")) != json.loads(json.dumps(payload)):
                raise ValueError(f"Evaluation destination has different saved artifacts: {path}")
    destination.mkdir(parents=True, exist_ok=True)
    if destination.resolve() != source.run_dir.resolve():
        for filename, payload in payloads.items():
            path = destination / filename
            if not path.exists():
                path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    records[key] = record
    index_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    write_run_identity(args, source=source, operation="evaluate", config=source.config)


def run_experiment(args: Namespace):
    """Main experiment loop for enviGraph."""
    random.seed(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    source, split_source, operation = prepare_experiment_context(args)
    if source:
        restore_source_preprocessing(args, source)
    results_dir = str(result_dir(args))
    curve_dir = str(Path(results_dir).resolve())
    flat_reaction_file = args.data_name in REACTION_FILE_DATASETS

    if getattr(args, "no_pretrained", False):
        if needs_pretrained_checkpoint(args.mode):
            raise ValueError("--no-pretrained cannot be used with baseline mode; use all or finetune/eval-only.")
        print("No-pretraining baseline enabled: training from random initialization.")

    if flat_reaction_file:
        print("Flat reaction-file dataset detected; multi-generation pathway evaluation is unavailable.")
        if args.mode == "multi-only":
            raise ValueError("multi-only mode is unavailable for flat reaction-file datasets.")

    canon_func = get_canon_func(args) if args.mode != "recalc-metrics" else None
    co2 = {"O=C=O", "C(=O)=O"}

    multi_test_output = {}
    single_test_output = {}
    thresholds = get_thresholds(value_type=set)

    folds = []
    historical_folds = []
    if split_source and split_source.is_dir():
        folds = load_folds(split_source)
        if folds:
            print(f"Loaded {len(folds)} saved fold split(s).")
            expected = expected_fold_count(args, flat_reaction_file)
            if should_regenerate_partial_folds(args, folds, expected) and operation != "resume":
                print(
                    f"Saved fold splits are incomplete for this training run "
                    f"({len(folds)} found, {expected} expected). Regenerating folds."
                )
                historical_folds = folds
                folds = []

    if not folds and args.mode != "recalc-metrics":
        if needs_finetuned_checkpoint(args.mode):
            raise FileNotFoundError(f"No folds found in {results_dir}. Run --mode finetune first.")

        if not flat_reaction_file:
            print("No saved fold splits found; checking selected enviPath data before generating folds.", flush=True)
            check_envipath_data(args.data_name)

        if flat_reaction_file:
            folds = reaction_file_folds(args)
        elif "leave" in args.data_name:
            if "soil" in args.data_name:
                train = get_all_envipath_smirks(args, ["bbd", "sludge"])
                test = get_raw_envipath("soil")
            elif "bbd" in args.data_name:
                train = get_all_envipath_smirks(args, ["soil", "sludge"])
                test = get_raw_envipath("bbd")
            elif "sludge" in args.data_name:
                train = get_all_envipath_smirks(args, ["soil", "bbd"])
                test = get_raw_envipath("sludge")
            else:
                raise ValueError(f"Unknown dataset: {args.data_name}")

            test_pathways = standardise_pathways(test["pathways"], canon_func)
            test_reactions = [canon_smirk(r["smirks"], canon_func) for r in test["reactions"]]
            test_reactions = [r for r in test_reactions if r and r.split(">>")[-1] not in co2]
            folds = [[train, test_pathways, test_reactions]]
        else:
            folds = pathways_split(args)

    for index, previous in enumerate(historical_folds):
        if previous is not None and (index >= len(folds) or previous != folds[index]):
            raise ValueError(f"Regenerated folds differ from historical fold {index}; select only saved folds")
    os.makedirs(results_dir, exist_ok=True)

    for index, fold_data in enumerate(folds):
        if fold_data is None:
            continue
        path = Path(results_dir) / f"fold_{index}_splits.json"
        payload = {"train": fold_data[0], "test": fold_data[1], "test_reactions": fold_data[2]}
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != payload:
                raise ValueError(f"Destination already has different pathway folds: {path}")
        else:
            path.write_text(json.dumps(payload), encoding="utf-8")

    if args.mode == "recalc-metrics" and split_source and Path(results_dir).resolve() != split_source.resolve():
        for name in ("test_output_single.json", "test_output_multi.json"):
            original = split_source / name
            if original.is_file() and not (Path(results_dir) / name).exists():
                shutil.copy2(original, Path(results_dir) / name)

    if not should_finetune(args.mode):
        write_run_identity(args, source=source, operation=operation, config=source.config if source else None)

    single_path = f"{results_dir}/test_output_single.json"
    multi_path = f"{results_dir}/test_output_multi.json"
    load_existing_eval = should_load_existing_eval_results(args.mode)

    if os.path.exists(single_path) and load_existing_eval:
        with open(single_path, encoding="utf-8") as f:
            single_test_output = {int(k): v for k, v in json.load(f).items()}
        print(f"Loaded existing single-gen results: {len(single_test_output)} folds")

    if os.path.exists(multi_path) and load_existing_eval:
        with open(multi_path, encoding="utf-8") as f:
            multi_test_output = {int(k): v for k, v in json.load(f).items()}
        print(f"Loaded existing multi-gen results: {len(multi_test_output)} folds")

    if args.mode == "recalc-metrics":
        folds = []

    start_fold = getattr(args, "start_fold", 0)
    end_fold = getattr(args, "end_fold", -1)
    if end_fold == -1:
        end_fold = len(folds) - 1

    print(f"\n{'=' * 60}")
    print(f"{args.model_name} Experiments")
    print(f"{'=' * 60}")
    print(f"Mode: {args.mode}")
    print(f"Dataset: {args.data_name}")
    print(f"Folds: {len(folds)}")
    if folds:
        print(f"Selected fold range: {start_fold}-{end_fold}")
    print(f"{'=' * 60}\n")

    for fold_idx, fold_data in enumerate(folds):
        if fold_idx < start_fold or fold_idx > end_fold:
            continue
        if fold_data is None:
            raise FileNotFoundError(f"Missing saved pathway split for fold {fold_idx}")
        train_data, test_pathways, test_data = fold_data

        print(f"\n{'=' * 60}")
        print(f"Processing Fold {fold_idx}")
        print(f"{'=' * 60}")

        model = None

        if should_finetune(args.mode):
            print(f"\n[Fold {fold_idx}] Finetuning...")
            train_copy = train_data.copy()
            to_remove = set(test_data) & set(train_copy)
            train_copy = [r for r in train_copy if r not in to_remove]
            model, _trainer, _tokenizer, _config = setup_finetune(args, train_copy, fold_idx)
            model = model.to(device)
            print(f"[Fold {fold_idx}] Finetuning complete")

        if needs_finetuned_checkpoint(args.mode):
            print(f"\n[Fold {fold_idx}] Loading finetuned checkpoint...")
            eval_source = resolve_bundle(
                args.model_name,
                args.data_name,
                args.preprocessor,
                source_path=args.source_run_dir,
                fold=fold_idx,
                require_splits=True,
            )
            preserve_evaluation_bundle(args, eval_source, fold_idx)
            model, _tokenizer = load_finetuned_checkpoint(args, fold_idx)
            model = model.to(device)

        if needs_pretrained_checkpoint(args.mode):
            print(f"\n[Fold {fold_idx}] Loading pretrained checkpoint (baseline)...")
            preserve_evaluation_bundle(args, source, fold_idx)
            model, _tokenizer = load_pretrained_checkpoint(args)
            model = model.to(device)

        if should_eval_single(args.mode, getattr(args, "eval_scope", "both")):
            print(f"\n[Fold {fold_idx}] Single-gen evaluation...")
            single_test_output[fold_idx] = predict_singlegen(model, test_data, thresholds)
            with open(single_path, "w", encoding="utf-8") as f:
                json.dump(single_test_output, f, indent=4)

            recall, precision, auc_val = sort_recall_precision(
                single_test_output[fold_idx]["recall"], single_test_output[fold_idx]["precision"]
            )
            pr_data = [[recall, precision, f"{args.model_name} AUC: {auc_val:.3f}"]]
            plot_pr_curve([], [], 0, args.data_name, curve_dir, file_name=f"single_fold{fold_idx}", extra_pr=pr_data)
            print(f"[Fold {fold_idx}] Single-gen AUC: {auc_val:.3f}")

        if should_eval_multi(args.mode, getattr(args, "eval_scope", "both")):
            if flat_reaction_file or not test_pathways:
                print(f"\n[Fold {fold_idx}] Skipping multi-gen evaluation: no pathway metadata.")
            else:
                print(f"\n[Fold {fold_idx}] Multi-gen evaluation...")
                multi_test_output[fold_idx] = predict_multigen(
                    model,
                    test_pathways,
                    thresholds,
                    args,
                    max_depth=args.max_depth,
                    max_width=args.max_width,
                )
                with open(multi_path, "w", encoding="utf-8") as f:
                    json.dump(multi_test_output, f, indent=4)

                recall, precision, auc_val = sort_recall_precision(
                    multi_test_output[fold_idx]["recall"], multi_test_output[fold_idx]["precision"]
                )
                pr_data = [[recall, precision, f"{args.model_name} AUC: {auc_val:.3f}"]]
                plot_pr_curve([], [], 0, args.data_name, curve_dir, file_name=f"multi_fold{fold_idx}", extra_pr=pr_data)
                print(f"[Fold {fold_idx}] Multi-gen AUC: {auc_val:.3f}")

        if should_finetune(args.mode) and model is not None:
            model.reset_model()

    if args.mode == "finetune":
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"\nFinetuning complete. Checkpoints saved in: {results_dir}")
        return

    print(f"\n{'=' * 60}")
    print("Generating mean results...")
    print(f"{'=' * 60}")

    mean_single = {}
    mean_multi = {}

    if single_test_output:
        mean_single = mean_dicts(list(single_test_output.values()))
        if mean_single:
            recall, precision, auc_val = sort_recall_precision(mean_single["recall"], mean_single["precision"])
            pr_data = [[recall, precision, f"{args.model_name} AUC: {auc_val:.3f}"]]
            plot_pr_curve([], [], 0, args.data_name, curve_dir, file_name="single_mean", extra_pr=pr_data)
            print(f"Single-gen mean AUC: {auc_val:.3f}")

    if multi_test_output:
        mean_multi = mean_dicts(list(multi_test_output.values()))
        if mean_multi:
            recall, precision, auc_val = sort_recall_precision(mean_multi["recall"], mean_multi["precision"])
            pr_data = [[recall, precision, f"{args.model_name} AUC: {auc_val:.3f}"]]
            plot_pr_curve([], [], 0, args.data_name, curve_dir, file_name="multi_mean", extra_pr=pr_data)
            print(f"Multi-gen mean AUC: {auc_val:.3f}")

    with open(f"{results_dir}/mean_output.json", "w", encoding="utf-8") as f:
        json.dump({"single": mean_single, "multi": mean_multi}, f, indent=4)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"\nExperiment complete. Results: {results_dir}")


def build_parser(default_model_name: str = "enviGraph") -> ArgumentParser:
    parser = ArgumentParser(description="Fine-tune and evaluate enviGraph on enviPath pathway benchmarks.")
    parser.add_argument("data_name", type=str, help="Dataset: bbd, soil, sludge, leave_soil, etc.")
    parser.add_argument("--config", type=str, default="", help="Optional JSON experiment config file")
    parser.add_argument("--model-name", type=str, default=default_model_name)
    parser.add_argument("--model-config", type=str, default="", help="Optional model architecture JSON")
    parser.add_argument("--mode", type=str, default="all", choices=VALID_MODES)
    parser.add_argument("--tokenizer", type=str, default="regex")
    parser.add_argument("--preprocessor", type=str, default="envipath")
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--min-len", type=int, default=0)
    parser.add_argument("--debug", action="store_true", default=False)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--weights-dataset", type=str, default="merged_xenobiotics_v1_depth1__qc_final")
    parser.add_argument("--pretrained-path", type=str, default="")
    parser.add_argument("--no-pretrained", action="store_true", default=False)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--monitor-metric", type=str, default="val_seq_acc")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--start-fold", type=int, default=0)
    parser.add_argument("--end-fold", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-depth", type=int, default=7)
    parser.add_argument("--max-width", type=int, default=50)
    parser.add_argument("--multigen-eval-mode", choices=["legacy", "optimized"], default="legacy")
    parser.add_argument("--multi-beams", type=int, default=5)
    parser.add_argument("--test-mapping", action="store_true")
    parser.add_argument("--score-all", action="store_true")
    parser.add_argument("--augment-count", type=int, default=-1)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--decoder-rel-pos-buckets", type=int, default=None)
    parser.add_argument("--decoder-rel-pos-type", type=str, default=None, choices=["emb_only", "enc_only"])
    parser.add_argument("--source-run-dir", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--resume-from", default="")
    parser.add_argument("--eval-scope", choices=["single", "multi", "both"], default="both")
    parser.add_argument("--progress-save-dir", default="")
    parser.add_argument("--checkpoint-retention", choices=["best", "all_best"], default=None)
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
        valid_dests = {action.dest for action in parser._actions} - {"data_name"}
        overrides = {k: v for k, v in raw.items() if not k.startswith("_") and k in valid_dests}
        parser.set_defaults(**overrides)
    return parser.parse_args(argv)


def main(argv: list[str] | Namespace | None = None):
    if isinstance(argv, Namespace):
        return run_experiment(argv)

    parser = build_parser()
    args = _parse_with_config(parser, argv)
    if not is_envigraph_model(args.model_name):
        raise ValueError(f"Unsupported graph model: {args.model_name}")
    if args.model_name not in {"Graph2SMILESOriginal", "enviGraphFormer"}:
        args.model_name = canonical_model_name(args.model_name)

    setup_cleanup_handlers()

    proc = None
    if args.preprocessor == "envipath" and args.mode != "recalc-metrics":
        proc = start_java_gateway(args.jar_path)

    try:
        return run_experiment(args)
    finally:
        stop_java_gateway(proc)


if __name__ == "__main__":
    main()
