"""
EnviFormer a transformer based method for the prediction of biodegradation products and pathways
Copyright (C) 2024  Liam Brydon
Contact at: lbry121@aucklanduni.ac.nz

Modified 2025-2026 by the enviGraph authors (University of Auckland) for
package integration, cross-platform Java gateway management, strict bundle
resolution, and config-driven CLI execution.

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
import inspect
import json
import os
from pathlib import Path
import random
import re

import pytorch_lightning as pl
from sklearn.model_selection import train_test_split
import torch
import torch.serialization
from torch.utils.data import DataLoader

torch.serialization.add_safe_globals([Namespace])

from envigraph.data.download_envipath import check_envipath_data
from envigraph.scripts.pretrain_enviformer import (
    apply_learning_rate_override,
    build_trainer,
    setup_model,
)
from envigraph.utils.artifacts import (
    atomic_json,
    guard_output_dir,
    is_scoped_run,
    preserve_bundle_sidecars,
    preserve_evaluation_bundle,
    resolve_envi_bundle,
    resolve_training_split,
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
    encode_reactions,
    get_all_envipath_smirks,
    get_canon_func,
    get_raw_envipath,
    get_thresholds,
    get_workers,
    load_registered_tokenizer,
    pathways_split,
    plot_pr_curve,
    reaction_file_folds,
    sort_recall_precision,
    standardise_pathways,
)
from envigraph.utils.training_run_state import restore_training_settings, write_training_config

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_MODES = ["all", "finetune", "single-only", "multi-only", "eval-only", "baseline", "recalc-metrics"]


def training_source(args: Namespace, fold: int = 0):
    resuming = bool(getattr(args, "resume", False) or getattr(args, "resume_from", ""))
    if resuming:
        return (
            resolve_envi_bundle(
                args.model_name,
                args.data_name,
                args.preprocessor,
                source_path=getattr(args, "source_run_dir", "")
                or getattr(args, "resume_from", "")
                or str(result_dir(args)),
                checkpoint_path=getattr(args, "resume_from", "") or None,
                fold=fold,
                policy="last",
                require_splits=True,
            ),
            True,
        )
    if getattr(args, "no_pretrained", False):
        return None, False
    return (
        resolve_envi_bundle(
            args.model_name,
            args.weights_dataset,
            args.preprocessor,
            source_path=getattr(args, "pretrained_path", "") or None,
        ),
        False,
    )


def setup_train(args: Namespace, train_data: list, fold_count: int = 0):
    """Initialize from pretrained weights or continue a saved full training state."""
    pl.seed_everything(2)
    torch.set_float32_matmul_precision("high")
    source, resuming = training_source(args, fold_count)
    if source:
        restore_source_preprocessing(args, source)
        if resuming:
            restore_training_settings(args, source)
        model_class, config = setup_model(args, config_override=source.config)
    else:
        model_class, config = setup_model(args)
    apply_learning_rate_override(args, config, checkpoint_path=str(source.checkpoint_path) if resuming else None)
    tokenizer = source.tokenizer if source else list(load_registered_tokenizer(args.tokenizer))
    if is_scoped_run(args) or resuming:
        guard_output_dir(
            args, source=source, operation="resume" if resuming else "finetune", config=config, fold=fold_count
        )
    args._resume_fold_dir = str(source.checkpoint_path.parent.parent) if resuming else ""
    model = model_class(config, vocab=tokenizer, p_args=args)
    if source:
        model.load_state_dict(source.checkpoint["state_dict"], strict=True)

    split_path = result_dir(args) / f"fold_{fold_count}" / "training_split.json"
    if resuming:
        split_path = resolve_training_split(source, fold_count)
        split = json.loads(split_path.read_text(encoding="utf-8"))
        train, val = split["train"], split["val"]
        if sorted(train + val) != sorted(train_data):
            raise ValueError("Saved internal training split differs from the selected pathway fold")
        if {r.split(">>")[0] for r in train} & {r.split(">>")[0] for r in val}:
            raise ValueError("Saved training split leaks reactants across train/validation")
    else:
        reactants = list(dict.fromkeys(r.split(">>")[0] for r in train_data))
        train_r, val_r = train_test_split(reactants, train_size=0.9, shuffle=True, random_state=1)
        train_r, val_r = set(train_r), set(val_r)
        train = [r for r in train_data if r.split(">>")[0] in train_r]
        val = [r for r in train_data if r.split(">>")[0] in val_r]
        atomic_json(split_path, {"train": train, "val": val})

    train_encoded = encode_reactions(train, tokenizer[0], args)
    val_encoded = encode_reactions(val, tokenizer[0], args)
    loader_settings = dict(
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=get_workers(args.debug),
        persistent_workers=False,
        pin_memory=torch.cuda.is_available(),
    )
    train_loader, val_loader = DataLoader(train_encoded, **loader_settings), DataLoader(val_encoded, **loader_settings)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    trainer = build_trainer(args, config, monitor_value=args.monitor_metric, fold=fold_count)
    preserve_bundle_sidecars(args, source, config, tokenizer, resuming=resuming)
    write_training_config(args, config, "finetuning", fold=fold_count, trainer=trainer)
    if is_scoped_run(args):
        write_run_identity(args, source=source, operation="resume" if resuming else "finetune", config=config)
    if getattr(args, "compile", False) and hasattr(torch, "compile"):
        model = torch.compile(model, mode="default")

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
    best_path = trainer.checkpoint_callback.best_model_path or (str(source.checkpoint_path) if resuming else "")
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model, trainer, tokenizer, config


def save_finetuned_checkpoint(trainer, model, config, tokenizer, args, fold_count):
    best_ckpt_path = trainer.checkpoint_callback.best_model_path
    best_score = trainer.checkpoint_callback.best_model_score
    print(f"\n[Fold {fold_count}] Best checkpoint saved by PyTorch Lightning:")
    print(f"  Path: {best_ckpt_path}")
    if best_score is not None:
        metric_name = getattr(args, "monitor_metric", "val_seq_acc")
        print(f"  Best {metric_name}: {best_score:.4f}")


def load_finetuned_checkpoint(args: Namespace, fold_count: int):
    source = resolve_envi_bundle(
        args.model_name,
        args.data_name,
        args.preprocessor,
        source_path=getattr(args, "source_run_dir", "") or str(result_dir(args)),
        fold=fold_count,
        require_splits=True,
    )
    restore_source_preprocessing(args, source)
    model_class, config = setup_model(args, config_override=source.config)
    model = model_class(config, vocab=source.tokenizer, p_args=args)
    model.load_state_dict(source.checkpoint["state_dict"], strict=True)
    if is_scoped_run(args):
        preserve_evaluation_bundle(args, source, fold_count)
    return model, source.tokenizer


def load_pretrained_checkpoint(args: Namespace):
    source = resolve_envi_bundle(
        args.model_name,
        args.weights_dataset,
        args.preprocessor,
        source_path=getattr(args, "pretrained_path", "") or getattr(args, "source_run_dir", "") or None,
    )
    restore_source_preprocessing(args, source)
    model_class, config = setup_model(args, config_override=source.config)
    model = model_class(config, vocab=source.tokenizer, p_args=args)
    model.load_state_dict(source.checkpoint["state_dict"], strict=True)
    return model, source.tokenizer


def mean_dicts(results: list[dict]) -> dict:
    return mean_fold_metrics(results)


def load_folds(path):
    fold_paths = sorted(Path(path).glob("fold_*_splits.json"))
    folds = []
    for p in fold_paths:
        match = re.fullmatch(r"fold_(\d+)_splits\.json", p.name)
        if not match:
            continue
        index = int(match[1])
        while len(folds) <= index:
            folds.append(None)
        with p.open(encoding="utf-8") as f_file:
            data = json.load(f_file)
            folds[index] = [data["train"], data["test"], data["test_reactions"]]
    return folds


def expected_fold_count(args: Namespace, flat_reaction_file: bool = False) -> int:
    return 1 if "leave" in args.data_name else 10


def should_regenerate_partial_folds(args: Namespace, folds: list, expected_count: int) -> bool:
    if not folds or (len(folds) >= expected_count and all(fold is not None for fold in folds)):
        return False
    requested_end = getattr(args, "end_fold", -1)
    if requested_end == -1:
        requested_end = expected_count - 1
    return should_finetune(args.mode) and any(
        i >= len(folds) or folds[i] is None for i in range(getattr(args, "start_fold", 0), requested_end + 1)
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


def recalculate_mean_metrics(args: Namespace) -> None:
    """Recalculate mean metrics and regenerate PR curve PNGs from existing fold results."""
    results_directory = str(result_dir(args))
    curve_directory = str(Path(results_directory).resolve())

    print(f"\n{'=' * 60}")
    print("Recalculating mean metrics")
    print(f"Results directory: {results_directory}")
    print(f"{'=' * 60}\n")

    single_results_path = f"{results_directory}/test_output_single.json"
    multi_results_path = f"{results_directory}/test_output_multi.json"

    single_test_output = {}
    multi_test_output = {}

    if os.path.exists(single_results_path):
        with open(single_results_path, encoding="utf-8") as f:
            single_test_output = {int(k): v for k, v in json.load(f).items()}
        print(f"Loaded single-gen results: {len(single_test_output)} folds")
    else:
        print(f"Warning: No single-gen results found at {single_results_path}")

    if os.path.exists(multi_results_path):
        with open(multi_results_path, encoding="utf-8") as f:
            multi_test_output = {int(k): v for k, v in json.load(f).items()}
        print(f"Loaded multi-gen results: {len(multi_test_output)} folds")
    else:
        print(f"Warning: No multi-gen results found at {multi_results_path}")

    for fold_idx, results in single_test_output.items():
        single_recall, single_precision, single_area = sort_recall_precision(
            results["recall"], results["precision"]
        )
        single_pr = [[single_recall, single_precision, f"{args.model_name} AUC: {single_area:.3f}"]]
        plot_pr_curve([], [], 0, args.data_name, curve_directory, file_name=f"single_fold{fold_idx}", extra_pr=single_pr)
        print(f"  Fold {fold_idx} single-gen AUC: {single_area:.3f}")

    for fold_idx, results in multi_test_output.items():
        multi_recall, multi_precision, multi_area = sort_recall_precision(results["recall"], results["precision"])
        multi_pr = [[multi_recall, multi_precision, f"{args.model_name} AUC: {multi_area:.3f}"]]
        plot_pr_curve([], [], 0, args.data_name, curve_directory, extra_pr=multi_pr, file_name=f"multi_fold{fold_idx}")
        print(f"  Fold {fold_idx} multi-gen AUC: {multi_area:.3f}")

    mean_single = {}
    mean_multi = {}

    if single_test_output:
        mean_single = mean_dicts(list(single_test_output.values()))
        if mean_single:
            single_sorted_recall, single_sorted_precision, single_area = sort_recall_precision(
                mean_single["recall"], mean_single["precision"]
            )
            single_pr = [[single_sorted_recall, single_sorted_precision, f"{args.model_name} AUC: {single_area:.3f}"]]
            plot_pr_curve([], [], 0, args.data_name, curve_directory, file_name="single_mean", extra_pr=single_pr)
            print(f"Single-gen mean AUC: {single_area:.3f}")

    if multi_test_output:
        mean_multi = mean_dicts(list(multi_test_output.values()))
        if mean_multi:
            multi_sorted_recall, multi_sorted_precision, multi_area = sort_recall_precision(
                mean_multi["recall"], mean_multi["precision"]
            )
            multi_pr = [[multi_sorted_recall, multi_sorted_precision, f"{args.model_name} AUC: {multi_area:.3f}"]]
            plot_pr_curve([], [], 0, args.data_name, curve_directory, extra_pr=multi_pr, file_name="multi_mean")
            print(f"Multi-gen mean AUC: {multi_area:.3f}")

    with open(f"{results_directory}/mean_output.json", "w", encoding="utf-8") as mean_file:
        json.dump({"single": mean_single, "multi": mean_multi}, mean_file, indent=4)

    print(f"\n[ok] Mean metrics recalculated and saved to: {results_directory}/mean_output.json")
    print(f"[ok] PR curves regenerated in: {curve_directory}/")


def prepare_experiment_context(args: Namespace):
    """Resolve a source before preprocessing or creating any output artifacts."""
    resuming = bool(getattr(args, "resume", False) or getattr(args, "resume_from", ""))
    if getattr(args, "no_pretrained", False) and needs_pretrained_checkpoint(args.mode):
        raise ValueError("--no-pretrained cannot be used with baseline mode")
    if resuming and not should_finetune(args.mode):
        raise ValueError("--resume/--resume-from requires finetune or all mode")
    source, split_source = None, None
    if resuming:
        args._explicit_resume = True
        source, _ = training_source(args, getattr(args, "start_fold", 0))
        if getattr(args, "output_dir", "") and result_dir(args).resolve() != source.run_dir.resolve():
            raise ValueError("Full-state resume must continue the selected source run directory")
        args.output_dir = str(source.run_dir)
        args.source_run_dir = str(source.run_dir)
        split_source = source.run_dir
        resolve_training_split(source, getattr(args, "start_fold", 0))
        restore_training_settings(args, source)
    elif needs_finetuned_checkpoint(args.mode):
        explicit = getattr(args, "source_run_dir", "") or str(result_dir(args))
        if Path(explicit).suffix == ".ckpt" and args.start_fold != args.end_fold:
            raise ValueError("An exact checkpoint requires --start-fold and --end-fold selecting its single fold")
        source = resolve_envi_bundle(
            args.model_name,
            args.data_name,
            args.preprocessor,
            source_path=explicit,
            fold=getattr(args, "start_fold", 0),
            require_splits=True,
        )
        args.source_run_dir = explicit
        split_source = source.run_dir
    elif should_finetune(args.mode):
        source, _ = training_source(args, getattr(args, "start_fold", 0))
        split_source = result_dir(args) if result_dir(args).is_dir() else None
    elif needs_pretrained_checkpoint(args.mode):
        source = resolve_envi_bundle(
            args.model_name,
            args.weights_dataset,
            args.preprocessor,
            source_path=getattr(args, "pretrained_path", "") or getattr(args, "source_run_dir", "") or None,
        )
        split_source = result_dir(args) if result_dir(args).is_dir() else None
    if source:
        restore_source_preprocessing(args, source)
    config = source.config if source else setup_model(args)[1]
    operation = "resume" if resuming else ("finetune" if should_finetune(args.mode) else "evaluate")
    guard_output_dir(
        args,
        source=source,
        operation=operation,
        config=config,
        fold=getattr(args, "start_fold", 0) if should_finetune(args.mode) else None,
    )
    return source, split_source, operation


def train_eval_single_multi(args: Namespace) -> None:
    random.seed(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    multi_test_output = {}
    single_test_output = {}
    thresholds = get_thresholds(value_type=set)
    source, split_source, _operation = (
        prepare_experiment_context(args)
        if is_scoped_run(args) or getattr(args, "resume", False) or getattr(args, "resume_from", "")
        else (None, None, None)
    )
    results_directory = str(result_dir(args))
    flat_reaction_file = args.data_name in REACTION_FILE_DATASETS

    if getattr(args, "no_pretrained", False):
        if needs_pretrained_checkpoint(args.mode):
            raise ValueError("--no-pretrained cannot be used with baseline mode; use all or finetune/eval-only.")
        print("No-pretraining baseline enabled: training from random initialization.")

    folds = []
    previous_folds = None
    if split_source or os.path.exists(results_directory):
        print(f"Looking for saved fold splits in: {results_directory}", flush=True)
        folds = load_folds(split_source or results_directory)
        if folds:
            print(f"Loaded {len(folds)} saved fold split(s).", flush=True)
            expected = expected_fold_count(args, flat_reaction_file)
            if should_regenerate_partial_folds(args, folds, expected):
                if getattr(args, "resume", False) or getattr(args, "resume_from", ""):
                    raise FileNotFoundError("Full-state resume requires every selected pathway fold to be saved")
                previous_folds = folds
                folds = []

    if flat_reaction_file:
        print("Flat reaction-file dataset detected; multi-generation pathway evaluation is unavailable.", flush=True)
        if args.mode == "multi-only":
            raise ValueError("multi-only mode is unavailable for flat reaction-file datasets.")
    elif not folds and not needs_finetuned_checkpoint(args.mode):
        print("No saved fold splits found; checking raw enviPath data before generating folds.", flush=True)
        check_envipath_data(args.data_name)

    curve_directory = str(Path(results_directory).resolve())
    extra_data = []
    canon_func = get_canon_func(args)
    co2 = {"O=C=O", "C(=O)=O"}

    if not folds:
        if needs_finetuned_checkpoint(args.mode):
            raise FileNotFoundError(
                f"No fold splits found in {results_directory}. Run with --mode finetune first."
            )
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
                raise ValueError(f"Can't use {args.data_name} unknown dataset type")
            test_pathways = standardise_pathways(test["pathways"], canon_func)
            test_reactions = [canon_smirk(r["smirks"], canon_func) for r in test["reactions"]]
            test_reactions = [r for r in test_reactions if r is not None and r.split(">>")[-1] not in co2]
            folds = [[train, test_pathways, test_reactions]]
        elif "add" in args.data_name:
            extra_data_name = args.data_name.split("_")[-1]
            full_data_name = args.data_name
            args.data_name = args.data_name.split("_")[0]
            folds = pathways_split(args)
            args.data_name = full_data_name
            extra_data = get_all_envipath_smirks(args, [extra_data_name])
            extra_data = [r for r in extra_data if r is not None and r.split(">>")[-1] not in co2]
        else:
            folds = pathways_split(args)

    os.makedirs(results_directory, exist_ok=True)
    if previous_folds is not None:
        for i, previous in enumerate(previous_folds):
            if previous is not None and (i >= len(folds) or previous != folds[i]):
                raise ValueError("Regenerated pathway folds differ from the saved experiment")

    selected_start = getattr(args, "start_fold", 0)
    selected_end = getattr(args, "end_fold", -1)
    selected_end = len(folds) - 1 if selected_end == -1 else selected_end
    for count in range(selected_start, selected_end + 1):
        if count >= len(folds) or folds[count] is None:
            raise FileNotFoundError(f"No saved pathway membership for fold {count}")
        train, test_pathways, test_data = folds[count]
        if should_finetune(args.mode):
            test_set = set(test_data)
            train = [reaction for reaction in train + extra_data if reaction not in test_set]
            folds[count] = [train, test_pathways, test_data]
        split_path = Path(results_directory) / f"fold_{count}_splits.json"
        payload = {"train": train, "test": test_pathways, "test_reactions": test_data}
        if split_path.is_file() and (getattr(args, "resume", False) or getattr(args, "resume_from", "")):
            if json.loads(split_path.read_text(encoding="utf-8")) != payload:
                raise ValueError("Full-state resume cannot change saved pathway membership")
        else:
            atomic_json(split_path, payload)

    single_results_path = f"{results_directory}/test_output_single.json"
    multi_results_path = f"{results_directory}/test_output_multi.json"
    load_existing_eval = args.mode != "finetune" and (
        should_load_existing_eval_results(args.mode) or is_scoped_run(args)
    )

    if os.path.exists(single_results_path) and load_existing_eval:
        with open(single_results_path, encoding="utf-8") as f:
            single_test_output = {int(k): v for k, v in json.load(f).items()}

    if os.path.exists(multi_results_path) and load_existing_eval:
        with open(multi_results_path, encoding="utf-8") as f:
            multi_test_output = {int(k): v for k, v in json.load(f).items()}

    for count, selected_fold in enumerate(folds):
        if count < selected_start or count > selected_end:
            continue
        if selected_fold is None:
            raise FileNotFoundError(f"Missing saved pathway fold {count}")
        train_data, test_pathways, test_data = selected_fold

        print(f"\n{'=' * 60}")
        print(f"Processing fold {count}")
        print(f"{'=' * 60}")

        model = None

        if should_finetune(args.mode):
            train_data_copy = [r for r in train_data if r not in set(test_data)]
            model, trainer, tokenizer, config = setup_train(args, train_data_copy, fold_count=count)
            save_finetuned_checkpoint(trainer, model, config, tokenizer, args, count)
            model = model.to(device)

        if needs_finetuned_checkpoint(args.mode):
            model, _tokenizer = load_finetuned_checkpoint(args, count)
            model = model.to(device)

        if needs_pretrained_checkpoint(args.mode):
            model, _tokenizer = load_pretrained_checkpoint(args)
            model = model.to(device)
            if source and is_scoped_run(args):
                preserve_evaluation_bundle(args, source, count)

        if should_eval_single(args.mode, getattr(args, "eval_scope", "both")):
            single_test_output[count] = predict_singlegen(model, test_data, thresholds)
            with open(single_results_path, "w", encoding="utf-8") as out_file:
                json.dump(single_test_output, out_file, indent=4)
            single_recall, single_precision, single_area = sort_recall_precision(
                single_test_output[count]["recall"], single_test_output[count]["precision"]
            )
            single_pr = [[single_recall, single_precision, f"{args.model_name} AUC: {single_area:.3f}"]]
            plot_pr_curve([], [], 0, args.data_name, curve_directory, file_name=f"single_fold{count}", extra_pr=single_pr)
            print(f"[Fold {count}] Single-gen AUC: {single_area:.3f}")

        if should_eval_multi(args.mode, getattr(args, "eval_scope", "both")):
            if not flat_reaction_file and test_pathways:
                multi_test_output[count] = predict_multigen(
                    model, test_pathways, thresholds, args, max_depth=args.max_depth, max_width=args.max_width
                )
                with open(multi_results_path, "w", encoding="utf-8") as out_file:
                    json.dump(multi_test_output, out_file, indent=4)
                multi_recall, multi_precision, multi_area = sort_recall_precision(
                    multi_test_output[count]["recall"], multi_test_output[count]["precision"]
                )
                multi_pr = [[multi_recall, multi_precision, f"{args.model_name} AUC: {multi_area:.3f}"]]
                plot_pr_curve([], [], 0, args.data_name, curve_directory, extra_pr=multi_pr, file_name=f"multi_fold{count}")
                print(f"[Fold {count}] Multi-gen AUC: {multi_area:.3f}")

        if should_finetune(args.mode) and model is not None:
            model.reset_model()

    if args.mode == "finetune":
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"\nFine-tuning complete. Checkpoints saved to: {results_directory}")
        return

    mean_single = {}
    mean_multi = {}
    if single_test_output:
        mean_single = mean_dicts(list(single_test_output.values()))
        if mean_single:
            r, p, area = sort_recall_precision(mean_single["recall"], mean_single["precision"])
            plot_pr_curve([], [], 0, args.data_name, curve_directory, file_name="single_mean", extra_pr=[[r, p, f"{args.model_name} AUC: {area:.3f}"]])
            print(f"Single-gen mean AUC: {area:.3f}")

    if multi_test_output:
        mean_multi = mean_dicts(list(multi_test_output.values()))
        if mean_multi:
            r, p, area = sort_recall_precision(mean_multi["recall"], mean_multi["precision"])
            plot_pr_curve([], [], 0, args.data_name, curve_directory, file_name="multi_mean", extra_pr=[[r, p, f"{args.model_name} AUC: {area:.3f}"]])
            print(f"Multi-gen mean AUC: {area:.3f}")

    with open(f"{results_directory}/mean_output.json", "w", encoding="utf-8") as mean_file:
        json.dump({"single": mean_single, "multi": mean_multi}, mean_file)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"\nExperiment complete. Results saved to: {results_directory}")


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Fine-tune and evaluate enviFormer baseline on enviPath benchmarks.")
    parser.add_argument("data_name", type=str, help="Dataset: bbd, soil, sludge, leave_soil, etc.")
    parser.add_argument("--config", type=str, default="", help="Optional JSON experiment config file")
    parser.add_argument("--model-name", type=str, default="EnviFormerModel", help="Model identifier (EnviFormerModel)")
    parser.add_argument("--base-model-name", type=str, default="")
    parser.add_argument("--model-config", type=str, default="")
    parser.add_argument("--mode", type=str, default="all", choices=VALID_MODES)
    parser.add_argument("--tokenizer", type=str, default="regex")
    parser.add_argument("--preprocessor", type=str, default="envipath")
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--min-len", type=int, default=0)
    parser.add_argument("--augment-count", type=int, default=-1)
    parser.add_argument("--debug", action="store_true", default=False)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--weights-dataset", type=str, default="merged_xenobiotics_v1_depth1__qc_final")
    parser.add_argument("--pretrained-path", type=str, default="")
    parser.add_argument("--no-pretrained", action="store_true", default=False)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--source-run-dir", default="")
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--resume-from", default="")
    parser.add_argument("--progress-save-dir", default="")
    parser.add_argument("--checkpoint-retention", choices=["best", "all_best"], default=None)
    parser.add_argument("--eval-scope", choices=["single", "multi", "both"], default="both")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--monitor-metric", type=str, default="val_seq_acc")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--start-fold", type=int, default=0)
    parser.add_argument("--end-fold", type=int, default=-1)
    parser.add_argument("--max-depth", type=int, default=7)
    parser.add_argument("--max-width", type=int, default=50)
    parser.add_argument("--multigen-eval-mode", choices=["legacy", "optimized"], default="legacy")
    parser.add_argument("--multi-beams", type=int, default=5)
    parser.add_argument("--test-mapping", action="store_true")
    parser.add_argument("--score-all", action="store_true")
    parser.add_argument("--run-clusters", action="store_true")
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
        valid_dests = {action.dest for action in parser._actions} - {"data_name"}
        overrides = {k: v for k, v in raw.items() if not k.startswith("_") and k in valid_dests}
        parser.set_defaults(**overrides)
    return parser.parse_args(argv)


def main(argv: list[str] | Namespace | None = None):
    if isinstance(argv, Namespace):
        if argv.mode == "recalc-metrics":
            return recalculate_mean_metrics(argv)
        return train_eval_single_multi(argv)

    parser = build_parser()
    args = _parse_with_config(parser, argv)
    setup_cleanup_handlers()

    if args.mode == "recalc-metrics":
        return recalculate_mean_metrics(args)

    proc = None
    if args.preprocessor == "envipath":
        proc = start_java_gateway(args.jar_path)

    try:
        if args.data_name == "multi":
            for name in ["soil_add_sludge", "bbd_add_sludge", "sludge_add_soil", "sludge_add_bbd"]:
                args.data_name = name
                train_eval_single_multi(args)
        else:
            train_eval_single_multi(args)
    finally:
        stop_java_gateway(proc)


if __name__ == "__main__":
    main()
