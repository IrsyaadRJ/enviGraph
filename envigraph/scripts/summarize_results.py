"""Summarize 10-fold biodegradation evaluation outputs (PR-AUC, exact Top-k, Wilcoxon + BH-FDR).

Matches the published evaluation methodology:
- PR-AUC: trapezoidal area over observed precision-recall operating points sorted
  by ascending recall (no synthetic endpoints or interpolation).
- Exact Top-1 / Top-3 / Top-5 accuracy: score-sorted valid candidates compared
  against ground-truth products as dot-split component sets (per labelled substrate).
- Paired statistical comparisons: exploratory two-sided Wilcoxon signed-rank tests
  over matched folds with Benjamini-Hochberg FDR adjustment.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import re
import statistics
from typing import Any, Sequence

from scipy.stats import wilcoxon

from envigraph.utils.model_identity import is_enviformer_model, is_envigraph_model

TARGETS = ("bbd", "soil", "sludge")
TOP_KS = (1, 3, 5)
CORPUS_PATTERNS = (
    ("PSD-Curated", "merged_xenobiotics_v1_depth1__qc_final"),
    ("PSD-Uncurated", "merged_xenobiotics_v1_depth1__raw_tagged"),
    ("PS-Curated", "susdat_pubchem_expanded_depth1__qc_final"),
    ("PS-Uncurated", "susdat_pubchem_expanded_depth1__raw_tagged"),
    ("USPTO-50K", "uspto_50k"),
    ("USPTO-MIT", "uspto_mit"),
    ("USPTO-Stereo", "uspto_stereo"),
)
PRUNE_DIRS = {".git", ".venv", "__pycache__", "checkpoints", "baseline_eval", "pretrain_test", "scratch"}


def compute_trapezoidal_pr_auc(record: dict[str, Any]) -> float | None:
    """Trapezoidal area over observed (recall, precision) operating points."""
    recall, precision = record.get("recall"), record.get("precision")
    if not isinstance(recall, (dict, list)) or not isinstance(precision, type(recall)):
        return None
    if isinstance(recall, dict):
        if set(recall) != set(precision):
            return None
        pairs = [(recall[k], precision[k]) for k in recall]
    else:
        if len(recall) != len(precision):
            return None
        pairs = list(zip(recall, precision))
    valid: list[tuple[float, float]] = []
    for r_val, p_val in pairs:
        try:
            r_f, p_f = float(r_val), float(p_val)
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(r_f) and math.isfinite(p_f) and 0.0 <= r_f <= 1.0 and 0.0 <= p_f <= 1.0):
            return None
        valid.append((r_f, p_f))
    if len(valid) < 2:
        return None
    valid.sort(key=lambda item: item[0])
    return sum((r2 - r1) * (p1 + p2) / 2.0 for (r1, p1), (r2, p2) in zip(valid, valid[1:]))


def compute_topk_exact(record: dict[str, Any], ks: Sequence[int] = TOP_KS) -> dict[str, float]:
    """Score-sorted dot-split exact component-set hit rate per labelled substrate."""
    predictions = record.get("predictions")
    if not isinstance(predictions, dict):
        return {}
    correct = dict.fromkeys(ks, 0)
    total = 0
    for item in predictions.values():
        if not isinstance(item, dict):
            continue
        actual = item.get("actual") or []
        pred = item.get("predict") or []
        scores = item.get("scores") or []
        actual = actual if isinstance(actual, list) else [actual]
        if isinstance(pred, dict):
            flat: list[Any] = []
            for key in sorted(pred, key=lambda s: int(str(s).split("_")[-1]) if str(s).split("_")[-1].isdigit() else 999):
                val = pred[key]
                flat.extend(val if isinstance(val, list) else [val])
            pred = flat
        pred = pred if isinstance(pred, list) else [pred]
        pred_clean = [p if isinstance(p, str) else "" for p in pred]
        actual_sets = [frozenset(c for c in str(a).split(".") if c) for a in actual if a]
        actual_sets = [a for a in actual_sets if a]
        if not actual_sets:
            continue
        if isinstance(scores, list) and len(scores) == len(pred_clean):
            try:
                numeric = [float(s) for s in scores]
                if not any(math.isnan(s) for s in numeric):
                    order = sorted(range(len(pred_clean)), key=lambda idx: numeric[idx], reverse=True)
                    pred_clean = [pred_clean[idx] for idx in order]
            except (TypeError, ValueError):
                pass
        pred_sets = [frozenset(c for c in p.split(".") if c) for p in pred_clean if p]
        total += 1
        for k in ks:
            if any(a == p for a in actual_sets for p in pred_sets[:k]):
                correct[k] += 1
    return {f"top_{k}_acc": correct[k] / total for k in ks} if total else {}


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjustment preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [1.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx, p_val = indexed[rank_idx]
        q_val = min(1.0, float(p_val) * m / (rank_idx + 1))
        running_min = min(running_min, q_val)
        adjusted[orig_idx] = running_min
    return adjusted


def paired_wilcoxon(values_a: Sequence[float], values_b: Sequence[float]) -> tuple[float | None, float]:
    """Two-sided paired Wilcoxon signed-rank test returning (statistic, p_value)."""
    diffs = [float(a) - float(b) for a, b in zip(values_a, values_b)]
    if not diffs or all(d == 0.0 for d in diffs):
        return 0.0, 1.0
    res = wilcoxon(values_a, values_b, alternative="two-sided", zero_method="wilcox")
    return float(res.statistic), float(res.pvalue)


def _infer_identity(path: Path) -> dict[str, str] | None:
    parts = path.parts
    if any(p in PRUNE_DIRS or "moe" in p.lower() for p in parts):
        return None
    scope = "multi" if path.name == "test_output_multi.json" else "single"
    model = next(("enviGraph" for p in parts if is_envigraph_model(p)), "")
    if not model:
        model = next(("enviFormer" for p in parts if is_enviformer_model(p)), "")
    source = ""
    for label, token in CORPUS_PATTERNS:
        if any(token in p or label.lower() in p.lower() for p in parts):
            source = label
            break
    target = next(
        (t for t in TARGETS if any(p == t or p.startswith(f"{t}_envipath") or p.startswith(f"{t}_rdkit") for p in parts)),
        "",
    )
    identity_file = path.parent / "run_identity.json"
    if identity_file.is_file():
        meta = json.loads(identity_file.read_text(encoding="utf-8"))
        rec_model = meta.get("canonical_model_name") or meta.get("recorded_model_name") or ""
        if not model and rec_model:
            model = "enviGraph" if is_envigraph_model(rec_model) else ("enviFormer" if is_enviformer_model(rec_model) else rec_model)
        if not target and meta.get("data_name") in TARGETS:
            target = meta["data_name"]
        if not source and meta.get("weights_dataset"):
            for label, token in CORPUS_PATTERNS:
                if meta["weights_dataset"] == token:
                    source = label
                    break
    if not (model and source and target):
        return None
    return {"model": model, "pretraining_source": source, "target_dataset": target, "eval_scope": scope}


def summarize_results(results_root: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Scan saved evaluation JSONs, compute fold & summary tables, and run paired Wilcoxon+BH-FDR tests."""
    root = Path(results_root)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    fold_rows: list[dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in PRUNE_DIRS and "moe" not in d.lower()]
        for fname in ("test_output_single.json", "test_output_multi.json"):
            if fname not in filenames:
                continue
            fpath = Path(dirpath) / fname
            identity = _infer_identity(fpath)
            if identity is None:
                continue
            payload = json.loads(fpath.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                continue
            for fold_key, record in sorted(payload.items(), key=lambda kv: int(re.sub(r"\D+", "", str(kv[0])) or 0)):
                if not isinstance(record, dict) or not re.fullmatch(r"(?:fold_)?\d+", str(fold_key)):
                    continue
                fold_id = int(str(fold_key).replace("fold_", ""))
                metrics: dict[str, float] = {}
                auc_val = compute_trapezoidal_pr_auc(record)
                if auc_val is not None:
                    metrics["pr_auc"] = auc_val
                if identity["eval_scope"] == "single":
                    metrics.update(compute_topk_exact(record))
                for metric_name, value in metrics.items():
                    fold_rows.append({**identity, "fold_id": fold_id, "metric": metric_name, "value": value, "source_file": str(fpath)})

    grouped: dict[tuple[str, str, str, str, str], dict[int, float]] = defaultdict(dict)
    for row in fold_rows:
        key = (row["model"], row["pretraining_source"], row["target_dataset"], row["eval_scope"], row["metric"])
        grouped[key][row["fold_id"]] = row["value"]

    summary_rows: list[dict[str, Any]] = []
    for key in sorted(grouped):
        model, source, target, scope, metric = key
        vals = [grouped[key][fid] for fid in sorted(grouped[key])]
        summary_rows.append(
            {
                "model": model,
                "pretraining_source": source,
                "target_dataset": target,
                "eval_scope": scope,
                "metric": metric,
                "n_folds": len(vals),
                "mean": statistics.mean(vals),
                "sample_sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            }
        )

    comparisons: list[dict[str, Any]] = []
    # 1) Matched-architecture contrasts (enviGraph - enviFormer)
    all_keys = sorted(grouped)
    for model, source, target, scope, metric in all_keys:
        if model == "enviGraph" and ("enviFormer", source, target, scope, metric) in grouped:
            a_map, b_map = grouped[(model, source, target, scope, metric)], grouped[("enviFormer", source, target, scope, metric)]
            shared = sorted(a_map.keys() & b_map.keys())
            if shared:
                a_vals, b_vals = [a_map[f] for f in shared], [b_map[f] for f in shared]
                stat, p_val = paired_wilcoxon(a_vals, b_vals)
                comparisons.append(
                    {
                        "family": "architecture",
                        "label": f"{source} | {target} | {scope} | {metric}: enviGraph - enviFormer",
                        "target_dataset": target,
                        "eval_scope": scope,
                        "metric": metric,
                        "n_paired": len(shared),
                        "mean_a": statistics.mean(a_vals),
                        "mean_b": statistics.mean(b_vals),
                        "mean_diff": statistics.mean(a - b for a, b in zip(a_vals, b_vals)),
                        "wilcoxon_stat": stat,
                        "raw_p_value": p_val,
                    }
                )
    # 2) Source contrasts (PSD-Curated - strongest USPTO per model/target/scope on PR-AUC)
    uspto_names = ("USPTO-50K", "USPTO-MIT", "USPTO-Stereo")
    for model in ("enviGraph", "enviFormer"):
        for target in TARGETS:
            for scope in ("single", "multi"):
                psd_key = (model, "PSD-Curated", target, scope, "pr_auc")
                if psd_key not in grouped:
                    continue
                uspto_candidates = [u for u in uspto_names if (model, u, target, scope, "pr_auc") in grouped]
                if not uspto_candidates:
                    continue
                best_uspto = max(uspto_candidates, key=lambda u: statistics.mean(grouped[(model, u, target, scope, "pr_auc")].values()))
                a_map, b_map = grouped[psd_key], grouped[(model, best_uspto, target, scope, "pr_auc")]
                shared = sorted(a_map.keys() & b_map.keys())
                if shared:
                    a_vals, b_vals = [a_map[f] for f in shared], [b_map[f] for f in shared]
                    stat, p_val = paired_wilcoxon(a_vals, b_vals)
                    comparisons.append(
                        {
                            "family": "source_psd_vs_best_uspto",
                            "label": f"{model} | {target} | {scope} | pr_auc: PSD-Curated - {best_uspto}",
                            "target_dataset": target,
                            "eval_scope": scope,
                            "metric": "pr_auc",
                            "n_paired": len(shared),
                            "mean_a": statistics.mean(a_vals),
                            "mean_b": statistics.mean(b_vals),
                            "mean_diff": statistics.mean(a - b for a, b in zip(a_vals, b_vals)),
                            "wilcoxon_stat": stat,
                            "raw_p_value": p_val,
                        }
                    )

    # Apply Benjamini-Hochberg FDR within each comparison family
    by_family: dict[str, list[int]] = defaultdict(list)
    for idx, comp in enumerate(comparisons):
        by_family[comp["family"]].append(idx)
    for idxs in by_family.values():
        q_vals = benjamini_hochberg([comparisons[i]["raw_p_value"] for i in idxs])
        for i, q_val in zip(idxs, q_vals):
            comparisons[i]["adjusted_q_value"] = q_val

    def _write_csv(path: Path, rows: list[dict[str, Any]], default_fields: list[str]) -> None:
        fields = list(rows[0].keys()) if rows else default_fields
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    _write_csv(out / "fold_metrics.csv", fold_rows, ["model", "pretraining_source", "target_dataset", "eval_scope", "fold_id", "metric", "value", "source_file"])
    _write_csv(out / "summary.csv", summary_rows, ["model", "pretraining_source", "target_dataset", "eval_scope", "metric", "n_folds", "mean", "sample_sd"])
    _write_csv(out / "paired_comparisons.csv", comparisons, ["family", "label", "target_dataset", "eval_scope", "metric", "n_paired", "mean_a", "mean_b", "mean_diff", "wilcoxon_stat", "raw_p_value", "adjusted_q_value"])
    result = {"fold_metrics": fold_rows, "summary": summary_rows, "paired_comparisons": comparisons}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Summarize enviGraph / enviFormer 10-fold evaluation outputs.")
    parser.add_argument("--results-root", type=str, default="results", help="Root directory containing evaluation outputs.")
    parser.add_argument("--output-dir", type=str, default="summary", help="Output directory for CSV/JSON summaries.")
    args = parser.parse_args(argv)
    result = summarize_results(args.results_root, args.output_dir)
    print(
        f"Summarized {len(result['fold_metrics'])} fold metric records into "
        f"{len(result['summary'])} summary rows and {len(result['paired_comparisons'])} paired comparisons."
    )
    print(f"Written to: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
