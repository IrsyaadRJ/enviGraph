"""Package a generated and scrubbed reaction corpus for downstream training.

This module is an audit/packaging step; it does not run reaction chemistry or
leakage scrubbing (handled by ``envibiosynth.depth1_generator_chunks`` and
``envibiosynth.leakage_check``). It copies the raw and scrubbed
``parent>>product`` files into a stable output directory and writes a manifest
with counts, SHA-256 hashes, source paths, and leakage provenance.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


try:
    from rdkit import rdBase
except ImportError:  # pragma: no cover - useful on non-RDKit doc hosts
    rdBase = None


DEFAULT_KNOWN_LIMITATIONS = [
    "Exact fold-pair leakage is removed, but substrate-only overlap is reported rather than removed.",
    "Teacher reproducibility is measured with the cached executable EAWAG-BBD SMIRKS used for generation.",
    "Template-reproducible benchmark reactions are interpretation strata, not rows removed from synthetic pretraining.",
    "BBD is teacher-source/in-domain and should not be framed as an independent generalization benchmark.",
]

DEFAULT_DOWNSTREAM_ROLE = (
    "primary domain-specific synthetic pretraining corpus for enviGraph / enviFormer "
    "biodegradation pathway prediction"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload if isinstance(payload, dict) else {"value": payload}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    tmp_path.replace(path)


def read_csv_records(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def count_text_reactions(path: Path) -> int:
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def count_csv_data_rows(path: Path) -> int:
    with open(path, "r", newline="", encoding="utf-8") as f:
        row_count = sum(1 for _ in f)
    return max(0, row_count - 1)


def copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return
    tmp_path = dst.with_name(dst.name + ".tmpcopy")
    if tmp_path.exists():
        tmp_path.unlink()
    shutil.copy2(src, tmp_path)
    tmp_path.replace(dst)


def int_value(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def summarize_rule_summary(path: Path | None) -> dict[str, Any]:
    rows = read_csv_records(path)
    if not rows:
        return {"path": str(path) if path else "", "rows": 0}
    return {
        "path": str(path),
        "rows": len(rows),
        "reaction_count_sum": sum(int_value(row.get("reaction_count")) for row in rows),
        "unique_rule_ids": len({row.get("rule_id", "") for row in rows if row.get("rule_id", "")}),
        "unique_rule_names": len({row.get("rule_name", "") for row in rows if row.get("rule_name", "")}),
        "unique_smirks": len({row.get("smirks", "") for row in rows if row.get("smirks", "")}),
    }


def summarize_removed_pairs(path: Path | None) -> dict[str, Any]:
    rows = read_csv_records(path)
    by_fold: Counter[str] = Counter()
    unique_pairs = set()
    for row in rows:
        pair = (row.get("canonical_parent_smiles", ""), row.get("canonical_product_smiles", ""))
        if pair[0] and pair[1]:
            unique_pairs.add(pair)
        for fold in (row.get("matching_folds", "") or "").split(";"):
            fold = fold.strip()
            if fold:
                by_fold[fold] += 1
    return {
        "path": str(path) if path else "",
        "removed_rows": len(rows),
        "removed_unique_pairs": len(unique_pairs),
        "removed_rows_by_fold": dict(sorted(by_fold.items())),
    }


def summarize_substrate_overlap(path: Path | None) -> dict[str, Any]:
    rows = read_csv_records(path)
    unique_parents_by_fold: Counter[str] = Counter()
    row_counts_by_fold: Counter[str] = Counter()
    for row in rows:
        fold = row.get("fold", "")
        if not fold:
            continue
        unique_parents_by_fold[fold] += 1
        row_counts_by_fold[fold] += int_value(row.get("row_count"))
    return {
        "path": str(path) if path else "",
        "unique_parent_fold_rows": len(rows),
        "unique_overlap_parents_by_fold": dict(sorted(unique_parents_by_fold.items())),
        "overlap_reaction_rows_by_fold": dict(sorted(row_counts_by_fold.items())),
    }


def summarize_csv_by_fold(path: Path | None) -> dict[str, Any]:
    rows = read_csv_records(path)
    return {
        "path": str(path) if path else "",
        "rows": len(rows),
        "records": rows,
    }


def file_hashes(paths: dict[str, Path | None]) -> dict[str, str]:
    hashes = {}
    for label, path in paths.items():
        if path is not None and path.exists():
            hashes[label] = sha256_file(path)
    return hashes


def package_training_corpus(
    *,
    dataset_name: str,
    dataset_version: str,
    source_seed_csv: Path,
    generation_csv: Path,
    generation_txt: Path,
    scrubbed_txt: Path,
    rules_json: Path,
    output_dir: Path,
    manifest_json: Path | None = None,
    seed_stats_json: Path | None = None,
    generation_manifest_json: Path | None = None,
    generation_stats_json: Path | None = None,
    rule_summary_csv: Path | None = None,
    leakage_summary_csv: Path | None = None,
    rule_reproducibility_summary_csv: Path | None = None,
    scrub_manifest_json: Path | None = None,
    removed_pairs_csv: Path | None = None,
    substrate_overlap_csv: Path | None = None,
    downstream_smiles_policy: str = "non_isomeric",
    recommended_downstream_role: str = DEFAULT_DOWNSTREAM_ROLE,
) -> dict[str, Any]:
    required_paths = {
        "source_seed_csv": source_seed_csv,
        "generation_csv": generation_csv,
        "generation_txt": generation_txt,
        "scrubbed_txt": scrubbed_txt,
        "rules_json": rules_json,
    }
    missing = [f"{label}: {path}" for label, path in required_paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required packaging inputs:\n  " + "\n  ".join(missing))

    output_dir.mkdir(parents=True, exist_ok=True)
    final_generation_txt = output_dir / f"{dataset_name}.txt"
    final_scrubbed_txt = output_dir / f"{dataset_name}_no_exact_fold_pairs.txt"
    manifest_path = manifest_json or output_dir / f"{dataset_name}_manifest.json"

    copy_file_atomic(generation_txt, final_generation_txt)
    copy_file_atomic(scrubbed_txt, final_scrubbed_txt)

    seed_stats = read_json(seed_stats_json)
    generation_stats = read_json(generation_stats_json)
    generation_manifest = read_json(generation_manifest_json)
    scrub_manifest = read_json(scrub_manifest_json)
    leakage_summary = summarize_csv_by_fold(leakage_summary_csv)
    teacher_reproducibility_summary = summarize_csv_by_fold(rule_reproducibility_summary_csv)
    removed_exact_pair_summary = summarize_removed_pairs(removed_pairs_csv)
    substrate_overlap_summary = summarize_substrate_overlap(substrate_overlap_csv)
    rule_counts = summarize_rule_summary(rule_summary_csv)

    raw_line_count = count_text_reactions(final_generation_txt)
    scrubbed_line_count = count_text_reactions(final_scrubbed_txt)
    generation_csv_rows = count_csv_data_rows(generation_csv)
    seed_csv_rows = count_csv_data_rows(source_seed_csv)
    line_counts = {
        "source_seed_csv_rows": seed_csv_rows,
        "generation_csv_rows": generation_csv_rows,
        "generation_txt_lines": raw_line_count,
        "scrubbed_txt_lines": scrubbed_line_count,
        "removed_exact_pair_rows": raw_line_count - scrubbed_line_count,
    }

    if generation_stats:
        expected_text = int_value(generation_stats.get("text_reactions"))
        if expected_text and expected_text != raw_line_count:
            raise ValueError(
                f"generation_txt line count {raw_line_count} does not match "
                f"text_reactions {expected_text} in {generation_stats_json}"
            )
    if scrub_manifest:
        expected_scrubbed = int_value(scrub_manifest.get("output_line_count"))
        if expected_scrubbed and expected_scrubbed != scrubbed_line_count:
            raise ValueError(
                f"scrubbed_txt line count {scrubbed_line_count} does not match "
                f"output_line_count {expected_scrubbed} in {scrub_manifest_json}"
            )

    fold_paths = scrub_manifest.get("fold_paths", {}) if scrub_manifest else {}
    folds_checked = sorted(fold_paths) if isinstance(fold_paths, dict) else []
    rules_payload = read_json(rules_json)
    rules_loaded = len(rules_payload.get("value", rules_payload)) if rules_payload else 0

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "source_seed_csv": str(source_seed_csv),
        "generation_csv": str(generation_csv),
        "generation_txt": str(final_generation_txt),
        "scrubbed_txt": str(final_scrubbed_txt),
        "rules_json": str(rules_json),
        "folds_checked": folds_checked,
        "line_counts": line_counts,
        "hashes": file_hashes(
            {
                "source_seed_csv": source_seed_csv,
                "seed_stats_json": seed_stats_json,
                "generation_csv": generation_csv,
                "generation_txt": final_generation_txt,
                "scrubbed_txt": final_scrubbed_txt,
                "rules_json": rules_json,
                "generation_manifest_json": generation_manifest_json,
                "generation_stats_json": generation_stats_json,
                "rule_summary_csv": rule_summary_csv,
                "leakage_summary_csv": leakage_summary_csv,
                "rule_reproducibility_summary_csv": rule_reproducibility_summary_csv,
                "scrub_manifest_json": scrub_manifest_json,
                "removed_pairs_csv": removed_pairs_csv,
                "substrate_overlap_csv": substrate_overlap_csv,
            }
        ),
        "rdkit_version": rdBase.rdkitVersion if rdBase is not None else "",
        "python_version": platform.python_version(),
        "seed_stats": seed_stats,
        "generation_manifest": generation_manifest,
        "generation_stats": generation_stats,
        "rule_counts": {
            **rule_counts,
            "rules_loaded_from_json": rules_loaded,
        },
        "leakage_summary": leakage_summary,
        "teacher_reproducibility_summary": teacher_reproducibility_summary,
        "removed_exact_pair_summary": removed_exact_pair_summary,
        "substrate_overlap_summary": substrate_overlap_summary,
        "scrub_manifest": scrub_manifest,
        "scrub_policy": scrub_manifest.get("scrub_policy", "remove_exact_fold_pairs_only")
        if scrub_manifest
        else "remove_exact_fold_pairs_only",
        "deterministic_order_policy": scrub_manifest.get(
            "deterministic_order_policy", "preserve_input_order_filter_only"
        )
        if scrub_manifest
        else "preserve_input_order_filter_only",
        "downstream_smiles_policy": downstream_smiles_policy,
        "known_limitations": DEFAULT_KNOWN_LIMITATIONS,
        "recommended_downstream_role": recommended_downstream_role,
    }
    write_json(manifest_path, manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package generated/scrubbed reaction text and write an audit manifest",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset-name", default="susdat_pubchem_expanded_depth1")
    parser.add_argument("--dataset-version", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    parser.add_argument("--source-seed-csv", type=Path, required=True)
    parser.add_argument("--seed-stats-json", type=Path, default=None)
    parser.add_argument("--generation-csv", type=Path, required=True)
    parser.add_argument("--generation-txt", type=Path, required=True)
    parser.add_argument("--generation-manifest-json", type=Path, default=None)
    parser.add_argument("--generation-stats-json", type=Path, default=None)
    parser.add_argument("--rule-summary-csv", type=Path, default=None)
    parser.add_argument("--rules-json", type=Path, required=True)
    parser.add_argument("--scrubbed-txt", type=Path, required=True)
    parser.add_argument("--leakage-summary-csv", type=Path, default=None)
    parser.add_argument("--rule-reproducibility-summary-csv", type=Path, default=None)
    parser.add_argument("--scrub-manifest-json", type=Path, default=None)
    parser.add_argument("--removed-pairs-csv", type=Path, default=None)
    parser.add_argument("--substrate-overlap-csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-json", type=Path, default=None)
    parser.add_argument("--downstream-smiles-policy", default="non_isomeric")
    parser.add_argument("--recommended-downstream-role", default=DEFAULT_DOWNSTREAM_ROLE)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    manifest = package_training_corpus(
        dataset_name=args.dataset_name,
        dataset_version=args.dataset_version,
        source_seed_csv=args.source_seed_csv,
        seed_stats_json=args.seed_stats_json,
        generation_csv=args.generation_csv,
        generation_txt=args.generation_txt,
        generation_manifest_json=args.generation_manifest_json,
        generation_stats_json=args.generation_stats_json,
        rule_summary_csv=args.rule_summary_csv,
        rules_json=args.rules_json,
        scrubbed_txt=args.scrubbed_txt,
        leakage_summary_csv=args.leakage_summary_csv,
        rule_reproducibility_summary_csv=args.rule_reproducibility_summary_csv,
        scrub_manifest_json=args.scrub_manifest_json,
        removed_pairs_csv=args.removed_pairs_csv,
        substrate_overlap_csv=args.substrate_overlap_csv,
        output_dir=args.output_dir,
        manifest_json=args.manifest_json,
        downstream_smiles_policy=args.downstream_smiles_policy,
        recommended_downstream_role=args.recommended_downstream_role,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


if __name__ == "__main__":
    main()
