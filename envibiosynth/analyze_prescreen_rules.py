"""Analyze first-generation rule pre-screen outputs before BFS generation.

This module consumes CSV/stat artifacts produced by ``envibiosynth.rule_prescreen``
and ``envibiosynth.rule_prescreen_chunks``. It does not run RDKit or regenerate
chemistry; it summarizes already-generated first-generation reaction-mode screens.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Iterable, Optional


DEFAULT_THRESHOLDS = (1, 5, 10, 50)
DEFAULT_OUTPUT_DIR = Path("analysis") / "pre_generation_rule_analysis"


@dataclass(frozen=True)
class ScreenInput:
    label: str
    csv_path: Path
    stats_path: Optional[Path] = None


@dataclass
class RuleDatasetStats:
    match_count: int = 0
    product_count: int = 0
    examples: list[dict] = field(default_factory=list)


@dataclass
class RuleAggregate:
    smirks: str
    rule_names: Counter[str] = field(default_factory=Counter)
    composite_names: Counter[str] = field(default_factory=Counter)
    datasets: dict[str, RuleDatasetStats] = field(default_factory=dict)


def clean_text(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.upper() in {"", "NA", "N/A", "NAN", "NONE", "NULL"}:
        return ""
    return text


def int_or_zero(value) -> int:
    try:
        text = clean_text(value)
        return int(float(text)) if text else 0
    except (TypeError, ValueError):
        return 0


def slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", clean_text(value).lower()).strip("_")
    return slug or "dataset"


def split_agg(value: str) -> list[str]:
    text = clean_text(value)
    if not text:
        return []
    return [part.strip() for part in text.split(";") if part.strip()]


def infer_label(path: Path) -> str:
    stem = path.stem
    if stem.endswith("_rule_prescreen"):
        stem = stem[: -len("_rule_prescreen")]
    elif stem.startswith("rule_prescreen_"):
        stem = stem[len("rule_prescreen_") :]
    if stem.startswith("compounds_cleaned_"):
        stem = stem[len("compounds_cleaned_") :]
    return slugify(stem)


def stats_path_for(csv_path: Path) -> Optional[Path]:
    candidate = csv_path.with_name(f"{csv_path.stem}_stats.json")
    return candidate if candidate.exists() else None


def discover_screens(directory: Path) -> list[ScreenInput]:
    if not directory.exists():
        raise FileNotFoundError(f"Screen directory not found: {directory}")

    screens: list[ScreenInput] = []
    for csv_path in sorted(directory.glob("*rule_prescreen*.csv")):
        stem = csv_path.stem.lower()
        if "stats" in stem or "manifest" in stem or csv_path.name.endswith(".tmp"):
            continue
        screens.append(
            ScreenInput(
                label=infer_label(csv_path),
                csv_path=csv_path,
                stats_path=stats_path_for(csv_path),
            )
        )
    if not screens:
        raise FileNotFoundError(f"No *rule_prescreen*.csv files found in {directory}")
    return screens


def parse_screen_arg(value: str) -> ScreenInput:
    if "=" not in value:
        path = Path(value)
        return ScreenInput(label=infer_label(path), csv_path=path, stats_path=stats_path_for(path))
    label, path_text = value.split("=", 1)
    path = Path(path_text)
    return ScreenInput(label=slugify(label), csv_path=path, stats_path=stats_path_for(path))


def primary(counter: Counter[str]) -> str:
    if not counter:
        return ""
    return sorted(counter.items(), key=lambda item: (-item[1], item[0]))[0][0]


def find_dataset(labels: Iterable[str], *tokens: str) -> Optional[str]:
    labels = list(labels)
    for label in labels:
        slug = slugify(label)
        if all(token in slug for token in tokens):
            return label
    return None


def example_from_row(row: dict) -> dict:
    return {
        "CompoundID": clean_text(row.get("CompoundID", "")),
        "Name": clean_text(row.get("Name", "")),
        "CID": clean_text(row.get("CID", "")),
        "Canonical_SMILES": clean_text(row.get("Canonical_SMILES", "")),
        "ProductSMILESPreview": clean_text(row.get("ProductSMILESPreview", "")),
        "SourceDatasets": clean_text(row.get("SourceDatasets", "")),
        "SourceClasses": clean_text(row.get("SourceClasses", "")),
    }


def read_stats(path: Optional[Path]) -> dict:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_prescreen_outputs(
    screens: list[ScreenInput],
    sample_per_rule: int = 3,
) -> tuple[dict[str, RuleAggregate], dict[tuple[str, str, str, str], dict], dict[str, dict]]:
    rules: dict[str, RuleAggregate] = {}
    provenance: dict[tuple[str, str, str, str], dict] = {}
    dataset_stats: dict[str, dict] = {}

    for screen in screens:
        if not screen.csv_path.exists():
            raise FileNotFoundError(f"Screen CSV not found for {screen.label}: {screen.csv_path}")
        dataset_stats[screen.label] = read_stats(screen.stats_path)

        with open(screen.csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                smirks = clean_text(row.get("MatchedSMIRKS", ""))
                if not smirks:
                    continue

                rule_name = clean_text(row.get("MatchedRuleName", ""))
                composite_name = clean_text(row.get("CompositeRuleName", ""))
                product_count = int_or_zero(row.get("ProductCount", ""))

                aggregate = rules.setdefault(smirks, RuleAggregate(smirks=smirks))
                if rule_name:
                    aggregate.rule_names[rule_name] += 1
                if composite_name:
                    aggregate.composite_names[composite_name] += 1

                stats = aggregate.datasets.setdefault(screen.label, RuleDatasetStats())
                stats.match_count += 1
                stats.product_count += product_count
                if len(stats.examples) < sample_per_rule:
                    stats.examples.append(example_from_row(row))

                source_datasets = clean_text(row.get("SourceDatasets", ""))
                source_classes = clean_text(row.get("SourceClasses", ""))
                key = (screen.label, smirks, source_datasets, source_classes)
                prov = provenance.setdefault(
                    key,
                    {
                        "dataset": screen.label,
                        "MatchedSMIRKS": smirks,
                        "MatchedRuleName": rule_name,
                        "CompositeRuleName": composite_name,
                        "SourceDatasets": source_datasets,
                        "SourceClasses": source_classes,
                        "SourceDatasetParts": ";".join(split_agg(source_datasets)),
                        "SourceClassParts": ";".join(split_agg(source_classes)),
                        "compound_rule_matches": 0,
                        "generated_product_count": 0,
                        "example_compound_id": clean_text(row.get("CompoundID", "")),
                        "example_parent_smiles": clean_text(row.get("Canonical_SMILES", "")),
                        "example_product_preview": clean_text(row.get("ProductSMILESPreview", "")),
                    },
                )
                prov["compound_rule_matches"] += 1
                prov["generated_product_count"] += product_count

    return rules, provenance, dataset_stats


def rule_row_base(rule: RuleAggregate) -> dict:
    return {
        "MatchedSMIRKS": rule.smirks,
        "MatchedRuleName": primary(rule.rule_names),
        "CompositeRuleName": primary(rule.composite_names),
    }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_rule_coverage_matrix(
    path: Path,
    rules: dict[str, RuleAggregate],
    labels: list[str],
) -> list[dict]:
    label_slugs = {label: slugify(label) for label in labels}
    rows: list[dict] = []
    for rule in rules.values():
        row = rule_row_base(rule)
        triggered = [label for label in labels if label in rule.datasets]
        row["datasets_triggered"] = ";".join(triggered)
        row["datasets_triggered_count"] = len(triggered)
        for label in labels:
            slug = label_slugs[label]
            stats = rule.datasets.get(label)
            row[f"in_{slug}"] = bool(stats)
            row[f"{slug}_match_count"] = stats.match_count if stats else 0
            row[f"{slug}_product_count"] = stats.product_count if stats else 0
        rows.append(row)

    rows.sort(
        key=lambda item: (
            -int(item["datasets_triggered_count"]),
            item["MatchedRuleName"],
            item["MatchedSMIRKS"],
        )
    )

    fieldnames = [
        "MatchedSMIRKS",
        "MatchedRuleName",
        "CompositeRuleName",
        "datasets_triggered",
        "datasets_triggered_count",
    ]
    for label in labels:
        slug = label_slugs[label]
        fieldnames.extend([f"in_{slug}", f"{slug}_match_count", f"{slug}_product_count"])
    write_csv(path, rows, fieldnames)
    return rows


def write_pairwise_differences(
    path: Path,
    summary_path: Path,
    rules: dict[str, RuleAggregate],
    labels: list[str],
) -> tuple[list[dict], list[dict]]:
    rule_sets = {label: {smirks for smirks, rule in rules.items() if label in rule.datasets} for label in labels}
    rows: list[dict] = []
    summary_rows: list[dict] = []

    for first, second in combinations(labels, 2):
        first_set = rule_sets[first]
        second_set = rule_sets[second]
        categories = [
            ("shared", first_set & second_set),
            ("only_first", first_set - second_set),
            ("only_second", second_set - first_set),
        ]
        summary_rows.append(
            {
                "first_dataset": first,
                "second_dataset": second,
                "shared": len(first_set & second_set),
                "only_first": len(first_set - second_set),
                "only_second": len(second_set - first_set),
            }
        )
        for category, smirks_set in categories:
            for smirks in sorted(smirks_set, key=lambda value: primary(rules[value].rule_names)):
                rule = rules[smirks]
                first_stats = rule.datasets.get(first, RuleDatasetStats())
                second_stats = rule.datasets.get(second, RuleDatasetStats())
                row = rule_row_base(rule)
                row.update(
                    {
                        "first_dataset": first,
                        "second_dataset": second,
                        "category": category,
                        "first_match_count": first_stats.match_count,
                        "second_match_count": second_stats.match_count,
                        "first_product_count": first_stats.product_count,
                        "second_product_count": second_stats.product_count,
                    }
                )
                rows.append(row)

    fields = [
        "first_dataset",
        "second_dataset",
        "category",
        "MatchedSMIRKS",
        "MatchedRuleName",
        "CompositeRuleName",
        "first_match_count",
        "second_match_count",
        "first_product_count",
        "second_product_count",
    ]
    write_csv(path, rows, fields)
    write_csv(summary_path, summary_rows, ["first_dataset", "second_dataset", "shared", "only_first", "only_second"])
    return rows, summary_rows


def write_top_rules(
    path: Path,
    rules: dict[str, RuleAggregate],
    labels: list[str],
) -> list[dict]:
    rows: list[dict] = []
    for label in labels:
        dataset_rules = [rule for rule in rules.values() if label in rule.datasets]
        total_matches = sum(rule.datasets[label].match_count for rule in dataset_rules)
        total_products = sum(rule.datasets[label].product_count for rule in dataset_rules)
        cumulative_matches = 0
        cumulative_products = 0
        ranked = sorted(
            dataset_rules,
            key=lambda rule: (-rule.datasets[label].match_count, -rule.datasets[label].product_count, primary(rule.rule_names)),
        )
        for rank, rule in enumerate(ranked, start=1):
            stats = rule.datasets[label]
            cumulative_matches += stats.match_count
            cumulative_products += stats.product_count
            row = rule_row_base(rule)
            row.update(
                {
                    "dataset": label,
                    "rank_by_matches": rank,
                    "compound_rule_matches": stats.match_count,
                    "generated_product_count": stats.product_count,
                    "product_per_match": round(stats.product_count / stats.match_count, 6) if stats.match_count else 0,
                    "match_share": round(stats.match_count / total_matches, 8) if total_matches else 0,
                    "cumulative_match_share": round(cumulative_matches / total_matches, 8) if total_matches else 0,
                    "product_share": round(stats.product_count / total_products, 8) if total_products else 0,
                    "cumulative_product_share": round(cumulative_products / total_products, 8) if total_products else 0,
                }
            )
            rows.append(row)

    fields = [
        "dataset",
        "rank_by_matches",
        "MatchedSMIRKS",
        "MatchedRuleName",
        "CompositeRuleName",
        "compound_rule_matches",
        "generated_product_count",
        "product_per_match",
        "match_share",
        "cumulative_match_share",
        "product_share",
        "cumulative_product_share",
    ]
    write_csv(path, rows, fields)
    return rows


def write_rare_rules(
    path: Path,
    rules: dict[str, RuleAggregate],
    labels: list[str],
    thresholds: tuple[int, ...],
) -> list[dict]:
    max_threshold = max(thresholds)
    rows: list[dict] = []
    for label in labels:
        for rule in rules.values():
            stats = rule.datasets.get(label)
            if not stats or stats.match_count > max_threshold:
                continue
            example = stats.examples[0] if stats.examples else {}
            row = rule_row_base(rule)
            row.update(
                {
                    "dataset": label,
                    "compound_rule_matches": stats.match_count,
                    "generated_product_count": stats.product_count,
                    "example_compound_id": example.get("CompoundID", ""),
                    "example_parent_smiles": example.get("Canonical_SMILES", ""),
                    "example_product_preview": example.get("ProductSMILESPreview", ""),
                    "example_source_datasets": example.get("SourceDatasets", ""),
                    "example_source_classes": example.get("SourceClasses", ""),
                }
            )
            for threshold in thresholds:
                row[f"rare_le_{threshold}"] = stats.match_count <= threshold
            rows.append(row)

    rows.sort(key=lambda item: (item["dataset"], int(item["compound_rule_matches"]), item["MatchedRuleName"]))
    fields = [
        "dataset",
        "MatchedSMIRKS",
        "MatchedRuleName",
        "CompositeRuleName",
        "compound_rule_matches",
        "generated_product_count",
        *[f"rare_le_{threshold}" for threshold in thresholds],
        "example_compound_id",
        "example_parent_smiles",
        "example_product_preview",
        "example_source_datasets",
        "example_source_classes",
    ]
    write_csv(path, rows, fields)
    return rows


def write_provenance_summary(path: Path, provenance: dict[tuple[str, str, str, str], dict]) -> list[dict]:
    rows = list(provenance.values())
    rows.sort(
        key=lambda item: (
            item["dataset"],
            item["MatchedRuleName"],
            item["SourceDatasets"],
            item["SourceClasses"],
        )
    )
    fields = [
        "dataset",
        "MatchedSMIRKS",
        "MatchedRuleName",
        "CompositeRuleName",
        "SourceDatasets",
        "SourceClasses",
        "SourceDatasetParts",
        "SourceClassParts",
        "compound_rule_matches",
        "generated_product_count",
        "example_compound_id",
        "example_parent_smiles",
        "example_product_preview",
    ]
    write_csv(path, rows, fields)
    return rows


def select_high_value_categories(rules: dict[str, RuleAggregate], labels: list[str]) -> dict[str, set[str]]:
    label_set = set(labels)
    pesticides = find_dataset(label_set, "pesticide")
    dsstox = find_dataset(label_set, "dsstox")
    susdat = find_dataset(label_set, "susdat")
    merged = find_dataset(label_set, "xenobiotics") or find_dataset(label_set, "merged")

    rule_sets = {label: {smirks for smirks, rule in rules.items() if label in rule.datasets} for label in labels}
    categories: dict[str, set[str]] = {}
    if merged and dsstox:
        categories["merged_only_vs_dsstox"] = rule_sets[merged] - rule_sets[dsstox]
    if merged and susdat:
        categories["merged_only_vs_susdat"] = rule_sets[merged] - rule_sets[susdat]
    if dsstox and susdat:
        categories["dsstox_only_vs_susdat"] = rule_sets[dsstox] - rule_sets[susdat]
        categories["susdat_only_vs_dsstox"] = rule_sets[susdat] - rule_sets[dsstox]
    if pesticides and dsstox:
        categories["pesticides_only_vs_dsstox"] = rule_sets[pesticides] - rule_sets[dsstox]
    if merged:
        merged_rules = sorted(
            rule_sets[merged],
            key=lambda smirks: -rules[smirks].datasets[merged].match_count,
        )
        categories["top_20_merged_by_matches"] = set(merged_rules[:20])
    return categories


def write_high_value_rules(
    path: Path,
    rules: dict[str, RuleAggregate],
    labels: list[str],
    categories: dict[str, set[str]],
) -> list[dict]:
    rows: list[dict] = []
    for category, smirks_set in categories.items():
        for smirks in sorted(smirks_set, key=lambda value: primary(rules[value].rule_names)):
            rule = rules[smirks]
            row = rule_row_base(rule)
            row.update(
                {
                    "category": category,
                    "datasets_triggered": ";".join(label for label in labels if label in rule.datasets),
                }
            )
            for label in labels:
                stats = rule.datasets.get(label)
                row[f"{slugify(label)}_match_count"] = stats.match_count if stats else 0
                row[f"{slugify(label)}_product_count"] = stats.product_count if stats else 0
            example = next((stats.examples[0] for stats in rule.datasets.values() if stats.examples), {})
            row.update(
                {
                    "example_compound_id": example.get("CompoundID", ""),
                    "example_parent_smiles": example.get("Canonical_SMILES", ""),
                    "example_product_preview": example.get("ProductSMILESPreview", ""),
                    "example_source_datasets": example.get("SourceDatasets", ""),
                    "example_source_classes": example.get("SourceClasses", ""),
                }
            )
            rows.append(row)

    fields = [
        "category",
        "MatchedSMIRKS",
        "MatchedRuleName",
        "CompositeRuleName",
        "datasets_triggered",
    ]
    for label in labels:
        slug = slugify(label)
        fields.extend([f"{slug}_match_count", f"{slug}_product_count"])
    fields.extend(
        [
            "example_compound_id",
            "example_parent_smiles",
            "example_product_preview",
            "example_source_datasets",
            "example_source_classes",
        ]
    )
    write_csv(path, rows, fields)
    return rows


def stats_total(stats: dict, key: str, fallback: int) -> int:
    return int_or_zero(stats.get(key, fallback))


def write_summary_markdown(
    path: Path,
    screens: list[ScreenInput],
    rules: dict[str, RuleAggregate],
    labels: list[str],
    dataset_stats: dict[str, dict],
    pairwise_summary: list[dict],
    top_rows: list[dict],
    rare_rows: list[dict],
    high_value_categories: dict[str, set[str]],
) -> None:
    rule_sets = {label: {smirks for smirks, rule in rules.items() if label in rule.datasets} for label in labels}
    lines: list[str] = []
    lines.append("# Pre-Generation Rule Analysis Summary")
    lines.append("")
    lines.append("## Inputs")
    lines.append("")
    for screen in screens:
        stats_note = f" stats={screen.stats_path}" if screen.stats_path else ""
        lines.append(f"- `{screen.label}`: `{screen.csv_path}`{stats_note}")
    lines.append("")
    lines.append("## Dataset Rule Counts")
    lines.append("")
    lines.append("| Dataset | Screen rows | Compounds considered | Valid-product compounds | Compound-rule matches | Products | Unique SMIRKS |")
    lines.append("|:--|--:|--:|--:|--:|--:|--:|")
    for label in labels:
        stats = dataset_stats.get(label, {})
        screen_rows = sum(rule.datasets[label].match_count for rule in rules.values() if label in rule.datasets)
        products = sum(rule.datasets[label].product_count for rule in rules.values() if label in rule.datasets)
        lines.append(
            "| {label} | {screen_rows:,} | {considered:,} | {matched:,} | {pairs:,} | {products:,} | {rules_count:,} |".format(
                label=label,
                screen_rows=screen_rows,
                considered=stats_total(stats, "compounds_considered", 0),
                matched=stats_total(stats, "compounds_with_any_match", 0),
                pairs=stats_total(stats, "matched_compound_rule_pairs", screen_rows),
                products=stats_total(stats, "generated_product_count", products),
                rules_count=len(rule_sets[label]),
            )
        )
    lines.append("")
    lines.append(f"Observed union unique SMIRKS: **{len(rules):,}**")
    lines.append("")
    lines.append("## Pairwise Rule-Set Overlap")
    lines.append("")
    lines.append("| First dataset | Second dataset | Shared | Only first | Only second |")
    lines.append("|:--|:--|--:|--:|--:|")
    for row in pairwise_summary:
        lines.append(
            f"| {row['first_dataset']} | {row['second_dataset']} | {row['shared']} | {row['only_first']} | {row['only_second']} |"
        )
    lines.append("")
    lines.append("## High-Value Rule Groups")
    lines.append("")
    for category, smirks_set in high_value_categories.items():
        lines.append(f"- `{category}`: {len(smirks_set)} rules")
    lines.append("")
    lines.append("## Top-Rule Dominance")
    lines.append("")
    for label in labels:
        top = [row for row in top_rows if row["dataset"] == label and int(row["rank_by_matches"]) == 10]
        top5 = [row for row in top_rows if row["dataset"] == label and int(row["rank_by_matches"]) == 5]
        top20 = [row for row in top_rows if row["dataset"] == label and int(row["rank_by_matches"]) == 20]
        lines.append(
            "- `{label}` cumulative match share: top5={top5}, top10={top10}, top20={top20}".format(
                label=label,
                top5=top5[0]["cumulative_match_share"] if top5 else "NA",
                top10=top[0]["cumulative_match_share"] if top else "NA",
                top20=top20[0]["cumulative_match_share"] if top20 else "NA",
            )
        )
    lines.append("")
    lines.append("## Rare Rules")
    lines.append("")
    rare_by_dataset = Counter(row["dataset"] for row in rare_rows)
    for label in labels:
        lines.append(f"- `{label}`: {rare_by_dataset[label]} rules with <= 50 compound-rule matches")
    lines.append("")
    lines.append("## Recommended Generation Gate")
    lines.append("")
    lines.append("1. Inspect `high_value_rules_to_inspect.csv` for merged-only, SusDat-only, and DSSTox-only rule examples.")
    lines.append("2. Inspect rare-rule rows before allowing BFS to multiply uncommon or fragile transformations.")
    lines.append("3. Start with SusDat depth-1 generation as the tractable curated pilot.")
    lines.append("4. Then run a DSSTox-focused depth-1 subset for DSSTox-only-vs-SusDat rules.")
    lines.append("5. Use full merged xenobiotics depth-1 only after those outputs pass QC.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_analysis(
    screens: list[ScreenInput],
    output_dir: Path,
    thresholds: tuple[int, ...] = DEFAULT_THRESHOLDS,
    sample_per_rule: int = 3,
) -> dict:
    if not screens:
        raise ValueError("At least one screen CSV is required")

    labels = [screen.label for screen in screens]
    duplicate_labels = [label for label, count in Counter(labels).items() if count > 1]
    if duplicate_labels:
        raise ValueError(f"Duplicate screen labels are not allowed: {duplicate_labels}")

    output_dir.mkdir(parents=True, exist_ok=True)
    rules, provenance, dataset_stats = load_prescreen_outputs(screens, sample_per_rule=sample_per_rule)

    coverage_rows = write_rule_coverage_matrix(output_dir / "rule_coverage_matrix.csv", rules, labels)
    difference_rows, pairwise_summary = write_pairwise_differences(
        output_dir / "rule_set_differences.csv",
        output_dir / "rule_set_pairwise_summary.csv",
        rules,
        labels,
    )
    top_rows = write_top_rules(output_dir / "top_rules_by_dataset.csv", rules, labels)
    rare_rows = write_rare_rules(output_dir / "rare_rules_by_dataset.csv", rules, labels, thresholds)
    provenance_rows = write_provenance_summary(output_dir / "rule_source_contribution_summary.csv", provenance)
    high_value_categories = select_high_value_categories(rules, labels)
    high_value_rows = write_high_value_rules(
        output_dir / "high_value_rules_to_inspect.csv",
        rules,
        labels,
        high_value_categories,
    )
    write_summary_markdown(
        output_dir / "pre_generation_analysis_summary.md",
        screens,
        rules,
        labels,
        dataset_stats,
        pairwise_summary,
        top_rows,
        rare_rows,
        high_value_categories,
    )

    manifest = {
        "screens": [
            {
                "label": screen.label,
                "csv_path": str(screen.csv_path),
                "stats_path": str(screen.stats_path) if screen.stats_path else "",
            }
            for screen in screens
        ],
        "output_dir": str(output_dir),
        "unique_smirks_union": len(rules),
        "datasets": {label: len({smirks for smirks, rule in rules.items() if label in rule.datasets}) for label in labels},
        "outputs": {
            "rule_coverage_matrix": str(output_dir / "rule_coverage_matrix.csv"),
            "rule_set_differences": str(output_dir / "rule_set_differences.csv"),
            "rule_set_pairwise_summary": str(output_dir / "rule_set_pairwise_summary.csv"),
            "top_rules_by_dataset": str(output_dir / "top_rules_by_dataset.csv"),
            "rare_rules_by_dataset": str(output_dir / "rare_rules_by_dataset.csv"),
            "rule_source_contribution_summary": str(output_dir / "rule_source_contribution_summary.csv"),
            "high_value_rules_to_inspect": str(output_dir / "high_value_rules_to_inspect.csv"),
            "pre_generation_analysis_summary": str(output_dir / "pre_generation_analysis_summary.md"),
        },
        "row_counts": {
            "rule_coverage_matrix": len(coverage_rows),
            "rule_set_differences": len(difference_rows),
            "top_rules_by_dataset": len(top_rows),
            "rare_rules_by_dataset": len(rare_rows),
            "rule_source_contribution_summary": len(provenance_rows),
            "high_value_rules_to_inspect": len(high_value_rows),
        },
    }
    (output_dir / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_thresholds(value: str) -> tuple[int, ...]:
    thresholds = tuple(sorted({int(part.strip()) for part in value.split(",") if part.strip()}))
    if not thresholds or any(threshold <= 0 for threshold in thresholds):
        raise argparse.ArgumentTypeError("thresholds must be positive comma-separated integers")
    return thresholds


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze first-generation rule pre-screen outputs before BFS generation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--stats-dir",
        type=Path,
        default=None,
        help="Directory containing *_rule_prescreen.csv files.",
    )
    parser.add_argument(
        "--screen",
        action="append",
        default=[],
        help="Explicit screen as label=path/to/rule_prescreen.csv. May be repeated.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for analysis CSV/Markdown outputs.",
    )
    parser.add_argument(
        "--rare-thresholds",
        type=parse_thresholds,
        default=DEFAULT_THRESHOLDS,
        help="Comma-separated match-count thresholds for rare-rule flags.",
    )
    parser.add_argument(
        "--sample-per-rule",
        type=int,
        default=3,
        help="Example rows retained per dataset/rule for inspection outputs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    if args.sample_per_rule <= 0:
        raise ValueError("--sample-per-rule must be > 0")

    screens = [parse_screen_arg(value) for value in args.screen]
    if not screens:
        directory = args.stats_dir or Path("prescreen_outputs")
        screens = discover_screens(directory)

    manifest = run_analysis(
        screens=screens,
        output_dir=args.output_dir,
        thresholds=args.rare_thresholds,
        sample_per_rule=args.sample_per_rule,
    )
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    main()
