"""Unit tests for envibiosynth.analyze_prescreen_rules."""

import csv
import json
from pathlib import Path

from envibiosynth.analyze_prescreen_rules import ScreenInput, run_analysis


FIELDS = [
    "CompoundID",
    "Name",
    "CID",
    "Canonical_SMILES",
    "SourceDatasets",
    "SourceClasses",
    "MatchedRuleID",
    "MatchedRuleName",
    "CompositeRuleName",
    "MatchedSMIRKS",
    "ScreenMode",
    "ProductCount",
    "ProductSMILESPreview",
]


def _write_screen(path: Path, rows: list[dict], compounds_considered: int) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for idx, row in enumerate(rows, start=1):
            record = {
                "CompoundID": f"cmp-{idx:03d}",
                "Name": f"compound {idx}",
                "CID": str(idx),
                "Canonical_SMILES": "CCO",
                "SourceDatasets": row.get("SourceDatasets", "synthetic"),
                "SourceClasses": row.get("SourceClasses", "unit-test"),
                "MatchedRuleID": row["MatchedRuleName"],
                "MatchedRuleName": row["MatchedRuleName"],
                "CompositeRuleName": row.get("CompositeRuleName", row["MatchedRuleName"].split("-")[0]),
                "MatchedSMIRKS": row["MatchedSMIRKS"],
                "ScreenMode": "reaction",
                "ProductCount": str(row.get("ProductCount", 1)),
                "ProductSMILESPreview": row.get("ProductSMILESPreview", "CC=O"),
            }
            writer.writerow(record)

    stats = {
        "screen_mode": "reaction",
        "compounds_considered": compounds_considered,
        "compounds_with_any_match": len({row.get("CompoundID", idx) for idx, row in enumerate(rows)}),
        "matched_compound_rule_pairs": len(rows),
        "generated_product_count": sum(int(row.get("ProductCount", 1)) for row in rows),
        "unique_smirks_with_matches": len({row["MatchedSMIRKS"] for row in rows}),
    }
    stats_path = path.with_name(f"{path.stem}_stats.json")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats_path


def _read_csv(path: Path) -> list[dict]:
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_pre_generation_analysis_outputs_expected_rule_sets(tmp_path):
    screens_dir = tmp_path / "screens"
    screens_dir.mkdir()

    pesticide_stats = _write_screen(
        screens_dir / "pesticides_rule_prescreen.csv",
        [
            {"MatchedRuleName": "btA-1", "MatchedSMIRKS": "[A:1]>>[A:1]"},
            {"MatchedRuleName": "btB-1", "MatchedSMIRKS": "[B:1]>>[B:1]"},
        ],
        compounds_considered=2,
    )
    susdat_stats = _write_screen(
        screens_dir / "susdat_rule_prescreen.csv",
        [
            {"MatchedRuleName": "btA-1", "MatchedSMIRKS": "[A:1]>>[A:1]"},
            {"MatchedRuleName": "btB-1", "MatchedSMIRKS": "[B:1]>>[B:1]"},
            {"MatchedRuleName": "btC-1", "MatchedSMIRKS": "[C:1]>>[C:1]"},
        ],
        compounds_considered=3,
    )
    dsstox_stats = _write_screen(
        screens_dir / "dsstox_rule_prescreen.csv",
        [
            {"MatchedRuleName": "btA-1", "MatchedSMIRKS": "[A:1]>>[A:1]", "ProductCount": 2},
            {"MatchedRuleName": "btD-1", "MatchedSMIRKS": "[D:1]>>[D:1]"},
        ],
        compounds_considered=2,
    )
    merged_stats = _write_screen(
        screens_dir / "xenobiotics_v1_rule_prescreen.csv",
        [
            {"MatchedRuleName": "btA-1", "MatchedSMIRKS": "[A:1]>>[A:1]"},
            {"MatchedRuleName": "btB-1", "MatchedSMIRKS": "[B:1]>>[B:1]"},
            {"MatchedRuleName": "btC-1", "MatchedSMIRKS": "[C:1]>>[C:1]"},
            {"MatchedRuleName": "btD-1", "MatchedSMIRKS": "[D:1]>>[D:1]"},
            {"MatchedRuleName": "btE-1", "MatchedSMIRKS": "[E:1]>>[E:1]"},
        ],
        compounds_considered=5,
    )

    output_dir = tmp_path / "analysis"
    manifest = run_analysis(
        screens=[
            ScreenInput("pesticides", screens_dir / "pesticides_rule_prescreen.csv", pesticide_stats),
            ScreenInput("susdat", screens_dir / "susdat_rule_prescreen.csv", susdat_stats),
            ScreenInput("dsstox", screens_dir / "dsstox_rule_prescreen.csv", dsstox_stats),
            ScreenInput("xenobiotics_v1", screens_dir / "xenobiotics_v1_rule_prescreen.csv", merged_stats),
        ],
        output_dir=output_dir,
        thresholds=(1, 5),
    )

    assert manifest["unique_smirks_union"] == 5
    assert manifest["row_counts"]["rule_coverage_matrix"] == 5

    matrix = _read_csv(output_dir / "rule_coverage_matrix.csv")
    rule_e = next(row for row in matrix if row["MatchedRuleName"] == "btE-1")
    assert rule_e["in_xenobiotics_v1"] == "True"
    assert rule_e["in_dsstox"] == "False"

    pairwise = _read_csv(output_dir / "rule_set_pairwise_summary.csv")
    dsstox_vs_susdat = next(
        row for row in pairwise if row["first_dataset"] == "susdat" and row["second_dataset"] == "dsstox"
    )
    assert dsstox_vs_susdat["shared"] == "1"
    assert dsstox_vs_susdat["only_first"] == "2"
    assert dsstox_vs_susdat["only_second"] == "1"

    high_value = _read_csv(output_dir / "high_value_rules_to_inspect.csv")
    categories = {row["category"] for row in high_value}
    assert "merged_only_vs_dsstox" in categories
    assert "dsstox_only_vs_susdat" in categories
    assert "susdat_only_vs_dsstox" in categories

    rare = _read_csv(output_dir / "rare_rules_by_dataset.csv")
    assert rare
    assert all("rare_le_1" in row and "rare_le_5" in row for row in rare)

    summary = (output_dir / "pre_generation_analysis_summary.md").read_text(encoding="utf-8")
    assert "Observed union unique SMIRKS: **5**" in summary
