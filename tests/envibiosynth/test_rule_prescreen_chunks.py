"""Unit tests for envibiosynth.rule_prescreen and rule_prescreen_chunks."""

import csv
import json
from pathlib import Path

import pytest

pytest.importorskip("rdkit")

from envibiosynth.rule_prescreen import prescreen_rules
from envibiosynth.rule_prescreen_chunks import (
    _task_for_chunk,
    build_manifest,
    finalize_chunk_result,
    load_or_create_manifest,
    mark_running,
    merge_completed_chunks,
    run_chunked_prescreen,
    run_prescreen_chunk_task,
    write_json_atomic,
)


def _write_compounds(path: Path) -> None:
    rows = [
        ("cmp-001", "methane", "C"),
        ("cmp-002", "water", "O"),
        ("cmp-003", "ethane", "CC"),
        ("cmp-004", "ammonia", "N"),
        ("cmp-005", "methanol", "CO"),
        ("cmp-006", "chloride", "Cl"),
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "CompoundID",
                "Name",
                "CID",
                "Canonical_SMILES",
                "SourceDatasets",
                "SourceClasses",
            ],
        )
        writer.writeheader()
        for idx, (compound_id, name, smiles) in enumerate(rows, start=1):
            writer.writerow(
                {
                    "CompoundID": compound_id,
                    "Name": name,
                    "CID": str(idx),
                    "Canonical_SMILES": smiles,
                    "SourceDatasets": "synthetic",
                    "SourceClasses": "unit-test",
                }
            )


def _write_rules(path: Path) -> None:
    rules = [
        {
            "rule_id": "carbon-rule",
            "rule_name": "btC-0001",
            "composite_rule_name": "btC",
            "smirks": "[#6:1]>>[#6:1]",
            "reactant_filter_smarts": [],
            "product_filter_smarts": [],
            "envipath_uri": "https://example.test/carbon-rule",
            "pattern_index": 0,
        },
        {
            "rule_id": "oxygen-rule",
            "rule_name": "btO-0001",
            "composite_rule_name": "btO",
            "smirks": "[#8:1]>>[#8:1]",
            "reactant_filter_smarts": [],
            "product_filter_smarts": [],
            "envipath_uri": "https://example.test/oxygen-rule",
            "pattern_index": 0,
        },
    ]
    path.write_text(json.dumps(rules, indent=2), encoding="utf-8")


def _fixture_files(tmp_path: Path) -> tuple[Path, Path]:
    compounds = tmp_path / "compounds.csv"
    rules = tmp_path / "rules.json"
    _write_compounds(compounds)
    _write_rules(rules)
    return compounds, rules


def _read_rows(path: Path) -> list[dict]:
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _sorted_rows(path: Path) -> list[tuple]:
    return sorted(
        (
            row["CompoundID"],
            row["Canonical_SMILES"],
            row["MatchedRuleID"],
            row["MatchedSMIRKS"],
        )
        for row in _read_rows(path)
    )


def test_prescreen_row_windows_are_disjoint(tmp_path):
    compounds, rules = _fixture_files(tmp_path)

    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"

    stats_first = prescreen_rules(
        compounds_csv=compounds,
        rules_json=rules,
        output_csv=first,
        mode="template",
        start_row=0,
        row_count=3,
    )
    stats_second = prescreen_rules(
        compounds_csv=compounds,
        rules_json=rules,
        output_csv=second,
        mode="template",
        start_row=3,
        row_count=3,
    )

    assert stats_first.input_rows_scanned == 3
    assert stats_second.input_rows_scanned == 3

    first_ids = {row["CompoundID"] for row in _read_rows(first)}
    second_ids = {row["CompoundID"] for row in _read_rows(second)}
    assert first_ids == {"cmp-001", "cmp-002", "cmp-003"}
    assert second_ids == {"cmp-005"}
    assert not (first_ids & second_ids)


def test_chunked_single_worker_matches_monolithic(tmp_path):
    compounds, rules = _fixture_files(tmp_path)

    full_csv = tmp_path / "full.csv"
    full_stats = tmp_path / "full_stats.json"
    prescreen_rules(
        compounds_csv=compounds,
        rules_json=rules,
        output_csv=full_csv,
        stats_json=full_stats,
        mode="template",
    )

    manifest_json = tmp_path / "manifest.json"
    output_dir = tmp_path / "chunked"
    manifest = run_chunked_prescreen(
        manifest_json=manifest_json,
        compounds_csv=compounds,
        rules_json=rules,
        output_dir=output_dir,
        chunk_rows=2,
        workers=1,
        mode="template",
        resume=True,
    )
    merged_csv = tmp_path / "merged.csv"
    merged_stats_json = tmp_path / "merged_stats.json"
    merged_stats = merge_completed_chunks(manifest, merged_csv, merged_stats_json)

    assert _sorted_rows(merged_csv) == _sorted_rows(full_csv)
    assert merged_stats["matched_compound_rule_pairs"] == len(_read_rows(full_csv))
    assert merged_stats["unique_rule_names_with_matches"] == 2
    assert merged_stats["chunks_total"] == 3
    assert merged_stats["chunks_merged"] == 3


def test_chunked_multi_worker_matches_monolithic(tmp_path):
    compounds, rules = _fixture_files(tmp_path)

    full_csv = tmp_path / "full.csv"
    prescreen_rules(
        compounds_csv=compounds,
        rules_json=rules,
        output_csv=full_csv,
        mode="template",
    )

    manifest_json = tmp_path / "manifest.json"
    output_dir = tmp_path / "chunked"
    manifest = run_chunked_prescreen(
        manifest_json=manifest_json,
        compounds_csv=compounds,
        rules_json=rules,
        output_dir=output_dir,
        chunk_rows=2,
        workers=2,
        mode="template",
        resume=True,
    )
    merged_csv = tmp_path / "merged.csv"
    merged_stats_json = tmp_path / "merged_stats.json"
    merge_completed_chunks(manifest, merged_csv, merged_stats_json)

    assert _sorted_rows(merged_csv) == _sorted_rows(full_csv)


def test_resume_skips_completed_chunk_and_runs_pending(tmp_path):
    compounds, rules = _fixture_files(tmp_path)
    manifest_json = tmp_path / "manifest.json"
    output_dir = tmp_path / "chunked"

    manifest = build_manifest(
        compounds_csv=compounds,
        rules_json=rules,
        output_dir=output_dir,
        chunk_rows=2,
        workers=1,
        mode="template",
    )

    first_chunk = manifest["chunks"][0]
    mark_running(manifest, first_chunk)
    task = _task_for_chunk(
        chunk=first_chunk,
        compounds_csv=compounds,
        rules_json=rules,
        mode="template",
        source_dataset_contains=None,
        source_class_contains=None,
        progress_every=0,
        show_worker_progress=False,
        local_work_dir=None,
    )
    finalize_chunk_result(manifest, run_prescreen_chunk_task(task))

    manifest["chunks"][1]["status"] = "running"
    manifest["chunks"][1]["error"] = "stale worker"
    write_json_atomic(manifest_json, manifest)

    loaded = load_or_create_manifest(
        manifest_json=manifest_json,
        compounds_csv=compounds,
        rules_json=rules,
        output_dir=output_dir,
        chunk_rows=2,
        workers=1,
        mode="template",
        source_dataset_contains=None,
        source_class_contains=None,
        resume=True,
        overwrite=False,
        max_chunks=None,
    )
    assert loaded["chunks"][0]["status"] == "complete"
    assert loaded["chunks"][1]["status"] == "pending"

    resumed = run_chunked_prescreen(
        manifest_json=manifest_json,
        compounds_csv=compounds,
        rules_json=rules,
        output_dir=output_dir,
        chunk_rows=2,
        workers=1,
        mode="template",
        resume=True,
    )
    assert all(chunk["status"] == "complete" for chunk in resumed["chunks"])
    assert resumed["chunks"][0]["attempts"] == 1

    merged_csv = tmp_path / "merged.csv"
    merged_stats_json = tmp_path / "merged_stats.json"
    merge_completed_chunks(resumed, merged_csv, merged_stats_json)
    assert len(_read_rows(merged_csv)) == 5
