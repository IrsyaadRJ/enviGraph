"""Unit tests for envibiosynth.depth1_generator_chunks."""

import csv
import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("rdkit")

from envibiosynth.depth1_generator import run_depth1_generation
from envibiosynth.depth1_generator_chunks import merge_completed_chunks, run_chunked_generation


DEHALOGENATION_SMIRKS = "[c:1][Cl:2]>>[c:1][OH]"
HYDROLYSIS_SMIRKS = "[C:1](=[O:2])[O:3][C:4]>>[C:1](=[O:2])[OH]"


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_compounds(path: Path) -> None:
    rows = [
        {
            "CompoundID": "cmp-001",
            "Name": "chlorobenzene",
            "Canonical_SMILES": "Clc1ccccc1",
            "SourceDatasets": "unit",
            "SourceClasses": "class-a",
        },
        {
            "CompoundID": "cmp-002",
            "Name": "methyl benzoate",
            "Canonical_SMILES": "COC(=O)c1ccccc1",
            "SourceDatasets": "unit",
            "SourceClasses": "class-b",
        },
        {
            "CompoundID": "cmp-003",
            "Name": "dichlorobenzene",
            "Canonical_SMILES": "Clc1ccc(Cl)cc1",
            "SourceDatasets": "unit",
            "SourceClasses": "class-a",
        },
    ]
    _write_csv(
        path,
        rows,
        ["CompoundID", "Name", "Canonical_SMILES", "SourceDatasets", "SourceClasses"],
    )


def _write_rules(path: Path) -> None:
    rules = [
        {
            "rule_id": "dehalogenation",
            "rule_name": "bt-test-dehalogenation",
            "composite_rule_name": "bt-test",
            "smirks": DEHALOGENATION_SMIRKS,
            "reactant_filter_smarts": [],
            "product_filter_smarts": [],
            "envipath_uri": "https://example.test/dehalogenation",
            "pattern_index": 0,
        },
        {
            "rule_id": "hydrolysis",
            "rule_name": "bt-test-hydrolysis",
            "composite_rule_name": "bt-test",
            "smirks": HYDROLYSIS_SMIRKS,
            "reactant_filter_smarts": [],
            "product_filter_smarts": [],
            "envipath_uri": "https://example.test/hydrolysis",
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


def _reaction_keys(path: Path) -> list[tuple[str, str, str]]:
    df = pd.read_csv(path)
    return sorted(zip(df["parent_smiles"], df["product_smiles"], df["smirks"]))


def test_chunked_generation_matches_monolithic_single_worker(tmp_path):
    compounds, rules = _fixture_files(tmp_path)

    monolithic_csv = tmp_path / "mono.csv"
    run_depth1_generation(
        compounds_csv=compounds,
        rules_json=rules,
        output_csv=monolithic_csv,
        stats_json=tmp_path / "mono_stats.json",
        max_depth=1,
        min_atoms=4,
        show_progress=False,
    )

    manifest = run_chunked_generation(
        manifest_json=tmp_path / "manifest.json",
        compounds_csv=compounds,
        rules_json=rules,
        output_dir=tmp_path / "chunks",
        chunk_rows=1,
        workers=1,
        max_depth=1,
        min_atoms=4,
        resume=True,
    )
    merged_csv = tmp_path / "merged.csv"
    merged_stats = merge_completed_chunks(
        manifest=manifest,
        merged_output=merged_csv,
        merged_output_txt=tmp_path / "merged.txt",
        merged_stats_json=tmp_path / "merged_stats.json",
        rule_summary_csv=tmp_path / "rules.csv",
        sample_examples_csv=tmp_path / "samples.csv",
    )

    assert _reaction_keys(merged_csv) == _reaction_keys(monolithic_csv)
    assert merged_stats["chunked"] is True
    assert merged_stats["chunks_total"] == 3
    assert merged_stats["chunks_merged"] == 3
    assert (tmp_path / "merged.txt").exists()
    assert (tmp_path / "rules.csv").exists()
    assert (tmp_path / "samples.csv").exists()


def test_chunked_generation_runs_with_two_workers(tmp_path):
    compounds, rules = _fixture_files(tmp_path)

    manifest = run_chunked_generation(
        manifest_json=tmp_path / "manifest.json",
        compounds_csv=compounds,
        rules_json=rules,
        output_dir=tmp_path / "chunks",
        chunk_rows=1,
        workers=2,
        max_depth=1,
        min_atoms=4,
        resume=True,
    )
    assert all(chunk["status"] == "complete" for chunk in manifest["chunks"])

    merged_stats = merge_completed_chunks(
        manifest=manifest,
        merged_output=tmp_path / "merged.csv",
        merged_stats_json=tmp_path / "merged_stats.json",
    )
    assert merged_stats["workers"] == 2
    assert merged_stats["final_reactions"] > 0
