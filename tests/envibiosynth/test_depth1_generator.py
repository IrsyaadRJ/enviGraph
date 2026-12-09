"""Unit tests for envibiosynth.depth1_generator."""

import csv
import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("rdkit")

from envibiosynth.depth1_generator import run_depth1_generation


DEHALOGENATION_SMIRKS = "[c:1][Cl:2]>>[c:1][OH]"
HYDROLYSIS_SMIRKS = "[C:1](=[O:2])[O:3][C:4]>>[C:1](=[O:2])[OH]"


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_compounds(path: Path, minimal: bool = False) -> None:
    if minimal:
        _write_csv(
            path,
            [{"Name": "chlorobenzene", "Canonical_SMILES": "Clc1ccccc1"}],
            ["Name", "Canonical_SMILES"],
        )
        return

    fieldnames = [
        "CompoundID",
        "Name",
        "CID",
        "DTXSID",
        "Norman_SusDat_ID",
        "CASRN",
        "Canonical_SMILES",
        "SourceDataset",
        "SourceDatasets",
        "SourceClass",
        "SourceClasses",
        "SourceFile",
        "SourceFiles",
        "SourceIDs",
        "Standard_InChIKey",
    ]
    rows = [
        {
            "CompoundID": "cmp-001",
            "Name": "chlorobenzene",
            "CID": "",
            "DTXSID": "DTXSID001",
            "Norman_SusDat_ID": "",
            "CASRN": "108-90-7",
            "Canonical_SMILES": "Clc1ccccc1",
            "SourceDataset": "unit",
            "SourceDatasets": "unit",
            "SourceClass": "class-a",
            "SourceClasses": "class-a",
            "SourceFile": "compounds.csv",
            "SourceFiles": "compounds.csv",
            "SourceIDs": "cmp-001",
            "Standard_InChIKey": "MVPPADPHJFYWMZ-UHFFFAOYSA-N",
        },
        {
            "CompoundID": "cmp-002",
            "Name": "methyl benzoate",
            "CID": "",
            "DTXSID": "DTXSID002",
            "Norman_SusDat_ID": "",
            "CASRN": "93-58-3",
            "Canonical_SMILES": "COC(=O)c1ccccc1",
            "SourceDataset": "unit",
            "SourceDatasets": "unit",
            "SourceClass": "class-b",
            "SourceClasses": "class-b",
            "SourceFile": "compounds.csv",
            "SourceFiles": "compounds.csv",
            "SourceIDs": "cmp-002",
            "Standard_InChIKey": "QPJVMBTYPHYUOC-UHFFFAOYSA-N",
        },
    ]
    _write_csv(path, rows, fieldnames)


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


def _paths(tmp_path: Path) -> dict[str, Path]:
    out = tmp_path / "out"
    return {
        "output_csv": out / "generated.csv",
        "output_jsonl": out / "generated.jsonl",
        "output_txt": out / "generated.txt",
        "stats_json": out / "stats.json",
        "rule_summary_csv": out / "rule_summary.csv",
        "sample_examples_csv": out / "samples.csv",
    }


def test_depth1_generation_writes_outputs_and_metadata(tmp_path):
    compounds = tmp_path / "compounds.csv"
    rules = tmp_path / "rules.json"
    _write_compounds(compounds)
    _write_rules(rules)
    outputs = _paths(tmp_path)

    stats = run_depth1_generation(
        compounds_csv=compounds,
        rules_json=rules,
        max_depth=1,
        min_atoms=4,
        source_label="unit-depth1",
        show_progress=False,
        **outputs,
    )

    assert outputs["output_csv"].exists()
    assert outputs["output_jsonl"].exists()
    assert outputs["output_txt"].exists()
    assert outputs["stats_json"].exists()
    assert outputs["rule_summary_csv"].exists()
    assert outputs["sample_examples_csv"].exists()

    generated = pd.read_csv(outputs["output_csv"])
    assert not generated.empty
    assert set(generated["generation_depth"]) == {1}
    assert "parent_compound_id" in generated.columns
    assert "parent_source_datasets" in generated.columns
    assert set(generated["parent_compound_id"]).issubset({"cmp-001", "cmp-002"})

    assert stats["final_reactions"] == len(generated)
    assert stats["unique_rule_names"] >= 1
    assert ">>" in outputs["output_txt"].read_text(encoding="utf-8")


def test_depth1_generation_filters_rules_by_smirks_allowlist(tmp_path):
    compounds = tmp_path / "compounds.csv"
    rules = tmp_path / "rules.json"
    allowlist = tmp_path / "allowlist.csv"
    _write_compounds(compounds)
    _write_rules(rules)
    _write_csv(allowlist, [{"MatchedSMIRKS": DEHALOGENATION_SMIRKS}], ["MatchedSMIRKS"])
    outputs = _paths(tmp_path)

    stats = run_depth1_generation(
        compounds_csv=compounds,
        rules_json=rules,
        rule_smirks_allowlist=allowlist,
        max_depth=1,
        min_atoms=4,
        show_progress=False,
        **outputs,
    )

    generated = pd.read_csv(outputs["output_csv"])
    assert stats["rules_loaded"] == 2
    assert stats["rules_after_filter"] == 1
    assert set(generated["smirks"]) == {DEHALOGENATION_SMIRKS}


def test_depth1_generation_handles_missing_optional_metadata(tmp_path):
    compounds = tmp_path / "minimal_compounds.csv"
    rules = tmp_path / "rules.json"
    _write_compounds(compounds, minimal=True)
    _write_rules(rules)
    outputs = _paths(tmp_path)

    stats = run_depth1_generation(
        compounds_csv=compounds,
        rules_json=rules,
        max_depth=1,
        min_atoms=4,
        show_progress=False,
        **outputs,
    )

    generated = pd.read_csv(outputs["output_csv"])
    assert stats["final_reactions"] == len(generated)
    assert "parent_compound_id" in generated.columns
    assert "parent_dtxsid" in generated.columns
