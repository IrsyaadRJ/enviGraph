"""Unit tests for envibiosynth.leakage_check."""

import csv
import json
from pathlib import Path

import pytest

pytest.importorskip("rdkit")

from envibiosynth.leakage_check import (
    Canonicalizer,
    load_fold,
    scrub_corpus_against_folds,
    sha256_file,
)


def _write_fold(path: Path, reactions: list[tuple[str, str]]) -> None:
    path.write_text(
        json.dumps(
            {
                "reactions": [
                    {
                        "educts": [{"smiles": parent}],
                        "products": [{"smiles": product}],
                    }
                    for parent, product in reactions
                ]
            }
        ),
        encoding="utf-8",
    )


def _read_csv(path: Path) -> list[dict]:
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_scrub_removes_exact_pairs_and_reports_manifest(tmp_path):
    bbd = tmp_path / "bbd.json"
    soil = tmp_path / "soil.json"
    rules = tmp_path / "rules.json"
    corpus = tmp_path / "corpus.txt"
    out = tmp_path / "clean.txt"
    out_second = tmp_path / "clean_second.txt"
    removed = tmp_path / "removed.csv"
    removed_second = tmp_path / "removed_second.csv"
    substrate = tmp_path / "substrate.csv"
    substrate_second = tmp_path / "substrate_second.csv"
    manifest = tmp_path / "manifest.json"
    manifest_second = tmp_path / "manifest_second.json"

    _write_fold(bbd, [("CCO", "CC=O")])
    _write_fold(soil, [("CCO", "CC=O")])
    rules.write_text("[]", encoding="utf-8")
    corpus.write_text(
        "CCO>>CC=O\n"  # exact fold pair: remove once, count for both folds
        "CCO>>CCN\n"   # substrate-only overlap: retain and report
        "CCN>>CCO\n"   # retain
        "CCN>>CCO\n"   # duplicate non-leaking row: retain
        "not a reaction\n",
        encoding="utf-8",
    )

    canon = Canonicalizer()
    fold_paths = {"bbd": str(bbd), "soil": str(soil)}
    folds = [load_fold(label, path, canon) for label, path in fold_paths.items()]

    summary = scrub_corpus_against_folds(
        "unit",
        str(corpus),
        folds,
        canon,
        output_txt=str(out),
        removed_pairs_csv=str(removed),
        substrate_overlap_csv=str(substrate),
        manifest_json=str(manifest),
        fold_paths=fold_paths,
        rules_path=str(rules),
        canonicalization="flat",
        downstream_smiles_policy="unit-test",
    )

    assert out.read_text(encoding="utf-8").splitlines() == [
        "CCO>>CCN",
        "CCN>>CCO",
        "CCN>>CCO",
    ]
    assert summary["input_line_count"] == 4
    assert summary["output_line_count"] == 3
    assert summary["removed_line_count"] == 1
    assert summary["malformed_input_rows"] == 1
    assert summary["duplicate_input_pair_rows"] == 1
    assert summary["removed_by_fold"] == {"bbd": 1, "soil": 1}
    assert summary["canonicalization_policy"] == "flat"
    assert summary["downstream_smiles_policy"] == "unit-test"
    assert summary["input_sha256"] == sha256_file(str(corpus))
    assert summary["output_sha256"] == sha256_file(str(out))
    assert summary["rules_sha256"] == sha256_file(str(rules))
    assert set(summary["fold_sha256"]) == {"bbd", "soil"}

    removed_rows = _read_csv(removed)
    assert len(removed_rows) == 1
    assert removed_rows[0]["raw_parent_smiles"] == "CCO"
    assert removed_rows[0]["raw_product_smiles"] == "CC=O"
    assert removed_rows[0]["matching_folds"] == "bbd;soil"

    substrate_rows = _read_csv(substrate)
    assert {(row["fold"], row["canonical_parent_smiles"]) for row in substrate_rows} == {
        ("bbd", "CCO"),
        ("soil", "CCO"),
    }
    assert {row["row_count"] for row in substrate_rows} == {"1"}

    persisted = json.loads(manifest.read_text(encoding="utf-8"))
    assert persisted == summary

    second_summary = scrub_corpus_against_folds(
        "unit",
        str(corpus),
        folds,
        canon,
        output_txt=str(out_second),
        removed_pairs_csv=str(removed_second),
        substrate_overlap_csv=str(substrate_second),
        manifest_json=str(manifest_second),
        fold_paths=fold_paths,
        rules_path=str(rules),
        canonicalization="flat",
        downstream_smiles_policy="unit-test",
    )
    assert second_summary["output_sha256"] == summary["output_sha256"]
    assert out_second.read_text(encoding="utf-8") == out.read_text(encoding="utf-8")
