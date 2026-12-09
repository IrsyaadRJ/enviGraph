"""Unit tests for envibiosynth.package_training_corpus."""

import csv
import json
from pathlib import Path

from envibiosynth.package_training_corpus import package_training_corpus, sha256_file


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_package_training_corpus_writes_manifest_and_training_files(tmp_path):
    seed_csv = tmp_path / "compounds.csv"
    seed_stats = tmp_path / "compounds_stats.json"
    generation_csv = tmp_path / "generated.csv"
    generation_txt = tmp_path / "generated.txt"
    generation_manifest = tmp_path / "generation_manifest.json"
    generation_stats = tmp_path / "generation_stats.json"
    rules_json = tmp_path / "rules.json"
    rule_summary = tmp_path / "rule_summary.csv"
    scrubbed_txt = tmp_path / "clean.txt"
    leakage_summary = tmp_path / "leakage_summary.csv"
    repro_summary = tmp_path / "rule_reproducibility_summary.csv"
    scrub_manifest = tmp_path / "scrub_manifest.json"
    removed_pairs = tmp_path / "removed.csv"
    substrate_overlap = tmp_path / "substrate.csv"
    output_dir = tmp_path / "training_files"
    manifest_path = output_dir / "manifest.json"

    _write_csv(
        seed_csv,
        [{"CompoundID": "cmp-1", "Canonical_SMILES": "CCO"}],
        ["CompoundID", "Canonical_SMILES"],
    )
    seed_stats.write_text(json.dumps({"merged_rows": 1}), encoding="utf-8")
    _write_csv(
        generation_csv,
        [
            {
                "parent_smiles": "CCO",
                "product_smiles": "CC=O",
                "rule_id": "r1",
                "rule_name": "bt-1",
                "smirks": "A>>B",
            },
            {
                "parent_smiles": "CCN",
                "product_smiles": "CCO",
                "rule_id": "r2",
                "rule_name": "bt-2",
                "smirks": "C>>D",
            },
        ],
        ["parent_smiles", "product_smiles", "rule_id", "rule_name", "smirks"],
    )
    generation_txt.write_text("CCO>>CC=O\nCCN>>CCO\n", encoding="utf-8")
    scrubbed_txt.write_text("CCN>>CCO\n", encoding="utf-8")
    generation_manifest.write_text(json.dumps({"chunks": [{"status": "complete"}]}), encoding="utf-8")
    generation_stats.write_text(
        json.dumps({"text_reactions": 2, "final_reactions": 2, "unique_smirks": 2}),
        encoding="utf-8",
    )
    rules_json.write_text(json.dumps([{"smirks": "A>>B"}, {"smirks": "C>>D"}]), encoding="utf-8")
    _write_csv(
        rule_summary,
        [
            {"rule_id": "r1", "rule_name": "bt-1", "smirks": "A>>B", "reaction_count": "1"},
            {"rule_id": "r2", "rule_name": "bt-2", "smirks": "C>>D", "reaction_count": "1"},
        ],
        ["rule_id", "rule_name", "smirks", "reaction_count"],
    )
    _write_csv(
        leakage_summary,
        [{"corpus": "unit", "fold": "bbd", "flat_pair_overlap": "1"}],
        ["corpus", "fold", "flat_pair_overlap"],
    )
    _write_csv(
        repro_summary,
        [{"fold": "bbd", "reactions_reproduced": "1", "template_novel": "2"}],
        ["fold", "reactions_reproduced", "template_novel"],
    )
    scrub_manifest.write_text(
        json.dumps(
            {
                "fold_paths": {"bbd": "bbd.json"},
                "output_line_count": 1,
                "scrub_policy": "remove_exact_fold_pairs_only",
                "deterministic_order_policy": "preserve_input_order_filter_only",
            }
        ),
        encoding="utf-8",
    )
    _write_csv(
        removed_pairs,
        [
            {
                "canonical_parent_smiles": "CCO",
                "canonical_product_smiles": "CC=O",
                "matching_folds": "bbd;soil",
            }
        ],
        ["canonical_parent_smiles", "canonical_product_smiles", "matching_folds"],
    )
    _write_csv(
        substrate_overlap,
        [
            {
                "corpus": "unit",
                "fold": "bbd",
                "canonical_parent_smiles": "CCN",
                "example_raw_parent_smiles": "CCN",
                "row_count": "3",
            }
        ],
        [
            "corpus",
            "fold",
            "canonical_parent_smiles",
            "example_raw_parent_smiles",
            "row_count",
        ],
    )

    manifest = package_training_corpus(
        dataset_name="unit_depth1",
        dataset_version="test",
        source_seed_csv=seed_csv,
        seed_stats_json=seed_stats,
        generation_csv=generation_csv,
        generation_txt=generation_txt,
        generation_manifest_json=generation_manifest,
        generation_stats_json=generation_stats,
        rule_summary_csv=rule_summary,
        rules_json=rules_json,
        scrubbed_txt=scrubbed_txt,
        leakage_summary_csv=leakage_summary,
        rule_reproducibility_summary_csv=repro_summary,
        scrub_manifest_json=scrub_manifest,
        removed_pairs_csv=removed_pairs,
        substrate_overlap_csv=substrate_overlap,
        output_dir=output_dir,
        manifest_json=manifest_path,
        downstream_smiles_policy="unit-policy",
    )

    raw_out = output_dir / "unit_depth1.txt"
    scrubbed_out = output_dir / "unit_depth1_no_exact_fold_pairs.txt"
    assert raw_out.read_text(encoding="utf-8") == "CCO>>CC=O\nCCN>>CCO\n"
    assert scrubbed_out.read_text(encoding="utf-8") == "CCN>>CCO\n"
    assert manifest["line_counts"]["generation_txt_lines"] == 2
    assert manifest["line_counts"]["scrubbed_txt_lines"] == 1
    assert manifest["line_counts"]["removed_exact_pair_rows"] == 1
    assert manifest["folds_checked"] == ["bbd"]
    assert manifest["hashes"]["generation_txt"] == sha256_file(raw_out)
    assert manifest["hashes"]["scrubbed_txt"] == sha256_file(scrubbed_out)
    assert manifest["rule_counts"]["rules_loaded_from_json"] == 2
    assert manifest["rule_counts"]["unique_smirks"] == 2
    assert manifest["removed_exact_pair_summary"]["removed_rows_by_fold"] == {
        "bbd": 1,
        "soil": 1,
    }
    assert manifest["substrate_overlap_summary"]["overlap_reaction_rows_by_fold"] == {"bbd": 3}
    assert manifest["downstream_smiles_policy"] == "unit-policy"

    persisted = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert persisted == manifest
