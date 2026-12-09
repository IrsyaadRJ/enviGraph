"""Tests for the Phase 1A corpus-variant builder.

The fixture is designed so that each pipeline stage removes exactly one row,
which makes per-variant counts unambiguous and lets us assert that balancing
runs *after* the exact-pair fold scrub (the key ordering constraint).
"""

import csv
import json
from pathlib import Path

import pytest

pytest.importorskip("rdkit")

from envibiosynth.build_depth1_corpus_variants import (
    build_corpus_variants,
    has_isotope,
)


INPUT_COLUMNS = [
    "reaction_id",
    "parent_name",
    "parent_smiles",
    "rule_id",
    "rule_name",
    "product_smiles",
    "generation_depth",
    "smirks",
    "parent_source_datasets",
]


FIXTURE_ROWS = [
    ("c1", "CCO", "CC=O", "R_common"),
    ("c2", "CCCO", "CCC=O", "R_common"),
    ("c3", "CCCCO", "CCCC=O", "R_common"),  # also the exact fold pair (scrubbed)
    ("c4", "CCCCCO", "CCCCC=O", "R_common"),
    ("c5", "CCCCCCO", "CCCCCC=O", "R_common"),
    ("d1", "C", "CCCCCCCC", "R_delta"),
    ("d2", "CCCCCCCC", "C", "R_delta"),
    ("i1", "OC[13CH3]", "ClC[13CH3]", "R_iso"),
    ("u1", "CCN", "CCNC", "R_dup"),
    ("u2", "CCN", "CCNC", "R_dup2"),
    ("s1", "CCCCO", "CCCCN", "R_sub"),
]


def _write_rows_csv(path: Path, rows: list[tuple[str, str, str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=INPUT_COLUMNS)
        writer.writeheader()
        for rid, parent, product, smirks in rows:
            writer.writerow(
                {
                    "reaction_id": rid,
                    "parent_name": rid,
                    "parent_smiles": parent,
                    "rule_id": smirks.lower(),
                    "rule_name": smirks,
                    "product_smiles": product,
                    "generation_depth": "1",
                    "smirks": smirks,
                    "parent_source_datasets": "unit",
                }
            )


def _write_input_csv(path: Path) -> None:
    _write_rows_csv(path, FIXTURE_ROWS)


def _write_fold_json(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "reactions": [
            {"educts": [{"smiles": "CCCCO"}], "products": [{"smiles": "CCCC=O"}]}
        ]
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_rules_json(path: Path) -> None:
    path.write_text(json.dumps([{"smirks": "A>>B"}, {"smirks": "C>>D"}]), encoding="utf-8")


def _full_run(tmp_path: Path, **overrides):
    input_csv = tmp_path / "biotransformation_unit_depth1.csv"
    rules_json = tmp_path / "rules.json"
    fold_json = tmp_path / "bbd.json"
    output_dir = tmp_path / "training_variants"
    _write_input_csv(input_csv)
    _write_rules_json(rules_json)
    _write_fold_json(fold_json)

    kwargs = dict(
        input_csv=input_csv,
        dataset_name="unit_depth1",
        rules_json=rules_json,
        output_dir=output_dir,
        rule_system="bbd_envipath",
        source_label="unit",
        stereo_policy="non_isomeric",
        isotope_policy="drop",
        max_heavy_atom_gain=3,
        max_heavy_atom_loss=3,
        rule_cap=3,
        fold_specs=[("bbd", str(fold_json))],
    )
    kwargs.update(overrides)
    manifest = build_corpus_variants(**kwargs)
    return manifest, output_dir


def _read_txt(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_has_isotope_detects_only_isotope_labels():
    assert has_isotope("OC[13CH3]")
    assert has_isotope("[2H]OCC")
    assert not has_isotope("CCO")
    assert not has_isotope("")
    assert not has_isotope("c1ccccc1")


def test_variant_row_counts_match_expected_cascade(tmp_path):
    manifest, output_dir = _full_run(tmp_path)
    variants = manifest["variants"]

    assert variants["raw_tagged"]["rows"] == 10
    assert variants["isotope_clean"]["rows"] == 9
    assert variants["atom_delta_filtered"]["rows"] == 7
    assert variants["balanced_rule_cap"]["rows"] == 5
    assert variants["qc_final"]["rows"] == 5
    assert variants["substrate_clean"]["rows"] == 4

    for name in ["raw_tagged", "isotope_clean", "atom_delta_filtered", "qc_final", "substrate_clean"]:
        assert (output_dir / f"unit_depth1_{name}.csv").exists()
        assert (output_dir / f"unit_depth1_{name}.txt").exists()


def test_dropped_rows_by_reason_partition(tmp_path):
    manifest, output_dir = _full_run(tmp_path)
    by_reason = manifest["dropped_rows_by_reason"]
    assert by_reason == {
        "duplicate_canonical_pair": 1,
        "isotope": 1,
        "heavy_atom_gain_exceeds_max": 1,
        "heavy_atom_loss_exceeds_max": 1,
        "exact_fold_pair_leakage": 1,
        "rule_cap": 1,
    }
    assert manifest["dropped_rows_total"] == 6
    assert manifest["input_rows"] == manifest["variants"]["qc_final"]["rows"] + 6

    dropped = _read_csv(output_dir / "unit_depth1_dropped_rows.csv")
    assert len(dropped) == 6
    assert {row["qc_drop_reason"] for row in dropped} == set(by_reason)


def test_balancing_runs_after_exact_pair_scrub(tmp_path):
    manifest, output_dir = _full_run(tmp_path)
    qc_rows = _read_csv(output_dir / "unit_depth1_qc_final.csv")
    common = [r for r in qc_rows if r["smirks"] == "R_common"]
    assert len(common) == 3
    parents = sorted(r["parent_smiles_canonical"] for r in common)
    assert parents == sorted(["CCCO", "CCCCCO", "CCCCCCO"])
    assert all(r["product_smiles_canonical"] != "CCCC=O" for r in qc_rows)


def test_substrate_clean_removes_fold_substrate_parent(tmp_path):
    manifest, output_dir = _full_run(tmp_path)
    assert manifest["substrate_removed_rows"] == 1

    qc_rows = _read_csv(output_dir / "unit_depth1_qc_final.csv")
    sub_rows = _read_csv(output_dir / "unit_depth1_substrate_clean.csv")
    assert any(r["smirks"] == "R_sub" for r in qc_rows)
    assert all(r["smirks"] != "R_sub" for r in sub_rows)
    assert all(r["parent_smiles_canonical"] != "CCCCO" for r in sub_rows)


def test_rare_rule_rows_are_all_kept(tmp_path):
    _, output_dir = _full_run(tmp_path)
    qc_rows = _read_csv(output_dir / "unit_depth1_qc_final.csv")
    assert sum(1 for r in qc_rows if r["smirks"] == "R_dup") == 1
    assert sum(1 for r in qc_rows if r["smirks"] == "R_dup2") == 0


def test_training_txt_is_canonical_pairs_and_tag_columns_present(tmp_path):
    _, output_dir = _full_run(tmp_path)
    lines = _read_txt(output_dir / "unit_depth1_qc_final.txt")
    assert len(lines) == 5
    assert all(line.count(">>") == 1 for line in lines)

    rows = _read_csv(output_dir / "unit_depth1_qc_final.csv")
    expected_tags = {
        "corpus_source",
        "rule_system",
        "source_label",
        "stereo_policy",
        "parent_has_isotope",
        "product_has_isotope",
        "has_isotope",
        "parent_heavy_atoms",
        "product_heavy_atoms",
        "heavy_atom_delta",
        "abs_heavy_atom_delta",
        "qc_keep",
        "qc_drop_reason",
        "final_qc_keep",
        "final_qc_drop_reason",
        "variant_name",
    }
    assert expected_tags.issubset(set(rows[0]))
    assert all(r["rule_system"] == "bbd_envipath" for r in rows)
    assert all(r["variant_name"] == "qc_final" for r in rows)
    assert all(r["qc_keep"] == "True" for r in rows)
    assert all(r["qc_drop_reason"] == "" for r in rows)
    assert all(r["final_qc_keep"] == "True" for r in rows)
    assert all(r["final_qc_drop_reason"] == "" for r in rows)
    assert {f"{r['parent_smiles_canonical']}>>{r['product_smiles_canonical']}" for r in rows} == set(lines)


def test_raw_variant_marks_rows_as_kept_but_tracks_final_qc_status(tmp_path):
    _, output_dir = _full_run(tmp_path)
    raw_rows = _read_csv(output_dir / "unit_depth1_raw_tagged.csv")
    assert all(r["qc_keep"] == "True" for r in raw_rows)
    assert all(r["qc_drop_reason"] == "" for r in raw_rows)
    final_dropped = [r for r in raw_rows if r["final_qc_keep"] == "False"]
    assert {r["final_qc_drop_reason"] for r in final_dropped} >= {
        "isotope",
        "heavy_atom_gain_exceeds_max",
        "heavy_atom_loss_exceeds_max",
        "exact_fold_pair_leakage",
        "rule_cap",
    }


def test_every_variant_marks_included_rows_as_locally_kept(tmp_path):
    _, output_dir = _full_run(tmp_path)
    for variant in [
        "raw_tagged",
        "isotope_clean",
        "atom_delta_filtered",
        "balanced_rule_cap",
        "qc_final",
        "substrate_clean",
    ]:
        rows = _read_csv(output_dir / f"unit_depth1_{variant}.csv")
        assert rows
        assert all(row["qc_keep"] == "True" for row in rows)
        assert all(row["qc_drop_reason"] == "" for row in rows)


def test_outputs_are_deterministic(tmp_path):
    manifest_a, _ = _full_run(tmp_path / "run_a")
    manifest_b, _ = _full_run(tmp_path / "run_b")
    for name in ["raw_tagged", "qc_final", "substrate_clean"]:
        assert manifest_a["variants"][name]["txt_sha256"] == manifest_b["variants"][name]["txt_sha256"]
        assert manifest_a["variants"][name]["csv_sha256"] == manifest_b["variants"][name]["csv_sha256"]


def test_manifest_and_summary_records(tmp_path):
    manifest, output_dir = _full_run(tmp_path)
    assert manifest["stereo_policy"] == "non_isomeric"
    assert manifest["scrub_canonicalization"] == "flat"
    assert manifest["parameters"]["rule_cap"] == 3
    assert manifest["fold_pairs_loaded"] >= 1
    assert manifest["rules_loaded_from_json"] == 2
    assert manifest["rows_after_exact_pair_scrub"] == 6
    assert manifest["exact_pair_scrub_removed_rows"] == 1
    assert "exact_pair_scrubbed_rows" not in manifest
    assert Path(manifest["manifest_path"]).exists()

    summary = _read_csv(output_dir / "unit_depth1_variant_summary.csv")
    by_variant = {row["variant"]: row for row in summary}
    assert set(by_variant) == {
        "raw_tagged",
        "isotope_clean",
        "atom_delta_filtered",
        "balanced_rule_cap",
        "qc_final",
        "substrate_clean",
    }
    assert float(by_variant["qc_final"]["top_5_rule_share"]) <= float(by_variant["raw_tagged"]["top_5_rule_share"])

    freq = _read_csv(output_dir / "unit_depth1_qc_final_rule_frequency.csv")
    assert sum(int(r["reaction_count"]) for r in freq) == 5


def test_smoke_run_without_filters_collapses_variants(tmp_path):
    manifest, _ = _full_run(
        tmp_path,
        isotope_policy="keep",
        max_heavy_atom_gain=None,
        max_heavy_atom_loss=None,
        rule_cap=None,
        fold_specs=[],
    )
    rows = {name: info["rows"] for name, info in manifest["variants"].items()}
    assert len(set(rows.values())) == 1
    assert rows["qc_final"] == 10
    assert manifest["dropped_rows_by_reason"] == {"duplicate_canonical_pair": 1}


ISOTOPE_ROWS = [
    ("x1", "[2H]C([2H])([2H])c1ccccc1", "OCc1ccccc1", "R_label"),
    ("x2", "CCO", "CC=O", "R_plain"),
]


def _run_rows(tmp_path: Path, rows, **overrides):
    input_csv = tmp_path / "biotransformation_unit_depth1.csv"
    rules_json = tmp_path / "rules.json"
    output_dir = tmp_path / "variants"
    _write_rows_csv(input_csv, rows)
    _write_rules_json(rules_json)
    kwargs = dict(
        input_csv=input_csv,
        dataset_name="unit_depth1",
        rules_json=rules_json,
        output_dir=output_dir,
        stereo_policy="non_isomeric",
    )
    kwargs.update(overrides)
    return build_corpus_variants(**kwargs), output_dir


def test_adaptive_rule_cap_matches_phase0_percentile_definition(tmp_path):
    rows = []
    for carbon_count in range(2, 12):
        chain = "C" * carbon_count
        rows.append((f"a{carbon_count}", f"{chain}O", f"{chain}=O", "R_common"))
    rows.extend(
        [
            ("b1", "CCN", "CCNC", "R_medium"),
            ("b2", "CCCN", "CCCNC", "R_medium"),
            ("c1", "CCCl", "CCBr", "R_rare"),
        ]
    )

    manifest, output_dir = _run_rows(
        tmp_path,
        rows,
        isotope_policy="normalize",
        rule_cap_percentile=0.90,
    )

    assert manifest["parameters"]["rule_cap_policy"] == "corpus_percentile"
    assert manifest["parameters"]["rule_cap_percentile"] == 0.90
    assert manifest["parameters"]["rule_cap_requested"] is None
    assert manifest["parameters"]["rule_cap"] == 9
    assert manifest["rule_cap_derivation"] == {
        "percentile": 0.90,
        "unique_rules": 3,
        "min_rule_count": 1,
        "median_rule_count": 2.0,
        "max_rule_count": 10,
        "quantile_raw": pytest.approx(8.4),
        "ceil_cap": 9,
    }
    assert manifest["rule_cap_removed_rows"] == 1
    assert manifest["variants"]["raw_tagged"]["rows"] == 13
    assert manifest["variants"]["qc_final"]["rows"] == 12
    qc_rows = _read_csv(output_dir / "unit_depth1_qc_final.csv")
    assert sum(row["smirks"] == "R_common" for row in qc_rows) == 9


def test_fixed_and_percentile_caps_are_mutually_exclusive(tmp_path):
    with pytest.raises(ValueError, match="mutually exclusive"):
        _full_run(tmp_path, rule_cap=3, rule_cap_percentile=0.90)


@pytest.mark.parametrize("percentile", [0.0, -0.1, 1.1])
def test_adaptive_rule_cap_percentile_is_validated(tmp_path, percentile):
    with pytest.raises(ValueError, match=r"interval \(0, 1\]"):
        _full_run(tmp_path, rule_cap=None, rule_cap_percentile=percentile)


def test_isotope_policy_normalize_keeps_rows_and_strips_labels(tmp_path):
    manifest, output_dir = _run_rows(tmp_path, ISOTOPE_ROWS, isotope_policy="normalize")
    qc = _read_csv(output_dir / "unit_depth1_qc_final.csv")
    assert len(qc) == 2

    label = next(r for r in qc if r["smirks"] == "R_label")
    assert label["parent_smiles_canonical"] == "Cc1ccccc1"
    assert "[2H]" not in label["parent_smiles_canonical"]
    assert "[H]" not in label["parent_smiles_canonical"]
    assert label["has_isotope"] == "True"
    assert label["isotope_normalized"] == "True"

    txt = (output_dir / "unit_depth1_qc_final.txt").read_text(encoding="utf-8")
    assert "[2H]" not in txt and "[3H]" not in txt

    assert manifest["isotope_policy"] == "normalize"
    assert manifest["isotope_rows_normalized"] == 1
    assert manifest["rule_coverage"]["qc_final_unique_smirks"] == 2
    assert manifest["rule_coverage"]["rules_dropped_by_isotope_stage"] == 0


def test_isotope_policy_drop_removes_whole_rule_types(tmp_path):
    manifest, output_dir = _run_rows(tmp_path, ISOTOPE_ROWS, isotope_policy="drop")
    qc = _read_csv(output_dir / "unit_depth1_qc_final.csv")
    assert len(qc) == 1
    assert qc[0]["smirks"] == "R_plain"
    assert manifest["rule_coverage"]["qc_final_unique_smirks"] == 1
    assert manifest["rule_coverage"]["rules_dropped_by_isotope_stage"] == 1
    assert manifest["dropped_rows_by_reason"].get("isotope") == 1
    assert manifest["isotope_rows_normalized"] == 0


def test_isotope_policy_keep_retains_rows_without_normalizing_flag(tmp_path):
    manifest, output_dir = _run_rows(tmp_path, ISOTOPE_ROWS, isotope_policy="keep")
    qc = _read_csv(output_dir / "unit_depth1_qc_final.csv")
    assert len(qc) == 2
    label = next(r for r in qc if r["smirks"] == "R_label")
    assert label["isotope_normalized"] == "False"
    assert manifest["isotope_rows_normalized"] == 0


def test_legacy_drop_isotopes_flag_equals_drop_policy(tmp_path):
    m_flag, _ = _full_run(tmp_path / "flag", isotope_policy="keep", drop_isotopes=True)
    m_policy, _ = _full_run(tmp_path / "policy", isotope_policy="drop")
    assert m_flag["isotope_policy"] == "drop"
    assert m_policy["isotope_policy"] == "drop"
    for name in ["raw_tagged", "qc_final", "substrate_clean"]:
        assert m_flag["variants"][name]["txt_sha256"] == m_policy["variants"][name]["txt_sha256"]


def test_drop_isotopes_flag_conflicts_with_normalize_policy(tmp_path):
    with pytest.raises(SystemExit):
        _full_run(tmp_path, isotope_policy="normalize", drop_isotopes=True)


def test_loss_only_atom_delta_keeps_large_gains(tmp_path):
    manifest, _ = _full_run(
        tmp_path,
        isotope_policy="keep",
        max_heavy_atom_gain=None,
        max_heavy_atom_loss=3,
        rule_cap=None,
        fold_specs=[],
    )
    by_reason = manifest["dropped_rows_by_reason"]
    assert "heavy_atom_gain_exceeds_max" not in by_reason
    assert by_reason.get("heavy_atom_loss_exceeds_max") == 1
    assert by_reason.get("duplicate_canonical_pair") == 1


def test_manifest_reports_rule_coverage(tmp_path):
    manifest, _ = _full_run(tmp_path)
    rc = manifest["rule_coverage"]
    for key in [
        "input_unique_smirks",
        "raw_tagged_unique_smirks",
        "isotope_clean_unique_smirks",
        "atom_delta_filtered_unique_smirks",
        "concrete_clean_unique_smirks",
        "qc_final_unique_smirks",
        "substrate_clean_unique_smirks",
        "rules_dropped_by_isotope_stage",
        "rules_dropped_by_atom_delta_stage",
        "rules_dropped_by_concrete_filter",
        "rules_dropped_by_scrub_and_cap_stages",
        "rules_dropped_by_qc_total",
    ]:
        assert key in rc
    assert rc["rules_dropped_by_isotope_stage"] == 1
    assert rc["rules_dropped_by_atom_delta_stage"] == 1
    assert rc["qc_final_unique_smirks"] <= rc["raw_tagged_unique_smirks"]
    assert rc["rules_dropped_by_qc_total"] == (
        rc["raw_tagged_unique_smirks"] - rc["qc_final_unique_smirks"]
    )
    assert manifest["isotope_rows_flagged"] >= 1
    assert rc["rules_dropped_by_qc_total"] == (
        rc["rules_dropped_by_isotope_stage"]
        + rc["rules_dropped_by_atom_delta_stage"]
        + rc["rules_dropped_by_concrete_filter"]
        + rc["rules_dropped_by_scrub_and_cap_stages"]
    )


CONCRETE_ROWS = [
    ("k1", "CCO", "CC=O", "R_keep"),
    ("k2", "CCCO", "CCC=O", "R_keep"),
    ("t1", "C=CC1CC(=O)C1(C)C", "C=CC1C~C(=O)~O~C1(C)C", "R_keep"),
    ("s1", "*CCO", "CC=O", "R_keep"),
    ("q1", "**C(*)c1ccc(S(=O)(=O)[O-])cc1", "**C(*)c1ccc(O)cc1", "R_qonly"),
]


def test_concrete_filter_drops_query_and_dummy_rows_and_reports_coverage(tmp_path):
    manifest, output_dir = _run_rows(tmp_path, CONCRETE_ROWS, isotope_policy="normalize")

    qc = _read_csv(output_dir / "unit_depth1_qc_final.csv")
    assert len(qc) == 2
    assert {r["smirks"] for r in qc} == {"R_keep"}
    txt = (output_dir / "unit_depth1_qc_final.txt").read_text(encoding="utf-8")
    assert "~" not in txt and "*" not in txt

    assert manifest["dropped_rows_by_reason"].get("query_or_dummy_smiles") == 3
    assert manifest["query_or_dummy_rows"] == 3
    assert manifest["query_or_dummy_rows_by_side"] == {"parent": 2, "product": 2, "both": 1}
    assert manifest["query_or_dummy_unique_smirks"] == 2

    rc = manifest["rule_coverage"]
    assert rc["atom_delta_filtered_unique_smirks"] == 2
    assert rc["concrete_clean_unique_smirks"] == 1
    assert rc["rules_dropped_by_concrete_filter"] == 1

    dropped_rules = _read_csv(output_dir / "unit_depth1_concrete_filter_dropped_rules.csv")
    assert [r["smirks"] for r in dropped_rules] == ["R_qonly"]
    assert dropped_rules[0]["rows_before"] == "1"
    assert dropped_rules[0]["query_or_dummy_rows"] == "1"

    raw = _read_csv(output_dir / "unit_depth1_raw_tagged.csv")
    assert {r["reaction_id"] for r in raw if r["query_or_dummy_smiles"] == "True"} == {"t1", "s1", "q1"}


def test_concrete_filter_runs_before_rule_cap(tmp_path):
    cap_rows = [
        ("a1", "CCO", "CC=O", "R_big"),
        ("a2", "CCCO", "CCC=O", "R_big"),
        ("a3", "CCCCO", "CCCC=O", "R_big"),
        ("a4", "CCCCCO", "CCCCC=O", "R_big"),
        ("b1", "C=CC1CC(=O)C1(C)C", "C=CC1C~C(=O)~O~C1(C)C", "R_big"),
    ]
    manifest, output_dir = _run_rows(tmp_path, cap_rows, isotope_policy="normalize", rule_cap=3)
    qc = _read_csv(output_dir / "unit_depth1_qc_final.csv")
    assert len(qc) == 3
    txt = (output_dir / "unit_depth1_qc_final.txt").read_text(encoding="utf-8")
    assert "~" not in txt and "*" not in txt
    assert manifest["dropped_rows_by_reason"].get("query_or_dummy_smiles") == 1
    assert manifest["dropped_rows_by_reason"].get("rule_cap") == 1
    rc = manifest["rule_coverage"]
    assert rc["concrete_clean_unique_smirks"] == 1
    assert rc["rules_dropped_by_concrete_filter"] == 0


def test_concrete_corpus_reports_zero_query_or_dummy(tmp_path):
    rows = [
        ("c1", "CCO", "CC=O", "R_a"),
        ("c2", "CCCO", "CCC=O", "R_a"),
        ("c3", "CCN", "CCNC", "R_b"),
    ]
    manifest, output_dir = _run_rows(tmp_path, rows, isotope_policy="normalize")
    assert manifest["query_or_dummy_rows"] == 0
    assert manifest["query_or_dummy_rows_by_side"] == {"parent": 0, "product": 0, "both": 0}
    assert manifest["query_or_dummy_unique_smirks"] == 0
    assert "query_or_dummy_smiles" not in manifest["dropped_rows_by_reason"]
    rc = manifest["rule_coverage"]
    assert rc["rules_dropped_by_concrete_filter"] == 0
    assert rc["concrete_clean_unique_smirks"] == rc["atom_delta_filtered_unique_smirks"]
    assert _read_csv(output_dir / "unit_depth1_concrete_filter_dropped_rules.csv") == []
