"""Unit tests for envibiosynth.analyze_phase2_corpus_diagnostics."""

import csv
import json
from pathlib import Path

from envibiosynth.analyze_phase2_corpus_diagnostics import (
    analyze_phase2_corpus_diagnostics,
    percentile,
    regex_tokens,
)


def _write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_tokenizer(path: Path) -> None:
    tokens = [
        "[",
        "]",
        "C",
        "O",
        "N",
        "H",
        "Cl",
        "Br",
        "c",
        "1",
        "(",
        ")",
        "=",
        "#",
        "-",
        "+",
        ".",
        ":",
        "@",
        "/",
        "\\",
        "~",
        "*",
        ">",
        "som",
        "eom",
        "[nop]",
    ]
    path.write_text(json.dumps({"regex": {token: i for i, token in enumerate(tokens)}}), encoding="utf-8")


def _write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "corpus_id",
        "dataset",
        "variant",
        "required",
        "role",
        "training_txt",
        "raw_lines",
        "lines",
        "sha256",
        "scrubbed",
        "provenance_validated",
        "status",
        "note",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_regex_tokens_matches_envigraph_style():
    assert regex_tokens("C[C@H](O)Cl") == ["C", "[", "C", "@", "H", "]", "(", "O", ")", "Cl"]
    assert regex_tokens("C/C=C\\O") == ["C", "/", "C", "=", "C", "\\", "O"]
    assert regex_tokens("C~*") == ["C", "~", "*"]


def test_percentile_linear_interpolation():
    assert percentile([1, 2, 3, 4], 0.50) == 2.5
    assert percentile([1, 2, 3, 4], 0.90) == 3.7
    assert percentile([], 0.50) is None


def test_phase2_corpus_diagnostics_writes_summary_and_uspto_json(tmp_path):
    tokenizer = tmp_path / "tokenizers_stereo.json"
    _write_tokenizer(tokenizer)

    synthetic = tmp_path / "synthetic.txt"
    uspto_50k = tmp_path / "uspto_50k.txt"
    uspto_mit = tmp_path / "uspto_mit.txt"
    uspto = tmp_path / "uspto_stereo.txt"
    _write_lines(
        synthetic,
        [
            "CCO>>CC=O",
            "CCO>>CC=O",
            "CCN>>CCO",
            "bad row",
            "CC*>>CC~O",
        ],
    )
    _write_lines(uspto_50k, ["CCO>>CC=O"])
    _write_lines(uspto_mit, ["CCN>>CCO", "CCCl>>CCO"])
    _write_lines(
        uspto,
        [
            "C[C@H](O)Cl>>C/C=C\\O",
            "CCBr>>CCO",
        ],
    )

    out = tmp_path / "analysis"
    rows = analyze_phase2_corpus_diagnostics(
        output_dir=out,
        manual_corpora={"synthetic_qc": synthetic},
        uspto_50k=uspto_50k,
        uspto_mit=uspto_mit,
        uspto_stereo=uspto,
        tokenizer_json=tokenizer,
        max_len=8,
    )

    by_id = {row["corpus_id"]: row for row in rows}
    assert by_id["synthetic_qc"]["line_count"] == 5
    assert by_id["synthetic_qc"]["valid_reaction_rows"] == 4
    assert by_id["synthetic_qc"]["malformed_reaction_rows"] == 1
    assert by_id["synthetic_qc"]["duplicate_raw_rows"] == 1
    assert by_id["synthetic_qc"]["duplicate_parent_product_pairs"] == 1
    assert by_id["synthetic_qc"]["query_or_dummy_rows"] == 1

    assert by_id["uspto_50k"]["line_count"] == 1
    assert by_id["uspto_mit"]["line_count"] == 2
    assert by_id["uspto_stereo"]["stereo_token_rows"] == 1
    assert by_id["uspto_stereo"]["stereo_at_occurrences"] == 1
    assert by_id["uspto_stereo"]["stereo_forward_slash_occurrences"] == 1
    assert by_id["uspto_stereo"]["stereo_backslash_occurrences"] == 1

    assert (out / "corpus_length_summary.csv").exists()
    assert (out / "corpus_length_summary.md").exists()
    assert (out / "phase2_length_diagnostics_report.md").exists()
    assert (out / "synthetic_qc_diagnostics.json").exists()
    assert (out / "uspto_50k_diagnostics.json").exists()
    assert (out / "uspto_mit_diagnostics.json").exists()
    assert (out / "uspto_stereo_diagnostics.json").exists()


def test_unknown_tokens_still_contribute_to_length_and_max_len_stats(tmp_path):
    tokenizer = tmp_path / "tokenizers_stereo.json"
    _write_tokenizer(tokenizer)

    corpus = tmp_path / "unknown.txt"
    _write_lines(corpus, ["CCI>>CCCCCCCCCC"])

    rows = analyze_phase2_corpus_diagnostics(
        output_dir=tmp_path / "out",
        manual_corpora={"unknown_demo": corpus},
        tokenizer_json=tokenizer,
        max_len=5,
    )

    row = rows[0]
    assert row["valid_reaction_rows"] == 1
    assert row["tokenized_rows"] == 1
    assert row["unknown_token_rows"] == 1
    assert row["unknown_token_count"] == 1
    assert row["unique_unknown_tokens"] == 1
    assert row["product_token_max"] == 12
    assert row["either_side_gt_max_len_rows"] == 1


def test_manifest_selection_uses_copied_destination_when_present(tmp_path):
    tokenizer = tmp_path / "tokenizers_stereo.json"
    _write_tokenizer(tokenizer)

    source = tmp_path / "source.txt"
    copied = tmp_path / "copied.txt"
    _write_lines(source, ["CCO>>CC=O"])
    _write_lines(copied, ["CCN>>CCO", "CCCl>>CCO"])

    manifest = tmp_path / "pretraining_corpus_manifest.csv"
    _write_manifest(
        manifest,
        [
            {
                "corpus_id": "susdat_depth1__qc_final",
                "dataset": "susdat_depth1",
                "variant": "qc_final",
                "required": "True",
                "role": "headline",
                "training_txt": str(source),
                "raw_lines": "1",
                "lines": "1",
                "sha256": "",
                "scrubbed": "True",
                "provenance_validated": "True",
                "status": "ok",
                "note": "",
            }
        ],
    )
    copied_json = tmp_path / "copied_corpora.json"
    copied_json.write_text(
        json.dumps(
            [
                {
                    "corpus_id": "susdat_depth1__qc_final",
                    "dest": str(copied),
                    "hash_verified": True,
                    "lines": 2,
                    "sha256": "",
                    "source": str(source),
                }
            ]
        ),
        encoding="utf-8",
    )

    rows = analyze_phase2_corpus_diagnostics(
        output_dir=tmp_path / "out",
        phase2_manifest_csv=manifest,
        copied_corpora_json=copied_json,
        include_corpus_ids=["susdat_depth1__qc_final"],
        tokenizer_json=tokenizer,
    )

    assert rows[0]["corpus_id"] == "susdat_depth1__qc_final"
    assert rows[0]["source_path"] == str(copied)
    assert rows[0]["line_count"] == 2
