"""Unit tests for the unified envibiosynth CLI dispatcher."""

import csv
import json
from pathlib import Path

import pytest

from envibiosynth import __version__
from envibiosynth.cli import SUBCOMMANDS, main


def test_cli_help_lists_all_subcommands(capsys):
    rc = main(["--help"])
    assert rc == 0
    out = capsys.readouterr().out
    assert f"envibiosynth {__version__}" in out
    for subcommand in [
        "clean",
        "merge",
        "fetch-rules",
        "prescreen",
        "prescreen-chunks",
        "analyze-prescreen",
        "generate",
        "generate-chunks",
        "curate",
        "leakage",
        "package",
        "diagnose",
    ]:
        assert subcommand in SUBCOMMANDS
        assert subcommand in out


def test_cli_version_flag(capsys):
    rc = main(["--version"])
    assert rc == 0
    assert __version__ in capsys.readouterr().out


def test_cli_unknown_subcommand_exits_with_code_2(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["nonexistent-command"])
    assert excinfo.value.code == 2
    assert "unknown subcommand" in capsys.readouterr().err


@pytest.mark.parametrize("subcommand", sorted(SUBCOMMANDS.keys()))
def test_every_subcommand_help_dispatches_cleanly(subcommand, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main([subcommand, "--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "usage:" in out.lower()


def test_cli_dispatches_diagnose_end_to_end(tmp_path):
    corpus = tmp_path / "mini.txt"
    corpus.write_text("CCO>>CC=O\nCCN>>CCO\n", encoding="utf-8")
    out_dir = tmp_path / "diag_out"

    rc = main(
        [
            "diagnose",
            "--output-dir",
            str(out_dir),
            "--corpus",
            f"mini={corpus}",
        ]
    )
    assert rc == 0
    assert (out_dir / "corpus_length_summary.csv").exists()
    summary = json.loads((out_dir / "mini_diagnostics.json").read_text(encoding="utf-8"))
    assert summary["valid_reaction_rows"] == 2


def test_cli_dispatches_merge_ps_preset_end_to_end(tmp_path):
    pytest.importorskip("rdkit")
    from envibiosynth.external_dataset_loader import COMMON_COLUMNS

    def _write(path: Path, row: dict) -> None:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=COMMON_COLUMNS)
            w.writeheader()
            w.writerow({col: row.get(col, "") for col in COMMON_COLUMNS})

    pubchem = tmp_path / "pubchem.csv"
    susdat = tmp_path / "susdat.csv"
    merged = tmp_path / "ps.csv"
    _write(pubchem, {"SourceDataset": "PubChem", "SourceClass": "Dyes", "Canonical_SMILES": "CCO"})
    _write(susdat, {"SourceDataset": "NORMAN_SusDat", "SourceClass": "S1", "Canonical_SMILES": "CCO"})

    rc = main(
        [
            "merge",
            "--preset",
            "ps",
            "--pubchem",
            str(pubchem),
            "--susdat",
            str(susdat),
            "--output",
            str(merged),
        ]
    )
    assert rc == 0
    assert merged.exists()
    with open(merged, "r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["SourceDatasets"] == "PubChem;NORMAN_SusDat"
