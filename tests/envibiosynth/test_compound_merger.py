"""Unit tests for envibiosynth.compound_merger (PSD and PS presets)."""

import csv
import json
from pathlib import Path

import pytest

pytest.importorskip("rdkit")

from envibiosynth import compound_merger
from envibiosynth.compound_merger import (
    MERGED_COLUMNS,
    build_merged_record,
    merge_compounds,
    merge_susdat_pubchem_expanded,
)
from envibiosynth.external_dataset_loader import COMMON_COLUMNS
from envibiosynth.pesticide_loader import PESTICIDE_COLUMNS


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in fieldnames})


def _read_csv(path: Path) -> list[dict]:
    with open(path, "r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _common_row(**overrides) -> dict:
    base = {col: "" for col in COMMON_COLUMNS}
    base.update(overrides)
    return base


def test_merge_compounds_psd_preserves_provenance_and_deduplicates_by_inchikey(tmp_path):
    pesticides = tmp_path / "pesticides.csv"
    pubchem = tmp_path / "pubchem.csv"
    susdat = tmp_path / "susdat.csv"
    dsstox = tmp_path / "dsstox.csv"
    out_csv = tmp_path / "psd_seeds.csv"
    stats_json = tmp_path / "psd_stats.json"

    _write_csv(
        pesticides,
        [
            {
                "CID": "996",
                "Name": "Phenol",
                "Original_SMILES": "Oc1ccccc1",
                "Canonical_SMILES": "Oc1ccccc1",
                "InChIKey": "ISWSIDIOOBJBQZ-UHFFFAOYSA-N",
                "MolecularFormula": "C6H6O",
                "HeavyAtomCount": "7",
            }
        ],
        PESTICIDE_COLUMNS,
    )
    _write_csv(
        pubchem,
        [
            _common_row(
                CompoundID="PubChem:996",
                SourceDataset="PubChem",
                SourceClass="Preservatives",
                SourceFile="PubChem_compound_Preservatives.csv",
                CID="996",
                Name="Phenol",
                Canonical_SMILES="Oc1ccccc1",
                Standard_InChIKey="ISWSIDIOOBJBQZ-UHFFFAOYSA-N",
                HeavyAtomCount="7",
            ),
            _common_row(
                CompoundID="PubChem:702",
                SourceDataset="PubChem",
                SourceClass="Analgesics",
                SourceFile="PubChem_compound_Analgesics.csv",
                CID="702",
                Name="Ethanol",
                Canonical_SMILES="CCO",
                Standard_InChIKey="LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
                HeavyAtomCount="3",
            ),
        ],
        COMMON_COLUMNS,
    )
    _write_csv(
        susdat,
        [
            _common_row(
                CompoundID="NORMAN:NS001",
                SourceDataset="NORMAN_SusDat",
                SourceClass="S1",
                SourceFile="susdat.csv",
                Norman_SusDat_ID="NS001",
                DTXSID="DTXSID_PHENOL",
                CASRN="108-95-2",
                Name="Hydroxybenzene",
                Canonical_SMILES="Oc1ccccc1",
                Standard_InChIKey="ISWSIDIOOBJBQZ-UHFFFAOYSA-N",
                HeavyAtomCount="7",
            )
        ],
        COMMON_COLUMNS,
    )
    _write_csv(
        dsstox,
        [
            _common_row(
                CompoundID="DSSTox:DTXSID_CB",
                SourceDataset="DSSTox",
                SourceClass="CompTox_Chemicals_Dashboard",
                SourceFile="DSSToxCCDdump1.csv",
                DTXSID="DTXSID_CB",
                Name="Chlorobenzene",
                Canonical_SMILES="Clc1ccccc1",
                Standard_InChIKey="MVPPADPHJFYWMZ-UHFFFAOYSA-N",
                HeavyAtomCount="7",
            )
        ],
        COMMON_COLUMNS,
    )

    stats = merge_compounds(
        pesticides_csv=pesticides,
        pubchem_csv=pubchem,
        susdat_csv=susdat,
        dsstox_csv=dsstox,
        output_csv=out_csv,
        stats_json=stats_json,
    )

    assert stats.input_rows == 5
    assert stats.merged_rows == 3
    assert stats.duplicates_merged == 2
    assert stats.rows_with_multi_source_dataset == 1
    assert stats.rows_with_multi_source_class == 1
    assert stats_json.exists()

    rows = _read_csv(out_csv)
    assert list(rows[0].keys()) == MERGED_COLUMNS
    by_smiles = {row["Canonical_SMILES"]: row for row in rows}
    phenol = by_smiles["Oc1ccccc1"]
    assert phenol["MergeKeyType"] == "Standard_InChIKey"
    assert phenol["SourceRecordCount"] == "3"
    assert phenol["SourceDatasets"] == "PubChem;NORMAN_SusDat"
    assert set(phenol["SourceClasses"].split(";")) == {
        "PubChem pesticides query",
        "Preservatives",
        "S1",
    }
    assert phenol["DTXSID"] == "DTXSID_PHENOL"
    assert phenol["Norman_SusDat_ID"] == "NS001"
    assert set(phenol["Names"].split(";")) == {"Phenol", "Hydroxybenzene"}

    persisted = json.loads(stats_json.read_text(encoding="utf-8"))
    assert persisted["merged_rows"] == 3


def test_merge_susdat_pubchem_expanded_ps_preset(tmp_path):
    pubchem = tmp_path / "pubchem.csv"
    susdat = tmp_path / "susdat.csv"
    out_csv = tmp_path / "ps_seeds.csv"

    _write_csv(
        pubchem,
        [
            _common_row(
                CompoundID="PubChem:702",
                SourceDataset="PubChem",
                SourceClass="Analgesics",
                CID="702",
                Name="Ethanol",
                Canonical_SMILES="CCO",
            ),
            _common_row(
                CompoundID="PubChem:702",
                SourceDataset="PubChem",
                SourceClass="Preservatives",
                CID="702",
                Name="Ethanol",
                Canonical_SMILES="CCO",
            ),
        ],
        COMMON_COLUMNS,
    )
    _write_csv(
        susdat,
        [
            _common_row(
                CompoundID="NORMAN:NS002",
                SourceDataset="NORMAN_SusDat",
                SourceClass="S10",
                Norman_SusDat_ID="NS002",
                Name="Ethanol",
                Canonical_SMILES="CCO",
            ),
            _common_row(
                CompoundID="NORMAN:NS003",
                SourceDataset="NORMAN_SusDat",
                SourceClass="S10",
                Norman_SusDat_ID="NS003",
                Name="Benzene",
                Canonical_SMILES="c1ccccc1",
            ),
        ],
        COMMON_COLUMNS,
    )

    stats = merge_susdat_pubchem_expanded(
        pubchem_csv=pubchem,
        susdat_csv=susdat,
        output_csv=out_csv,
    )
    assert stats.input_rows == 4
    assert stats.merged_rows == 2
    assert stats.duplicates_merged == 2

    rows = _read_csv(out_csv)
    ethanol = next(r for r in rows if r["Canonical_SMILES"] == "CCO")
    assert ethanol["SourceRecordCount"] == "3"
    assert ethanol["SourceDatasets"] == "PubChem;NORMAN_SusDat"
    assert ethanol["SourceClasses"] == "Analgesics;Preservatives;S10"


def test_build_merged_record_falls_back_to_canonical_smiles_when_inchikey_unavailable(monkeypatch):
    monkeypatch.setattr(compound_merger, "_rdkit_inchikey", lambda _smi: "")
    rec = build_merged_record(
        {
            "CompoundID": "unit:1",
            "SourceDataset": "Unit",
            "SourceClass": "Fallback",
            "Canonical_SMILES": "CCO",
            "Standard_InChIKey": "",
        }
    )
    assert rec is not None
    assert rec["MergeKey"] == "CCO"
    assert rec["MergeKeyType"] == "Canonical_SMILES"
    assert rec["HeavyAtomCount"] == "3"
