"""Unit tests for envibiosynth.external_dataset_loader and envibiosynth.pesticide_loader."""

import csv
import json
from pathlib import Path

import pytest

pytest.importorskip("rdkit")

from envibiosynth.external_dataset_loader import (
    COMMON_COLUMNS,
    clean_external_dataset,
)
from envibiosynth.pesticide_loader import PESTICIDE_COLUMNS, load_pesticides


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict]:
    with open(path, "r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_pesticide_loader_cleans_salts_filters_inorganics_and_deduplicates(tmp_path):
    raw_json = tmp_path / "PubChem_compound_Pesticides.json"
    out_csv = tmp_path / "pesticides_cleaned.csv"

    payload = [
        {
            "cid": 2256,
            "cmpdname": "Atrazine",
            "smiles": "CCNc1nc(Cl)nc(NC(C)C)n1.[Na+]",
            "inchikey": "MXWJVTOOROXGIU-UHFFFAOYSA-N",
            "mf": "C8H14ClN5",
            "heavycnt": 14,
        },
        {
            "cid": 2256,
            "cmpdname": "Atrazine duplicate",
            "smiles": "CCNc1nc(Cl)nc(NC(C)C)n1",
            "inchikey": "MXWJVTOOROXGIU-UHFFFAOYSA-N",
            "mf": "C8H14ClN5",
            "heavycnt": 14,
        },
        {"cid": 1, "cmpdname": "Missing", "smiles": ""},
        {"cid": 2, "cmpdname": "Invalid", "smiles": "not_a_smiles"},
        {"cid": 3, "cmpdname": "Water", "smiles": "O"},
        {"cid": 4, "cmpdname": "IronComplex", "smiles": "[Fe]C"},
    ]
    raw_json.write_text(json.dumps(payload), encoding="utf-8")

    df = load_pesticides(json_path=raw_json, cache_path=out_csv, force_reload=True)
    assert list(df.columns) == PESTICIDE_COLUMNS
    assert len(df) == 1
    assert df.iloc[0]["Name"] == "Atrazine"
    assert "[Na+]" not in df.iloc[0]["Canonical_SMILES"]
    assert out_csv.exists()

    # Subsequent call loads directly from cache without re-reading JSON.
    raw_json.unlink()
    cached_df = load_pesticides(json_path=raw_json, cache_path=out_csv, force_reload=False)
    assert len(cached_df) == 1


def test_clean_pubchem_csv_preserves_classes_with_keep_duplicates(tmp_path):
    pubchem_dir = tmp_path / "pubchem_csvs"
    fields = [
        "Compound_CID",
        "Name",
        "IUPAC_Name",
        "Synonyms",
        "SMILES",
        "InChIKey",
        "Molecular_Formula",
        "Heavy_Atom_Count",
        "Molecular_Weight",
        "Monoisotopic_Mass",
        "Exact_Mass",
    ]
    row_ethanol = {
        "Compound_CID": "702",
        "Name": "Ethanol",
        "IUPAC_Name": "ethanol",
        "Synonyms": "Ethyl alcohol; 64-17-5; Alcohol",
        "SMILES": "OCC.[Na+]",
        "InChIKey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
        "Molecular_Formula": "C2H6O",
        "Heavy_Atom_Count": "3",
        "Molecular_Weight": "46.07",
        "Monoisotopic_Mass": "46.04186",
        "Exact_Mass": "46.04186",
    }
    _write_csv(
        pubchem_dir / "PubChem_compound_Analgesics.csv",
        [row_ethanol, {"Compound_CID": "999", "Name": "Salt", "SMILES": "[Na+].[Cl-]"}],
        fields,
    )
    _write_csv(
        pubchem_dir / "PubChem_compound_Preservatives.csv",
        [row_ethanol],
        fields,
    )

    out_csv = tmp_path / "pubchem_expanded.csv"
    stats_json = tmp_path / "pubchem_stats.json"
    stats = clean_external_dataset(
        dataset="pubchem_csv",
        input_dir=pubchem_dir,
        output_csv=out_csv,
        stats_json=stats_json,
        deduplicate=False,
    )

    assert stats.input_rows == 3
    assert stats.written_rows == 2
    assert stats.parse_fail == 1
    assert stats_json.exists()

    rows = _read_csv(out_csv)
    assert list(rows[0].keys()) == COMMON_COLUMNS
    assert {r["SourceClass"] for r in rows} == {"Analgesics", "Preservatives"}
    assert all(r["Canonical_SMILES"] == "CCO" for r in rows)
    assert all(r["CASRN"] == "64-17-5" for r in rows)
    assert all(r["Standard_InChIKey"] for r in rows)


def test_clean_susdat_deduplicates_and_extracts_provenance(tmp_path):
    susdat_csv = tmp_path / "susdat.csv"
    fields = [
        "Norman_SusDat_ID",
        "Name",
        "Name_IUPAC",
        "Source",
        "PubChem_CID",
        "DTXSID",
        "CAS_RN",
        "SMILES",
        "SMILES_Dashboard",
        "MS_Ready_SMILES",
        "StdInChIKey",
        "Molecular_Formula",
        "average_mass",
        "Monoiso_Mass",
    ]
    _write_csv(
        susdat_csv,
        [
            {
                "Norman_SusDat_ID": "NS00000001",
                "Name": "Phenol",
                "Name_IUPAC": "phenol",
                "Source": "S1;S2",
                "PubChem_CID": "996",
                "DTXSID": "DTXSID5021124",
                "CAS_RN": "108-95-2",
                "SMILES": "Oc1ccccc1",
                "StdInChIKey": "ISWSIDIOOBJBQZ-UHFFFAOYSA-N",
                "Molecular_Formula": "C6H6O",
                "average_mass": "94.11",
                "Monoiso_Mass": "94.04186",
            },
            {
                "Norman_SusDat_ID": "NS00000002",
                "Name": "Phenol duplicate",
                "Source": "S3",
                "SMILES": "c1ccc(O)cc1",
            },
            {
                "Norman_SusDat_ID": "NS00000003",
                "Name": "Missing SMILES",
                "Source": "S4",
                "SMILES": "NA",
            },
        ],
        fields,
    )

    out_csv = tmp_path / "susdat_cleaned.csv"
    stats = clean_external_dataset(
        dataset="susdat",
        input_path=susdat_csv,
        output_csv=out_csv,
        deduplicate=True,
    )

    assert stats.input_rows == 3
    assert stats.written_rows == 1
    assert stats.duplicate == 1
    assert stats.no_smiles == 1

    rows = _read_csv(out_csv)
    assert len(rows) == 1
    assert rows[0]["CompoundID"] == "NORMAN:NS00000001"
    assert rows[0]["SourceDataset"] == "NORMAN_SusDat"
    assert rows[0]["Canonical_SMILES"] == "Oc1ccccc1"
    assert rows[0]["HeavyAtomCount"] == "7"


def test_clean_dsstox_reads_numeric_shards_and_prefers_qsar_ready_smiles(tmp_path):
    dsstox_dir = tmp_path / "dsstox"
    fields = [
        "DTXSID",
        "DTXCID",
        "PREFERRED_NAME",
        "IUPAC_NAME",
        "CASRN",
        "SMILES",
        "QSAR_READY_SMILES",
        "MS_READY_SMILES",
        "INCHIKEY",
        "MOLECULAR_FORMULA",
        "AVERAGE_MASS",
        "MONOISOTOPIC_MASS",
    ]
    _write_csv(
        dsstox_dir / "DSSToxCCDdump2.csv",
        [
            {
                "DTXSID": "DTXSID2",
                "DTXCID": "DTXCID2",
                "PREFERRED_NAME": "Benzoic acid",
                "SMILES": "O=C(O)c1ccccc1.[Na+]",
                "QSAR_READY_SMILES": "O=C(O)c1ccccc1",
            }
        ],
        fields,
    )
    _write_csv(
        dsstox_dir / "DSSToxCCDdump1.csv",
        [
            {
                "DTXSID": "DTXSID1",
                "DTXCID": "DTXCID1",
                "PREFERRED_NAME": "Chlorobenzene",
                "SMILES": "Clc1ccccc1",
                "QSAR_READY_SMILES": "not_valid_smiles",
            }
        ],
        fields,
    )

    out_csv = tmp_path / "dsstox_cleaned.csv"
    stats = clean_external_dataset(
        dataset="dsstox",
        input_dir=dsstox_dir,
        output_csv=out_csv,
    )

    assert stats.written_rows == 2
    rows = _read_csv(out_csv)
    # Numeric shard order: dump1 before dump2.
    assert [r["DTXSID"] for r in rows] == ["DTXSID1", "DTXSID2"]
    assert rows[0]["Canonical_SMILES"] == "Clc1ccccc1"
    assert rows[1]["Canonical_SMILES"] == "O=C(O)c1ccccc1"


def test_missing_required_input_arguments_raise_value_error(tmp_path):
    with pytest.raises(ValueError, match="susdat"):
        clean_external_dataset(dataset="susdat", output_csv=tmp_path / "out.csv")
    with pytest.raises(ValueError, match="dsstox"):
        clean_external_dataset(dataset="dsstox", output_csv=tmp_path / "out.csv")
    with pytest.raises(ValueError, match="pubchem_csv"):
        clean_external_dataset(dataset="pubchem_csv", output_csv=tmp_path / "out.csv")
