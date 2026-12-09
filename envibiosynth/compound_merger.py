"""Merge cleaned seed datasets into one provenance-preserving compound table.

Supports both study seed mixtures:
  - ``psd`` (4 sources): PubChem pesticides JSON, expanded PubChem CSVs,
    NORMAN SusDat, and EPA DSSTox.
  - ``ps`` (2 sources): expanded PubChem CSVs and NORMAN SusDat.

The merged table remains directly compatible with the pathway and depth-1
generators via ``CID``, ``Name``, and ``Canonical_SMILES`` while preserving
cross-source provenance in semicolon-delimited aggregate columns.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sqlite3
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator, Optional

from rdkit import RDLogger

from envibiosynth import config
from envibiosynth.chem_utils import count_heavy_atoms
from envibiosynth.external_dataset_loader import _clean_text, _rdkit_inchikey

logger = logging.getLogger(__name__)
RDLogger.logger().setLevel(RDLogger.ERROR)
RDLogger.DisableLog("rdApp.*")


MERGED_COLUMNS = [
    "MergeKey",
    "MergeKeyType",
    "CompoundID",
    "SourceDataset",
    "SourceClass",
    "SourceAnnotation",
    "SourceFile",
    "SourceDatasets",
    "SourceClasses",
    "SourceFiles",
    "SourceIDs",
    "SourceRecordCount",
    "CID",
    "CIDs",
    "DTXSID",
    "DTXSIDs",
    "DTXCID",
    "DTXCIDs",
    "Norman_SusDat_ID",
    "Norman_SusDat_IDs",
    "Name",
    "Names",
    "IUPAC_Name",
    "CASRN",
    "CASRNs",
    "Original_SMILES",
    "Structure_SMILES",
    "QSAR_READY_SMILES",
    "MS_READY_SMILES",
    "Canonical_SMILES",
    "Original_InChIKey",
    "Standard_InChIKey",
    "MolecularFormula",
    "HeavyAtomCount",
    "AverageMass",
    "MonoisotopicMass",
]


@dataclass
class MergeStats:
    input_rows: int = 0
    merged_rows: int = 0
    duplicates_merged: int = 0
    rows_with_multi_source_dataset: int = 0
    rows_with_multi_source_class: int = 0
    input_rows_by_source: dict[str, int] = field(default_factory=dict)
    merged_memberships_by_dataset: dict[str, int] = field(default_factory=dict)
    merged_memberships_by_class: dict[str, int] = field(default_factory=dict)
    source_files: list[str] = field(default_factory=list)


def _split_agg(value: str) -> list[str]:
    text = _clean_text(value)
    if not text:
        return []
    return [part.strip() for part in text.split(";") if part.strip()]


def _merge_values(*values: str) -> str:
    seen: set[str] = set()
    merged: list[str] = []
    for value in values:
        for part in _split_agg(value):
            if part not in seen:
                seen.add(part)
                merged.append(part)
    return ";".join(merged)


def _first_nonempty(*values: str) -> str:
    for value in values:
        text = _clean_text(value)
        if text:
            return text
    return ""


def _source_id(record: dict) -> str:
    compound_id = _clean_text(record.get("CompoundID", ""))
    if compound_id:
        return compound_id
    for prefix, column in [
        ("PubChem", "CID"),
        ("DSSTox", "DTXSID"),
        ("DSSToxCID", "DTXCID"),
        ("NORMAN", "Norman_SusDat_ID"),
    ]:
        value = _clean_text(record.get(column, ""))
        if value:
            return f"{prefix}:{value}"
    return ""


def normalize_legacy_pesticide(row: dict) -> dict:
    """Convert cleaned PubChem pesticide JSON rows into the common schema."""
    cid = _clean_text(row.get("CID", ""))
    canonical = _clean_text(row.get("Canonical_SMILES", ""))
    standard_inchikey = _rdkit_inchikey(canonical) or _clean_text(row.get("InChIKey", ""))
    compound_id = f"PubChem:{cid}" if cid else ""
    source_file = "PubChem_compound_Pesticides.json"

    return {
        "CompoundID": compound_id,
        "SourceDataset": "PubChem",
        "SourceClass": "PubChem pesticides query",
        "SourceAnnotation": "PubChem query: pesticides",
        "SourceFile": source_file,
        "SourceDatasets": "PubChem",
        "SourceFiles": source_file,
        "SourceIDs": compound_id,
        "CID": cid,
        "DTXSID": "",
        "DTXCID": "",
        "Norman_SusDat_ID": "",
        "Name": _clean_text(row.get("Name", "")),
        "IUPAC_Name": "",
        "CASRN": "",
        "Original_SMILES": _clean_text(row.get("Original_SMILES", "")),
        "Structure_SMILES": canonical,
        "QSAR_READY_SMILES": "",
        "MS_READY_SMILES": "",
        "Canonical_SMILES": canonical,
        "Original_InChIKey": _clean_text(row.get("InChIKey", "")),
        "Standard_InChIKey": standard_inchikey,
        "MolecularFormula": _clean_text(row.get("MolecularFormula", "")),
        "HeavyAtomCount": _clean_text(row.get("HeavyAtomCount", "")),
        "AverageMass": "",
        "MonoisotopicMass": "",
        "SourceClasses": "PubChem pesticides query",
    }


def normalize_common_cleaned(row: dict) -> dict:
    """Fill missing aggregate provenance fields from a cleaned common row."""
    source_dataset = _clean_text(row.get("SourceDataset", ""))
    source_class = _clean_text(row.get("SourceClass", ""))
    source_file = _clean_text(row.get("SourceFile", ""))
    source_id = _source_id(row)

    normalized = dict(row)
    normalized["SourceDatasets"] = _first_nonempty(
        row.get("SourceDatasets", ""),
        source_dataset,
    )
    normalized["SourceFiles"] = _first_nonempty(row.get("SourceFiles", ""), source_file)
    normalized["SourceIDs"] = _first_nonempty(row.get("SourceIDs", ""), source_id)
    normalized["SourceClasses"] = _first_nonempty(
        row.get("SourceClasses", ""),
        source_class,
    )
    return normalized


def build_merged_record(record: dict) -> Optional[dict]:
    canonical = _clean_text(record.get("Canonical_SMILES", ""))
    if not canonical:
        return None

    standard_inchikey = _clean_text(record.get("Standard_InChIKey", "")) or _rdkit_inchikey(canonical)
    merge_key = standard_inchikey or canonical
    merge_key_type = "Standard_InChIKey" if standard_inchikey else "Canonical_SMILES"

    source_dataset = _clean_text(record.get("SourceDataset", ""))
    source_class = _clean_text(record.get("SourceClass", ""))
    source_file = _clean_text(record.get("SourceFile", ""))
    source_id = _source_id(record)
    heavy_atoms = _clean_text(record.get("HeavyAtomCount", ""))
    if not heavy_atoms:
        heavy_atoms = str(count_heavy_atoms(canonical))

    merged = {
        "MergeKey": merge_key,
        "MergeKeyType": merge_key_type,
        "CompoundID": _clean_text(record.get("CompoundID", "")),
        "SourceDataset": source_dataset,
        "SourceClass": source_class,
        "SourceAnnotation": _clean_text(record.get("SourceAnnotation", "")),
        "SourceFile": source_file,
        "SourceDatasets": _merge_values(record.get("SourceDatasets", ""), source_dataset),
        "SourceClasses": _merge_values(record.get("SourceClasses", ""), source_class),
        "SourceFiles": _merge_values(record.get("SourceFiles", ""), source_file),
        "SourceIDs": _merge_values(record.get("SourceIDs", ""), source_id),
        "SourceRecordCount": "1",
        "CID": _clean_text(record.get("CID", "")),
        "CIDs": _merge_values(record.get("CID", "")),
        "DTXSID": _clean_text(record.get("DTXSID", "")),
        "DTXSIDs": _merge_values(record.get("DTXSID", "")),
        "DTXCID": _clean_text(record.get("DTXCID", "")),
        "DTXCIDs": _merge_values(record.get("DTXCID", "")),
        "Norman_SusDat_ID": _clean_text(record.get("Norman_SusDat_ID", "")),
        "Norman_SusDat_IDs": _merge_values(record.get("Norman_SusDat_ID", "")),
        "Name": _clean_text(record.get("Name", "")),
        "Names": _merge_values(record.get("Name", "")),
        "IUPAC_Name": _clean_text(record.get("IUPAC_Name", "")),
        "CASRN": _clean_text(record.get("CASRN", "")),
        "CASRNs": _merge_values(record.get("CASRN", "")),
        "Original_SMILES": _clean_text(record.get("Original_SMILES", "")),
        "Structure_SMILES": _clean_text(record.get("Structure_SMILES", "")),
        "QSAR_READY_SMILES": _clean_text(record.get("QSAR_READY_SMILES", "")),
        "MS_READY_SMILES": _clean_text(record.get("MS_READY_SMILES", "")),
        "Canonical_SMILES": canonical,
        "Original_InChIKey": _clean_text(record.get("Original_InChIKey", "")),
        "Standard_InChIKey": standard_inchikey,
        "MolecularFormula": _clean_text(record.get("MolecularFormula", "")),
        "HeavyAtomCount": heavy_atoms,
        "AverageMass": _clean_text(record.get("AverageMass", "")),
        "MonoisotopicMass": _clean_text(record.get("MonoisotopicMass", "")),
    }
    return {col: merged.get(col, "") for col in MERGED_COLUMNS}


def iter_csv_rows(path: Path) -> Iterator[dict]:
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield row


def create_table(conn: sqlite3.Connection) -> None:
    definitions = []
    for col in MERGED_COLUMNS:
        if col == "MergeKey":
            definitions.append(f'"{col}" TEXT PRIMARY KEY')
        else:
            definitions.append(f'"{col}" TEXT')
    conn.execute(f'CREATE TABLE compounds ({", ".join(definitions)})')


def insert_or_merge(conn: sqlite3.Connection, record: dict) -> bool:
    placeholders = ", ".join(["?"] * len(MERGED_COLUMNS))
    columns = ", ".join(f'"{col}"' for col in MERGED_COLUMNS)
    values = [record[col] for col in MERGED_COLUMNS]
    cursor = conn.execute(
        f"INSERT OR IGNORE INTO compounds ({columns}) VALUES ({placeholders})",
        values,
    )
    if cursor.rowcount == 1:
        return True

    existing_row = conn.execute(
        "SELECT * FROM compounds WHERE MergeKey = ?",
        (record["MergeKey"],),
    ).fetchone()
    existing = {col: existing_row[col] for col in MERGED_COLUMNS}

    merged = dict(existing)
    merged["SourceRecordCount"] = str(
        int(existing.get("SourceRecordCount") or "1") + 1
    )

    aggregate_cols = {
        "SourceDatasets",
        "SourceClasses",
        "SourceFiles",
        "SourceIDs",
        "CIDs",
        "DTXSIDs",
        "DTXCIDs",
        "Norman_SusDat_IDs",
        "CASRNs",
        "Names",
    }
    for col in aggregate_cols:
        merged[col] = _merge_values(existing.get(col, ""), record.get(col, ""))

    skip_cols = {"MergeKey", "MergeKeyType", "SourceRecordCount", *aggregate_cols}
    for col in MERGED_COLUMNS:
        if col in skip_cols:
            continue
        merged[col] = _first_nonempty(existing.get(col, ""), record.get(col, ""))

    set_clause = ", ".join(f'"{col}" = ?' for col in MERGED_COLUMNS if col != "MergeKey")
    update_values = [merged[col] for col in MERGED_COLUMNS if col != "MergeKey"]
    update_values.append(record["MergeKey"])
    conn.execute(f"UPDATE compounds SET {set_clause} WHERE MergeKey = ?", update_values)
    return False


def add_source(
    conn: sqlite3.Connection,
    path: Path,
    source_label: str,
    legacy_pesticides: bool,
    stats: MergeStats,
    commit_every: int = 50000,
) -> None:
    if not path.exists():
        raise FileNotFoundError(path)

    logger.info("Merging %s from %s", source_label, path)
    source_rows = 0
    inserted = 0

    for row in iter_csv_rows(path):
        common = normalize_legacy_pesticide(row) if legacy_pesticides else normalize_common_cleaned(row)
        merged = build_merged_record(common)
        if merged is None:
            continue

        stats.input_rows += 1
        source_rows += 1
        if insert_or_merge(conn, merged):
            inserted += 1

        if stats.input_rows % commit_every == 0:
            conn.commit()
            logger.info("  processed %s rows", stats.input_rows)

    conn.commit()
    stats.input_rows_by_source[source_label] = source_rows
    stats.source_files.append(str(path))
    logger.info("  %s rows processed, %s new structures inserted", source_rows, inserted)


def write_output_and_stats(
    conn: sqlite3.Connection,
    output_csv: Path,
    stats_json: Optional[Path],
    stats: MergeStats,
) -> MergeStats:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    conn.row_factory = sqlite3.Row

    dataset_memberships: Counter[str] = Counter()
    class_memberships: Counter[str] = Counter()

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MERGED_COLUMNS)
        writer.writeheader()
        for row in conn.execute("SELECT * FROM compounds ORDER BY rowid"):
            record = {col: row[col] for col in MERGED_COLUMNS}
            writer.writerow(record)
            stats.merged_rows += 1

            datasets = _split_agg(record["SourceDatasets"])
            classes = _split_agg(record["SourceClasses"])
            if len(datasets) > 1:
                stats.rows_with_multi_source_dataset += 1
            if len(classes) > 1:
                stats.rows_with_multi_source_class += 1
            dataset_memberships.update(datasets)
            class_memberships.update(classes)

    stats.duplicates_merged = stats.input_rows - stats.merged_rows
    stats.merged_memberships_by_dataset = dict(sorted(dataset_memberships.items()))
    stats.merged_memberships_by_class = dict(sorted(class_memberships.items()))

    if stats_json is not None:
        stats_json.parent.mkdir(parents=True, exist_ok=True)
        with open(stats_json, "w", encoding="utf-8") as f:
            json.dump(asdict(stats), f, indent=2)

    return stats


def _run_merge(
    sources: list[tuple[Path, str, bool]],
    output_csv: Path,
    stats_json: Optional[Path] = None,
    sqlite_path: Optional[Path] = None,
) -> MergeStats:
    stats = MergeStats()

    def run(db_path: Path) -> MergeStats:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode = OFF")
            conn.execute("PRAGMA synchronous = OFF")
            conn.execute("PRAGMA temp_store = MEMORY")
            create_table(conn)
            for path, source_label, legacy_pesticides in sources:
                add_source(conn, Path(path), source_label, legacy_pesticides, stats)
            return write_output_and_stats(conn, Path(output_csv), stats_json, stats)
        finally:
            conn.close()

    if sqlite_path is not None:
        sqlite_path = Path(sqlite_path)
        if sqlite_path.exists():
            raise FileExistsError(f"SQLite path already exists: {sqlite_path}")
        sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        return run(sqlite_path)

    with tempfile.TemporaryDirectory(prefix="compound_merge_") as temp_dir:
        return run(Path(temp_dir) / "compound_merge.sqlite")


def merge_compounds(
    pesticides_csv: Path,
    pubchem_csv: Path,
    susdat_csv: Path,
    dsstox_csv: Path,
    output_csv: Path,
    stats_json: Optional[Path] = None,
    sqlite_path: Optional[Path] = None,
) -> MergeStats:
    """Merge all four PSD seed tables (pesticides, PubChem, SusDat, DSSTox)."""
    return _run_merge(
        sources=[
            (pesticides_csv, "pubchem_pesticides", True),
            (pubchem_csv, "pubchem_expanded", False),
            (susdat_csv, "susdat", False),
            (dsstox_csv, "dsstox", False),
        ],
        output_csv=output_csv,
        stats_json=stats_json,
        sqlite_path=sqlite_path,
    )


merge_compound_sources = merge_compounds


def merge_susdat_pubchem_expanded(
    pubchem_csv: Path,
    susdat_csv: Path,
    output_csv: Path,
    stats_json: Optional[Path] = None,
    sqlite_path: Optional[Path] = None,
) -> MergeStats:
    """Merge the PS seed tables (expanded PubChem and NORMAN SusDat)."""
    return _run_merge(
        sources=[
            (pubchem_csv, "pubchem_expanded", False),
            (susdat_csv, "susdat", False),
        ],
        output_csv=output_csv,
        stats_json=stats_json,
        sqlite_path=sqlite_path,
    )


merge_pubchem_expanded_and_susdat = merge_susdat_pubchem_expanded


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge cleaned compound seed tables with provenance preservation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--preset",
        choices=["psd", "ps"],
        default="psd",
        help="Seed mixture preset: 'psd' (all 4 sources) or 'ps' (expanded PubChem + SusDat)",
    )
    parser.add_argument(
        "--pesticides",
        type=Path,
        default=config.CLEANED_PESTICIDES_PATH,
        help="Cleaned PubChem pesticides CSV (used for --preset psd)",
    )
    parser.add_argument(
        "--pubchem",
        type=Path,
        default=config.DATA_DIR / "compounds_cleaned_pubchem_expanded.csv",
        help="Cleaned expanded PubChem CSV",
    )
    parser.add_argument(
        "--susdat",
        type=Path,
        default=config.DATA_DIR / "compounds_cleaned_susdat.csv",
        help="Cleaned NORMAN SusDat CSV",
    )
    parser.add_argument(
        "--dsstox",
        type=Path,
        default=config.DATA_DIR / "compounds_cleaned_dsstox.csv",
        help="Cleaned DSSTox CSV (used for --preset psd)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Merged output CSV (defaults by preset under data/)",
    )
    parser.add_argument("--stats-json", type=Path, default=None, help="Optional stats JSON")
    parser.add_argument(
        "--sqlite-path",
        type=Path,
        default=None,
        help="Optional persistent SQLite scratch database (must not already exist)",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> MergeStats:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.preset == "ps":
        output_csv = args.output or (config.DATA_DIR / "compounds_cleaned_susdat_pubchem_expanded.csv")
        stats = merge_susdat_pubchem_expanded(
            pubchem_csv=args.pubchem,
            susdat_csv=args.susdat,
            output_csv=output_csv,
            stats_json=args.stats_json,
            sqlite_path=args.sqlite_path,
        )
    else:
        output_csv = args.output or (config.DATA_DIR / "compounds_cleaned_xenobiotics_v1.csv")
        stats = merge_compounds(
            pesticides_csv=args.pesticides,
            pubchem_csv=args.pubchem,
            susdat_csv=args.susdat,
            dsstox_csv=args.dsstox,
            output_csv=output_csv,
            stats_json=args.stats_json,
            sqlite_path=args.sqlite_path,
        )

    print(json.dumps(asdict(stats), indent=2, sort_keys=True))
    return stats


if __name__ == "__main__":
    main()
