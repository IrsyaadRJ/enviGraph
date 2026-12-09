"""Normalize and clean public seed datasets for the enviBioSynth pipeline.

Supported sources:
  - PubChem pesticide JSON export (``pubchem_json``)
  - PubChem web compound-query CSV exports (``pubchem_csv``)
  - NORMAN SusDat CSV (``susdat``)
  - EPA DSSTox / CompTox CCD dump CSV shards (``dsstox``)

The module writes cleaned, source-labeled compound CSV files that can be
merged with provenance preservation and passed to depth-1 generation.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

from envibiosynth.chem_utils import (
    count_heavy_atoms,
    get_largest_fragment,
    is_valid_organic,
    standardize_smiles,
)
from envibiosynth.pesticide_loader import load_pesticides

logger = logging.getLogger(__name__)
RDLogger.logger().setLevel(RDLogger.ERROR)
RDLogger.DisableLog("rdApp.*")


COMMON_COLUMNS = [
    "CompoundID",
    "SourceDataset",
    "SourceClass",
    "SourceAnnotation",
    "SourceFile",
    "SourceDatasets",
    "SourceFiles",
    "SourceIDs",
    "CID",
    "DTXSID",
    "DTXCID",
    "Norman_SusDat_ID",
    "Name",
    "IUPAC_Name",
    "CASRN",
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
    "SourceClasses",
]


CAS_RE = re.compile(r"\b\d{2,7}-\d{2}-\d\b")


@dataclass
class CleanStats:
    dataset: str
    input_rows: int = 0
    written_rows: int = 0
    no_smiles: int = 0
    parse_fail: int = 0
    inorganic: int = 0
    duplicate: int = 0


def _clean_text(value) -> str:
    """Return a normalized string, treating NA-ish values as empty."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.upper() in {"NA", "N/A", "NAN", "NONE", "NULL"}:
        return ""
    return text


def _first_nonempty(row: pd.Series, columns: list[str]) -> str:
    for col in columns:
        if col in row:
            value = _clean_text(row[col])
            if value:
                return value
    return ""


def _join_nonempty(values: Iterable[str]) -> str:
    """Join unique, non-empty values with semicolons, preserving first order."""
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = _clean_text(value)
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return ";".join(out)


def _pubchem_class_from_file(source_file: str) -> str:
    """Infer the PubChem query class label from a downloaded CSV filename."""
    stem = Path(source_file).stem
    prefix = "PubChem_compound_"
    if stem.startswith(prefix):
        stem = stem[len(prefix):]
    return stem.replace("_", " ").strip()


def _extract_casrn(text: str) -> str:
    """Extract the first CAS-like registry number from a synonym string."""
    value = _clean_text(text)
    if not value:
        return ""
    match = CAS_RE.search(value)
    return match.group(0) if match else ""


def _first_parseable_smiles(row: pd.Series, columns: list[str]) -> str:
    """Return the first RDKit-parseable SMILES candidate, else first non-empty."""
    first = ""
    for col in columns:
        if col not in row:
            continue
        value = _clean_text(row[col])
        if not value:
            continue
        if not first:
            first = value
        try:
            if Chem.MolFromSmiles(value) is not None:
                return value
        except Exception:
            continue
    return first


def _rdkit_inchikey(smiles: str) -> str:
    """Compute an InChIKey from canonical SMILES when RDKit InChI is available."""
    if not smiles:
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not hasattr(Chem, "MolToInchiKey"):
            return ""
        return Chem.MolToInchiKey(mol) or ""
    except Exception:
        return ""


def _numeric_file_sort_key(path: Path) -> tuple[str, int]:
    match = re.search(r"(\d+)$", path.stem)
    return (path.stem.rstrip("0123456789"), int(match.group(1)) if match else 0)


def iter_dsstox_files(input_dir: Path) -> list[Path]:
    """Return DSSTox CCD dump shards in numeric order."""
    files = sorted(input_dir.glob("DSSToxCCDdump*.csv"), key=_numeric_file_sort_key)
    if not files:
        raise FileNotFoundError(f"No DSSToxCCDdump*.csv files found in {input_dir}")
    return files


def normalize_dsstox_row(row: pd.Series, source_file: str) -> dict:
    """Map one DSSTox row into the common compound schema."""
    dtxsid = _clean_text(row.get("DTXSID", ""))
    dtxcid = _clean_text(row.get("DTXCID", ""))
    name = _clean_text(row.get("PREFERRED_NAME", ""))
    source_id = dtxsid or dtxcid or _clean_text(row.get("INCHIKEY", ""))
    structure_smiles = _first_parseable_smiles(
        row,
        ["QSAR_READY_SMILES", "SMILES", "MS_READY_SMILES"],
    )

    return {
        "CompoundID": f"DSSTox:{source_id}" if source_id else "",
        "SourceDataset": "DSSTox",
        "SourceClass": "CompTox_Chemicals_Dashboard",
        "SourceAnnotation": "",
        "SourceFile": source_file,
        "SourceDatasets": "DSSTox",
        "SourceFiles": source_file,
        "SourceIDs": f"DSSTox:{source_id}" if source_id else "",
        "CID": "",
        "DTXSID": dtxsid,
        "DTXCID": dtxcid,
        "Norman_SusDat_ID": "",
        "Name": name,
        "IUPAC_Name": _clean_text(row.get("IUPAC_NAME", "")),
        "CASRN": _clean_text(row.get("CASRN", "")),
        "Original_SMILES": _clean_text(row.get("SMILES", "")),
        "Structure_SMILES": structure_smiles,
        "QSAR_READY_SMILES": _clean_text(row.get("QSAR_READY_SMILES", "")),
        "MS_READY_SMILES": _clean_text(row.get("MS_READY_SMILES", "")),
        "Canonical_SMILES": "",
        "Original_InChIKey": _clean_text(row.get("INCHIKEY", "")),
        "Standard_InChIKey": "",
        "MolecularFormula": _clean_text(row.get("MOLECULAR_FORMULA", "")),
        "HeavyAtomCount": "",
        "AverageMass": _clean_text(row.get("AVERAGE_MASS", "")),
        "MonoisotopicMass": _clean_text(row.get("MONOISOTOPIC_MASS", "")),
        "SourceClasses": "CompTox_Chemicals_Dashboard",
    }


def normalize_susdat_row(row: pd.Series, source_file: str) -> dict:
    """Map one NORMAN SusDat row into the common compound schema."""
    norman_id = _clean_text(row.get("Norman_SusDat_ID", ""))
    name = _first_nonempty(
        row,
        ["Name", "Name_Dashboard", "Name_ChemSpider", "Name_IUPAC"],
    )
    source = _clean_text(row.get("Source", ""))
    structure_smiles = _first_parseable_smiles(
        row,
        ["SMILES", "SMILES_Dashboard", "MS_Ready_SMILES"],
    )

    return {
        "CompoundID": f"NORMAN:{norman_id}" if norman_id else "",
        "SourceDataset": "NORMAN_SusDat",
        "SourceClass": source,
        "SourceAnnotation": source,
        "SourceFile": source_file,
        "SourceDatasets": "NORMAN_SusDat",
        "SourceFiles": source_file,
        "SourceIDs": f"NORMAN:{norman_id}" if norman_id else "",
        "CID": _clean_text(row.get("PubChem_CID", "")),
        "DTXSID": _clean_text(row.get("DTXSID", "")),
        "DTXCID": "",
        "Norman_SusDat_ID": norman_id,
        "Name": name,
        "IUPAC_Name": _clean_text(row.get("Name_IUPAC", "")),
        "CASRN": _first_nonempty(
            row,
            ["CAS_RN", "CAS_RN_Dashboard", "CAS_RN_PubChem", "CAS_RN_Cactus"],
        ),
        "Original_SMILES": _clean_text(row.get("SMILES", "")),
        "Structure_SMILES": structure_smiles,
        "QSAR_READY_SMILES": "",
        "MS_READY_SMILES": _clean_text(row.get("MS_Ready_SMILES", "")),
        "Canonical_SMILES": "",
        "Original_InChIKey": _first_nonempty(
            row,
            ["StdInChIKey", "MS_Ready_StdInChIKey"],
        ),
        "Standard_InChIKey": "",
        "MolecularFormula": _clean_text(row.get("Molecular_Formula", "")),
        "HeavyAtomCount": "",
        "AverageMass": _clean_text(row.get("average_mass", "")),
        "MonoisotopicMass": _clean_text(row.get("Monoiso_Mass", "")),
        "SourceClasses": source,
    }


def normalize_pubchem_csv_row(row: pd.Series, source_file: str) -> dict:
    """Map one PubChem web CSV export row into the common compound schema."""
    cid = _clean_text(row.get("Compound_CID", ""))
    source_class = _pubchem_class_from_file(source_file)
    compound_id = f"PubChem:{cid}" if cid else ""

    return {
        "CompoundID": compound_id,
        "SourceDataset": "PubChem",
        "SourceClass": source_class,
        "SourceAnnotation": f"PubChem query: {source_class}",
        "SourceFile": source_file,
        "SourceDatasets": "PubChem",
        "SourceFiles": source_file,
        "SourceIDs": compound_id,
        "CID": cid,
        "DTXSID": "",
        "DTXCID": "",
        "Norman_SusDat_ID": "",
        "Name": _clean_text(row.get("Name", "")),
        "IUPAC_Name": _clean_text(row.get("IUPAC_Name", "")),
        "CASRN": _extract_casrn(row.get("Synonyms", "")),
        "Original_SMILES": _clean_text(row.get("SMILES", "")),
        "Structure_SMILES": _clean_text(row.get("SMILES", "")),
        "QSAR_READY_SMILES": "",
        "MS_READY_SMILES": "",
        "Canonical_SMILES": "",
        "Original_InChIKey": _clean_text(row.get("InChIKey", "")),
        "Standard_InChIKey": "",
        "MolecularFormula": _clean_text(row.get("Molecular_Formula", "")),
        "HeavyAtomCount": _clean_text(row.get("Heavy_Atom_Count", "")),
        "AverageMass": _clean_text(row.get("Molecular_Weight", "")),
        "MonoisotopicMass": _join_nonempty(
            [
                _clean_text(row.get("Monoisotopic_Mass", "")),
                _clean_text(row.get("Exact_Mass", "")),
            ]
        ),
        "SourceClasses": source_class,
    }


def clean_normalized_record(
    record: dict,
    seen_keys: set[str],
    stats: CleanStats,
    deduplicate: bool = True,
) -> Optional[dict]:
    """Clean a normalized source record using the core chemistry rules."""
    stats.input_rows += 1
    smiles = _clean_text(record.get("Structure_SMILES", ""))
    if not smiles:
        stats.no_smiles += 1
        return None

    largest = get_largest_fragment(smiles)
    if largest is None:
        stats.parse_fail += 1
        return None

    canonical = standardize_smiles(largest)
    if canonical is None:
        stats.parse_fail += 1
        return None

    if not is_valid_organic(canonical):
        stats.inorganic += 1
        return None

    standard_inchikey = _rdkit_inchikey(canonical) or _clean_text(
        record.get("Original_InChIKey", "")
    )
    dedup_key = standard_inchikey or canonical
    if deduplicate and dedup_key in seen_keys:
        stats.duplicate += 1
        return None
    if deduplicate:
        seen_keys.add(dedup_key)

    record["Canonical_SMILES"] = canonical
    record["Standard_InChIKey"] = standard_inchikey
    record["HeavyAtomCount"] = str(count_heavy_atoms(canonical))
    stats.written_rows += 1
    return {col: record.get(col, "") for col in COMMON_COLUMNS}


def iter_normalized_records(
    dataset: str,
    input_path: Optional[Path] = None,
    input_dir: Optional[Path] = None,
    chunksize: int = 50000,
) -> Iterator[dict]:
    """Yield normalized, uncleaned records for one supported external dataset."""
    dataset = dataset.lower()
    if dataset == "susdat":
        if input_path is None:
            raise ValueError(
                "Dataset 'susdat' requires --input pointing to the NORMAN SusDat CSV file."
            )
        for chunk in pd.read_csv(input_path, dtype=str, chunksize=chunksize, low_memory=False):
            for _, row in chunk.iterrows():
                yield normalize_susdat_row(row, input_path.name)
        return

    if dataset == "dsstox":
        if input_dir is None:
            raise ValueError(
                "Dataset 'dsstox' requires --input-dir containing DSSToxCCDdump*.csv shards."
            )
        for path in iter_dsstox_files(input_dir):
            logger.info("Reading %s", path)
            for chunk in pd.read_csv(path, dtype=str, chunksize=chunksize, low_memory=False):
                for _, row in chunk.iterrows():
                    yield normalize_dsstox_row(row, path.name)
        return

    if dataset == "pubchem_csv":
        paths: list[Path]
        if input_path is not None:
            paths = [input_path]
        elif input_dir is not None:
            paths = sorted(input_dir.glob("PubChem_compound_*.csv"))
            if not paths:
                raise FileNotFoundError(f"No PubChem_compound_*.csv files found in {input_dir}")
        else:
            raise ValueError(
                "Dataset 'pubchem_csv' requires --input (single CSV) or --input-dir "
                "(directory containing PubChem_compound_*.csv exports)."
            )

        for path in paths:
            logger.info("Reading %s", path)
            for chunk in pd.read_csv(path, dtype=str, chunksize=chunksize, low_memory=False):
                for _, row in chunk.iterrows():
                    yield normalize_pubchem_csv_row(row, path.name)
        return

    raise ValueError(f"Unsupported dataset: {dataset}")


def clean_external_dataset(
    dataset: str,
    output_csv: Path,
    input_path: Optional[Path] = None,
    input_dir: Optional[Path] = None,
    chunksize: int = 50000,
    limit: Optional[int] = None,
    stats_json: Optional[Path] = None,
    deduplicate: bool = True,
) -> CleanStats:
    """Normalize, clean, deduplicate, and write an external dataset to CSV.

    Args:
        dataset: ``"pubchem_csv"``, ``"susdat"``, or ``"dsstox"``.
        output_csv: Output path for cleaned records.
        input_path: CSV path for SusDat or a single PubChem CSV export.
        input_dir: Directory containing DSSTox shards or PubChem CSV exports.
        chunksize: pandas chunk size.
        limit: Optional max number of source rows to inspect.
        stats_json: Optional path for a JSON stats summary.
        deduplicate: Drop repeated canonical structures within this output.
    """
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    stats = CleanStats(dataset=dataset)
    seen_keys: set[str] = set()

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COMMON_COLUMNS)
        writer.writeheader()

        for record in iter_normalized_records(
            dataset=dataset,
            input_path=input_path,
            input_dir=input_dir,
            chunksize=chunksize,
        ):
            if limit is not None and stats.input_rows >= limit:
                break
            cleaned = clean_normalized_record(
                record,
                seen_keys,
                stats,
                deduplicate=deduplicate,
            )
            if cleaned is not None:
                writer.writerow(cleaned)

    logger.info("Wrote %s cleaned rows to %s", stats.written_rows, output_csv)
    logger.info("Stats: %s", asdict(stats))

    if stats_json is not None:
        stats_json = Path(stats_json)
        stats_json.parent.mkdir(parents=True, exist_ok=True)
        with open(stats_json, "w", encoding="utf-8") as f:
            json.dump(asdict(stats), f, indent=2)

    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean PubChem, NORMAN SusDat, or DSSTox seed exports into a shared schema",
    )
    parser.add_argument(
        "--dataset",
        choices=["pubchem_json", "pubchem_csv", "susdat", "dsstox"],
        required=True,
        help="Public seed dataset format to clean",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input file path (required for pubchem_json and susdat; optional for pubchem_csv)",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Input directory (required for dsstox; optional for pubchem_csv)",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output cleaned CSV path")
    parser.add_argument("--stats-json", type=Path, default=None, help="Optional stats JSON output")
    parser.add_argument("--chunksize", type=int, default=50000, help="pandas CSV read chunk size")
    parser.add_argument("--limit", type=int, default=None, help="Optional source-row limit")
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help=(
            "Keep repeated canonical structures in the cleaned output. "
            "Useful for PubChem query-class exports so the merger can "
            "preserve every source class."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    if args.dataset == "pubchem_json":
        if args.input is None:
            raise ValueError("Dataset 'pubchem_json' requires --input pointing to the JSON file.")
        df = load_pesticides(
            json_path=args.input,
            cache_path=args.output,
            force_reload=True,
        )
        summary = {"dataset": "pubchem_json", "written_rows": len(df), "output": str(args.output)}
        if args.stats_json is not None:
            args.stats_json.parent.mkdir(parents=True, exist_ok=True)
            args.stats_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return

    stats = clean_external_dataset(
        dataset=args.dataset,
        input_path=args.input,
        input_dir=args.input_dir,
        output_csv=args.output,
        chunksize=args.chunksize,
        limit=args.limit,
        stats_json=args.stats_json,
        deduplicate=not args.keep_duplicates,
    )
    print(json.dumps(asdict(stats), indent=2))


if __name__ == "__main__":
    main()
