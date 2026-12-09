"""Load, clean, and standardize the PubChem pesticide JSON export."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from tqdm import tqdm

from envibiosynth import config
from envibiosynth.chem_utils import (
    count_heavy_atoms,
    get_largest_fragment,
    is_valid_organic,
    standardize_smiles,
)

logger = logging.getLogger(__name__)

PESTICIDE_COLUMNS = [
    "CID",
    "Name",
    "Original_SMILES",
    "Canonical_SMILES",
    "InChIKey",
    "MolecularFormula",
    "HeavyAtomCount",
]


def load_pesticides(
    json_path: Optional[Path] = None,
    cache_path: Optional[Path] = None,
    force_reload: bool = False,
) -> pd.DataFrame:
    """Load pesticides from a PubChem JSON export and return a cleaned DataFrame.

    If a cached CSV exists at ``cache_path`` and ``force_reload`` is False,
    loads directly from the cache.

    Args:
        json_path: Path to the PubChem pesticides JSON export.
        cache_path: Path for the cleaned CSV output/cache.
        force_reload: If True, re-process from JSON even if cache exists.

    Returns:
        DataFrame with columns ``PESTICIDE_COLUMNS``.
    """
    json_path = Path(json_path) if json_path is not None else config.PESTICIDE_JSON_PATH
    cache_path = Path(cache_path) if cache_path is not None else config.CLEANED_PESTICIDES_PATH

    if not force_reload and cache_path.exists():
        logger.info("Loading cached pesticides from %s", cache_path)
        return pd.read_csv(cache_path)

    logger.info("Loading pesticides from %s", json_path)
    with open(json_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    logger.info("Raw entries: %s", len(raw_data))

    records = []
    skipped = {"no_smiles": 0, "parse_fail": 0, "inorganic": 0, "duplicate": 0}
    seen_inchikeys: set[str] = set()

    for entry in tqdm(raw_data, desc="Processing pesticides"):
        cid = str(entry.get("cid", ""))
        name = entry.get("cmpdname", "")
        smiles = entry.get("smiles", "")
        inchikey = entry.get("inchikey", "")
        formula = entry.get("mf", "")
        heavy_cnt = entry.get("heavycnt", "")

        if not smiles:
            skipped["no_smiles"] += 1
            continue

        cleaned_smiles = get_largest_fragment(smiles)
        if cleaned_smiles is None:
            skipped["parse_fail"] += 1
            continue

        canonical = standardize_smiles(cleaned_smiles)
        if canonical is None:
            skipped["parse_fail"] += 1
            continue

        if not is_valid_organic(canonical):
            skipped["inorganic"] += 1
            continue

        dedup_key = inchikey if inchikey else canonical
        if dedup_key in seen_inchikeys:
            skipped["duplicate"] += 1
            continue
        seen_inchikeys.add(dedup_key)

        try:
            ha_count = int(heavy_cnt) if heavy_cnt else count_heavy_atoms(canonical)
        except (ValueError, TypeError):
            ha_count = count_heavy_atoms(canonical)

        records.append(
            {
                "CID": cid,
                "Name": name,
                "Original_SMILES": smiles,
                "Canonical_SMILES": canonical,
                "InChIKey": inchikey,
                "MolecularFormula": formula,
                "HeavyAtomCount": ha_count,
            }
        )

    df = pd.DataFrame(records, columns=PESTICIDE_COLUMNS)

    logger.info("Cleaned pesticides: %s", len(df))
    logger.info("Skipped — no SMILES: %s", skipped["no_smiles"])
    logger.info("Skipped — parse failures: %s", skipped["parse_fail"])
    logger.info("Skipped — inorganic: %s", skipped["inorganic"])
    logger.info("Skipped — duplicates: %s", skipped["duplicate"])

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    logger.info("Cached to %s", cache_path)

    return df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean and standardize a PubChem pesticide JSON export",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=config.PESTICIDE_JSON_PATH,
        help="Path to PubChem pesticides JSON export",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.CLEANED_PESTICIDES_PATH,
        help="Output path for the cleaned pesticides CSV",
    )
    parser.add_argument(
        "--force-reload",
        action="store_true",
        help="Re-process from JSON even if the output CSV already exists",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    df = load_pesticides(
        json_path=args.input,
        cache_path=args.output,
        force_reload=args.force_reload,
    )
    print(f"Loaded {len(df)} cleaned pesticides -> {args.output}")
    return df


if __name__ == "__main__":
    main()
