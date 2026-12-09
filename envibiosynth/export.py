"""Export post-processed biotransformation datasets to CSV and/or JSONL."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from envibiosynth import config

logger = logging.getLogger(__name__)

# Final output column order
OUTPUT_COLUMNS = [
    "reaction_id",
    "parent_name",
    "parent_smiles",
    "parent_cid",
    "rule_id",
    "rule_name",
    "product_smiles",
    "generation_depth",
    "smirks",
    "origin_name",
    "origin_cid",
]


def export_dataset(
    df: pd.DataFrame,
    output_csv: Optional[Path] = None,
    output_jsonl: Optional[Path] = None,
    fmt: str = "csv",
) -> Path:
    """Export the post-processed dataset to CSV, JSONL, or both."""
    output_csv = Path(output_csv) if output_csv is not None else config.OUTPUT_CSV_PATH
    output_jsonl = Path(output_jsonl) if output_jsonl is not None else config.OUTPUT_JSONL_PATH

    if df.empty:
        logger.warning("Empty DataFrame — nothing to export")
        return output_csv

    available_cols = [c for c in OUTPUT_COLUMNS if c in df.columns]
    extra_cols = [c for c in df.columns if c not in OUTPUT_COLUMNS]
    ordered_cols = available_cols + extra_cols
    df = df[ordered_cols]

    primary_path = output_csv

    if fmt in ("csv", "both"):
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
        logger.info("Exported CSV: %s (%s rows)", output_csv, len(df))
        primary_path = output_csv

    if fmt in ("jsonl", "both"):
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with open(output_jsonl, "w", encoding="utf-8") as f:
            for _, row in df.iterrows():
                f.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
        logger.info("Exported JSONL: %s (%s rows)", output_jsonl, len(df))
        if fmt == "jsonl":
            primary_path = output_jsonl

    return primary_path


def print_summary(df: pd.DataFrame) -> None:
    """Print a human-readable summary of the dataset."""
    if df.empty:
        print("Dataset is empty.")
        return

    print("\n" + "=" * 60)
    print("  BIOTRANSFORMATION DATASET SUMMARY")
    print("=" * 60)
    print(f"  Total reactions:      {len(df):,}")
    print(f"  Unique parents:       {df['parent_smiles'].nunique():,}")
    print(f"  Unique products:      {df['product_smiles'].nunique():,}")
    print(f"  Rules triggered:      {df['rule_id'].nunique():,}")

    if "generation_depth" in df.columns:
        print("\n  Generation distribution:")
        for depth, count in df["generation_depth"].value_counts().sort_index().items():
            print(f"    Depth {depth}: {count:,} reactions")

    if "origin_name" in df.columns:
        top_parents = (
            df.groupby("origin_name")
            .size()
            .sort_values(ascending=False)
            .head(10)
        )
        print("\n  Top 10 most reactive compounds:")
        for name, count in top_parents.items():
            print(f"    {name}: {count:,} reactions")

    print("=" * 60)
