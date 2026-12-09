"""Generic depth-1 biotransformation generation for cleaned seed tables.

Accepts any cleaned compound CSV with a ``Canonical_SMILES`` column (such as
merged PSD, PS, SusDat, or a targeted subset), applies compiled EAWAG-BBD
rules, post-processes reactions, attaches parent provenance, and exports rich
CSV/JSONL/text outputs with summary stats.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Iterable

import pandas as pd

from envibiosynth.export import OUTPUT_COLUMNS, export_dataset
from envibiosynth.pathway_generator import generate_pathways
from envibiosynth.postprocessing import postprocess
from envibiosynth.reaction_engine import ReactionEngine


logger = logging.getLogger(__name__)

DEFAULT_MIN_ATOMS = 4
DEFAULT_SAMPLE_PER_RULE = 5

ALLOWLIST_SMIRKS_COLUMNS = ("MatchedSMIRKS", "smirks", "SMIRKS")
ALLOWLIST_NAME_COLUMNS = ("MatchedRuleName", "rule_name", "RuleName")

PARENT_METADATA_COLUMNS = {
    "CompoundID": "parent_compound_id",
    "SourceDataset": "parent_source_dataset",
    "SourceDatasets": "parent_source_datasets",
    "SourceClass": "parent_source_class",
    "SourceClasses": "parent_source_classes",
    "SourceFile": "parent_source_file",
    "SourceFiles": "parent_source_files",
    "SourceIDs": "parent_source_ids",
    "Standard_InChIKey": "parent_standard_inchikey",
    "DTXSID": "parent_dtxsid",
    "DTXCID": "parent_dtxcid",
    "Norman_SusDat_ID": "parent_norman_susdat_id",
    "CASRN": "parent_casrn",
}

EXTRA_OUTPUT_COLUMNS = list(PARENT_METADATA_COLUMNS.values())
ISOTOPE_PATTERN = re.compile(r"\[\d+[A-Za-z]")


def clean_text(value: object) -> str:
    """Return a stripped string, converting missing values to ``""``."""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def read_json(path: Path) -> object:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def load_rules(rules_path: Path) -> list[dict]:
    rules = read_json(rules_path)
    if not isinstance(rules, list):
        raise ValueError(f"Expected a list of rules in {rules_path}")
    return rules


def _read_allowlist_values(path: Path, preferred_columns: Iterable[str]) -> set[str]:
    """Read allowlist values from a CSV, or from one-value-per-line text."""
    if not path.exists():
        raise FileNotFoundError(f"Allowlist not found: {path}")

    preferred_columns = tuple(preferred_columns)
    try:
        table = pd.read_csv(path, dtype=str).fillna("")
    except pd.errors.EmptyDataError:
        return set()
    except UnicodeDecodeError:
        table = pd.DataFrame()

    values: set[str] = set()
    if not table.empty:
        for column in preferred_columns:
            if column in table.columns:
                values.update(clean_text(value) for value in table[column])

        if not values and len(table.columns) == 1:
            column = table.columns[0]
            values.update(clean_text(value) for value in table[column])

    if not values:
        values.update(
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )

    return {value for value in values if value}


def filter_rules(
    rules: list[dict],
    smirks_allowlist: Path | None = None,
    name_allowlist: Path | None = None,
) -> list[dict]:
    """Filter rules by SMIRKS and/or rule-name allowlists."""
    smirks_values = (
        _read_allowlist_values(smirks_allowlist, ALLOWLIST_SMIRKS_COLUMNS)
        if smirks_allowlist
        else set()
    )
    name_values = (
        _read_allowlist_values(name_allowlist, ALLOWLIST_NAME_COLUMNS)
        if name_allowlist
        else set()
    )

    if not smirks_values and not name_values:
        return rules

    filtered: list[dict] = []
    for rule in rules:
        smirks = clean_text(rule.get("smirks"))
        identifiers = {
            clean_text(rule.get("rule_id")),
            clean_text(rule.get("rule_name")),
            clean_text(rule.get("composite_rule_name")),
        }
        if (smirks_values and smirks in smirks_values) or (
            name_values and identifiers.intersection(name_values)
        ):
            filtered.append(rule)

    return filtered


def _first_nonblank(row: pd.Series, columns: Iterable[str]) -> str:
    for column in columns:
        if column in row.index:
            value = clean_text(row[column])
            if value:
                return value
    return ""


def load_compounds(
    compounds_csv: Path,
    compound_limit: int | None = None,
    start_row: int = 0,
    row_count: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Load and normalize a cleaned compound table for generation."""
    if start_row < 0:
        raise ValueError("--start-row must be >= 0")
    if row_count is not None and row_count <= 0:
        raise ValueError("--row-count must be a positive integer")

    read_kwargs: dict = {"dtype": str}
    if start_row:
        read_kwargs["skiprows"] = range(1, start_row + 1)
    if row_count is not None:
        read_kwargs["nrows"] = row_count

    compounds = pd.read_csv(compounds_csv, **read_kwargs).fillna("")
    input_rows = len(compounds)

    if "Canonical_SMILES" not in compounds.columns:
        raise ValueError(f"Missing required column 'Canonical_SMILES' in {compounds_csv}")

    compounds["Canonical_SMILES"] = compounds["Canonical_SMILES"].map(clean_text)
    compounds = compounds[compounds["Canonical_SMILES"] != ""].copy()
    input_rows_with_smiles = len(compounds)

    compounds = compounds.drop_duplicates(subset=["Canonical_SMILES"], keep="first")
    unique_seed_smiles_before_limit = len(compounds)

    if compound_limit is not None:
        if compound_limit <= 0:
            raise ValueError("--compound-limit must be a positive integer")
        compounds = compounds.head(compound_limit).copy()

    for column in PARENT_METADATA_COLUMNS:
        if column not in compounds.columns:
            compounds[column] = ""
    if "Name" not in compounds.columns:
        compounds["Name"] = ""
    if "CID" not in compounds.columns:
        compounds["CID"] = ""

    generation_df = compounds.copy()
    generation_df["Name"] = generation_df.apply(
        lambda row: _first_nonblank(
            row,
            ("Name", "CompoundID", "DTXSID", "Norman_SusDat_ID", "Standard_InChIKey"),
        ),
        axis=1,
    )
    generation_df["CID"] = generation_df.apply(
        lambda row: _first_nonblank(
            row,
            ("CID", "CompoundID", "DTXSID", "Norman_SusDat_ID", "Standard_InChIKey"),
        ),
        axis=1,
    )

    stats = {
        "start_row": start_row,
        "row_count": row_count,
        "input_rows": input_rows,
        "input_rows_with_smiles": input_rows_with_smiles,
        "unique_seed_smiles_before_limit": unique_seed_smiles_before_limit,
        "unique_seed_smiles": len(generation_df),
        "compound_limit": compound_limit,
    }
    return generation_df, stats


def parent_metadata_table(compounds: pd.DataFrame) -> pd.DataFrame:
    """Build a parent metadata table keyed by canonical parent SMILES."""
    columns = ["Canonical_SMILES", *PARENT_METADATA_COLUMNS.keys()]
    metadata = compounds[columns].drop_duplicates(
        subset=["Canonical_SMILES"],
        keep="first",
    )
    metadata = metadata.rename(
        columns={"Canonical_SMILES": "parent_smiles", **PARENT_METADATA_COLUMNS}
    )
    return metadata


def attach_parent_metadata(df: pd.DataFrame, compounds: pd.DataFrame) -> pd.DataFrame:
    """Attach source metadata to generated reactions using parent SMILES."""
    for column in EXTRA_OUTPUT_COLUMNS:
        if column not in df.columns:
            df[column] = pd.Series(dtype="object")

    if df.empty:
        return df

    metadata = parent_metadata_table(compounds)
    df = df.merge(metadata, on="parent_smiles", how="left", suffixes=("", "_meta"))

    for column in EXTRA_OUTPUT_COLUMNS:
        meta_column = f"{column}_meta"
        if meta_column in df.columns:
            df[column] = df[column].where(df[column].notna() & (df[column] != ""), df[meta_column])
            df = df.drop(columns=[meta_column])
        df[column] = df[column].fillna("")

    return df


def _output_columns(df: pd.DataFrame) -> list[str]:
    known = [column for column in [*OUTPUT_COLUMNS, *EXTRA_OUTPUT_COLUMNS] if column in df.columns]
    extra = [column for column in df.columns if column not in known]
    return known + extra


def export_generation_table(
    df: pd.DataFrame,
    output_csv: Path,
    output_jsonl: Path | None = None,
) -> None:
    """Export the rich generation table, including empty outputs."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if output_jsonl:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    if df.empty:
        columns = [*OUTPUT_COLUMNS, *EXTRA_OUTPUT_COLUMNS]
        pd.DataFrame(columns=columns).to_csv(output_csv, index=False)
        if output_jsonl:
            output_jsonl.write_text("", encoding="utf-8")
        return

    ordered = df[_output_columns(df)]
    fmt = "both" if output_jsonl else "csv"
    export_dataset(
        ordered,
        output_csv=output_csv,
        output_jsonl=output_jsonl or output_csv.with_suffix(".jsonl"),
        fmt=fmt,
    )


def export_reaction_text(df: pd.DataFrame, output_txt: Path) -> int:
    """Write ``parent_smiles>>product_smiles`` text and return line count."""
    output_txt.parent.mkdir(parents=True, exist_ok=True)
    if df.empty:
        output_txt.write_text("", encoding="utf-8")
        return 0

    rxn = (
        df.dropna(subset=["parent_smiles", "product_smiles"])
        .assign(rxn_smiles=lambda t: t["parent_smiles"] + ">>" + t["product_smiles"])["rxn_smiles"]
        .drop_duplicates()
        .tolist()
    )
    output_txt.write_text("\n".join(rxn) + ("\n" if rxn else ""), encoding="utf-8")
    return len(rxn)


def isotope_row_count(series: pd.Series) -> int:
    if series.empty:
        return 0
    return int(series.fillna("").map(lambda value: bool(ISOTOPE_PATTERN.search(str(value)))).sum())


def write_rule_summary(df: pd.DataFrame, output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "rule_id",
        "rule_name",
        "smirks",
        "reaction_count",
        "unique_parent_count",
        "unique_product_count",
        "example_parent_smiles",
        "example_product_smiles",
    ]
    if df.empty:
        pd.DataFrame(columns=columns).to_csv(output_csv, index=False)
        return

    rows = []
    for (rule_id, rule_name, smirks), group in df.groupby(
        ["rule_id", "rule_name", "smirks"],
        dropna=False,
        sort=True,
    ):
        first = group.iloc[0]
        rows.append(
            {
                "rule_id": rule_id,
                "rule_name": rule_name,
                "smirks": smirks,
                "reaction_count": len(group),
                "unique_parent_count": group["parent_smiles"].nunique(),
                "unique_product_count": group["product_smiles"].nunique(),
                "example_parent_smiles": first.get("parent_smiles", ""),
                "example_product_smiles": first.get("product_smiles", ""),
            }
        )

    pd.DataFrame(rows, columns=columns).to_csv(output_csv, index=False)


def write_sample_examples(
    df: pd.DataFrame,
    output_csv: Path,
    sample_per_rule: int = DEFAULT_SAMPLE_PER_RULE,
) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "rule_id",
        "rule_name",
        "smirks",
        "parent_smiles",
        "product_smiles",
        "parent_name",
        "parent_compound_id",
        "parent_source_datasets",
        "parent_source_classes",
        "generation_depth",
    ]
    if df.empty:
        pd.DataFrame(columns=columns).to_csv(output_csv, index=False)
        return

    work = df.copy()
    for column in columns:
        if column not in work.columns:
            work[column] = ""

    sampled = (
        work.groupby(["rule_id", "rule_name", "smirks"], dropna=False, sort=True)
        .head(sample_per_rule)[columns]
    )
    sampled.to_csv(output_csv, index=False)


def build_stats(
    *,
    compounds_path: Path,
    rules_path: Path,
    output_csv: Path,
    output_txt: Path | None,
    source_label: str,
    max_depth: int,
    min_atoms: int,
    compound_stats: dict,
    rules_loaded: int,
    rules_after_filter: int,
    raw_reactions: int,
    final_df: pd.DataFrame,
    text_reactions: int,
) -> dict:
    return {
        "input_compounds_path": str(compounds_path),
        "rules_path": str(rules_path),
        "output_csv": str(output_csv),
        "output_txt": str(output_txt) if output_txt else "",
        "source_label": source_label,
        "max_depth": max_depth,
        "min_atoms": min_atoms,
        **compound_stats,
        "rules_loaded": rules_loaded,
        "rules_after_filter": rules_after_filter,
        "raw_reactions": raw_reactions,
        "final_reactions": len(final_df),
        "dedup_or_filter_removed": raw_reactions - len(final_df),
        "text_reactions": text_reactions,
        "unique_parents": int(final_df["parent_smiles"].nunique()) if "parent_smiles" in final_df else 0,
        "unique_products": int(final_df["product_smiles"].nunique()) if "product_smiles" in final_df else 0,
        "unique_rule_ids": int(final_df["rule_id"].nunique()) if "rule_id" in final_df else 0,
        "unique_rule_names": int(final_df["rule_name"].nunique()) if "rule_name" in final_df else 0,
        "unique_smirks": int(final_df["smirks"].nunique()) if "smirks" in final_df else 0,
        "isotope_parent_rows": isotope_row_count(final_df.get("parent_smiles", pd.Series(dtype=str))),
        "isotope_product_rows": isotope_row_count(final_df.get("product_smiles", pd.Series(dtype=str))),
    }


def run_depth1_generation(
    *,
    compounds_csv: Path,
    rules_json: Path,
    output_csv: Path,
    stats_json: Path,
    output_jsonl: Path | None = None,
    output_txt: Path | None = None,
    rule_summary_csv: Path | None = None,
    sample_examples_csv: Path | None = None,
    max_depth: int = 1,
    min_atoms: int = DEFAULT_MIN_ATOMS,
    rule_smirks_allowlist: Path | None = None,
    rule_name_allowlist: Path | None = None,
    compound_limit: int | None = None,
    start_row: int = 0,
    row_count: int | None = None,
    sample_per_rule: int = DEFAULT_SAMPLE_PER_RULE,
    source_label: str = "",
    show_progress: bool = True,
) -> dict:
    if max_depth < 1:
        raise ValueError("--max-depth must be at least 1")

    compounds, compound_stats = load_compounds(
        compounds_csv,
        compound_limit=compound_limit,
        start_row=start_row,
        row_count=row_count,
    )
    rules = load_rules(rules_json)
    filtered_rules = filter_rules(
        rules,
        smirks_allowlist=rule_smirks_allowlist,
        name_allowlist=rule_name_allowlist,
    )

    logger.info("Loaded %s unique seed SMILES", compound_stats["unique_seed_smiles"])
    logger.info("Using %s/%s cached rules", len(filtered_rules), len(rules))

    engine = ReactionEngine(filtered_rules)
    reactions = generate_pathways(
        engine=engine,
        pesticides_df=compounds,
        max_depth=max_depth,
        min_atoms=min_atoms,
        show_progress=show_progress,
    )
    processed = postprocess(reactions)
    processed = attach_parent_metadata(processed, compounds)

    export_generation_table(processed, output_csv=output_csv, output_jsonl=output_jsonl)

    text_reactions = 0
    if output_txt:
        text_reactions = export_reaction_text(processed, output_txt)

    if rule_summary_csv:
        write_rule_summary(processed, rule_summary_csv)

    if sample_examples_csv:
        write_sample_examples(processed, sample_examples_csv, sample_per_rule=sample_per_rule)

    stats = build_stats(
        compounds_path=compounds_csv,
        rules_path=rules_json,
        output_csv=output_csv,
        output_txt=output_txt,
        source_label=source_label,
        max_depth=max_depth,
        min_atoms=min_atoms,
        compound_stats=compound_stats,
        rules_loaded=len(rules),
        rules_after_filter=len(filtered_rules),
        raw_reactions=len(reactions),
        final_df=processed,
        text_reactions=text_reactions,
    )
    write_json(stats_json, stats)
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run generic depth-1 EAWAG-BBD generation for a cleaned compound CSV",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--compounds", type=Path, required=True, help="Cleaned compound CSV")
    parser.add_argument("--rules", type=Path, required=True, help="Cached rules JSON")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (derives filenames from --dataset-name)")
    parser.add_argument("--dataset-name", default=None, help="Dataset name prefix when using --output-dir")
    parser.add_argument("--output-csv", type=Path, default=None, help="Rich reaction CSV")
    parser.add_argument("--stats-json", type=Path, default=None, help="Generation stats JSON")
    parser.add_argument("--output-jsonl", type=Path, default=None, help="Optional reaction JSONL")
    parser.add_argument("--output-txt", type=Path, default=None, help="Optional parent>>product text")
    parser.add_argument("--rule-summary-csv", type=Path, default=None, help="Optional per-rule summary CSV")
    parser.add_argument("--sample-examples-csv", type=Path, default=None, help="Optional sampled examples CSV")
    parser.add_argument("--max-depth", type=int, default=1, help="Maximum generation depth")
    parser.add_argument("--min-atoms", type=int, default=DEFAULT_MIN_ATOMS, help="Minimum heavy atoms to queue later generations")
    parser.add_argument("--rule-smirks-allowlist", type=Path, default=None, help="CSV/text allowlist of SMIRKS to keep")
    parser.add_argument("--rule-name-allowlist", type=Path, default=None, help="CSV/text allowlist of rule names/IDs to keep")
    parser.add_argument("--compound-limit", type=int, default=None, help="Optional cap for smoke tests")
    parser.add_argument("--start-row", type=int, default=0, help="Zero-based input row offset for chunked runs")
    parser.add_argument("--row-count", type=int, default=None, help="Number of input rows to process for chunked runs")
    parser.add_argument("--workers", type=int, default=1, help="Worker processes (>1 uses chunked generation when --output-dir is set)")
    parser.add_argument("--chunk-rows", type=int, default=5000, help="Input rows per chunk when --workers > 1")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted chunked run")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing chunk manifest")
    parser.add_argument("--sample-per-rule", type=int, default=DEFAULT_SAMPLE_PER_RULE, help="Examples retained per generated rule")
    parser.add_argument("--source-label", default="", help="Human-readable source/run label for stats")
    parser.add_argument("--no-progress", action="store_true", help="Disable per-compound tqdm progress")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")
    args = parser.parse_args(argv)
    if args.output_dir is None and (args.output_csv is None or args.stats_json is None):
        parser.error("Provide --output-dir, or both --output-csv and --stats-json.")
    return args


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    dataset_name = args.dataset_name or args.compounds.stem
    source_label = args.source_label or dataset_name

    if args.output_dir is not None:
        output_csv = args.output_csv or (args.output_dir / f"biotransformation_{dataset_name}.csv")
        stats_json = args.stats_json or (args.output_dir / f"biotransformation_{dataset_name}_stats.json")
        output_txt = args.output_txt or (args.output_dir / f"biotransformation_{dataset_name}.txt")
        rule_summary_csv = args.rule_summary_csv or (args.output_dir / f"biotransformation_{dataset_name}_rule_summary.csv")
        sample_examples_csv = args.sample_examples_csv or (args.output_dir / f"biotransformation_{dataset_name}_samples.csv")
    else:
        output_csv = args.output_csv
        stats_json = args.stats_json
        output_txt = args.output_txt
        rule_summary_csv = args.rule_summary_csv
        sample_examples_csv = args.sample_examples_csv

    if args.workers > 1 and args.output_dir is not None and args.compound_limit is None and args.start_row == 0 and args.row_count is None:
        from envibiosynth.depth1_generator_chunks import (
            merge_completed_chunks,
            run_chunked_generation,
            write_json_atomic,
        )

        chunk_dir = args.output_dir / "chunks"
        manifest_json = args.output_dir / f"biotransformation_{dataset_name}_manifest.json"
        manifest = run_chunked_generation(
            manifest_json=manifest_json,
            compounds_csv=args.compounds,
            rules_json=args.rules,
            output_dir=chunk_dir,
            chunk_rows=args.chunk_rows,
            workers=args.workers,
            max_depth=args.max_depth,
            min_atoms=args.min_atoms,
            source_label=source_label,
            rule_smirks_allowlist=args.rule_smirks_allowlist,
            rule_name_allowlist=args.rule_name_allowlist,
            resume=args.resume,
            overwrite=args.overwrite,
            show_progress=not args.no_progress,
        )
        manifest["manifest_json"] = str(manifest_json)
        write_json_atomic(manifest_json, manifest)
        stats = merge_completed_chunks(
            manifest=manifest,
            merged_output=output_csv,
            merged_output_jsonl=args.output_jsonl,
            merged_output_txt=output_txt,
            merged_stats_json=stats_json,
            rule_summary_csv=rule_summary_csv,
            sample_examples_csv=sample_examples_csv,
            sample_per_rule=args.sample_per_rule,
        )
    else:
        stats = run_depth1_generation(
            compounds_csv=args.compounds,
            rules_json=args.rules,
            output_csv=output_csv,
            output_jsonl=args.output_jsonl,
            output_txt=output_txt,
            stats_json=stats_json,
            rule_summary_csv=rule_summary_csv,
            sample_examples_csv=sample_examples_csv,
            max_depth=args.max_depth,
            min_atoms=args.min_atoms,
            rule_smirks_allowlist=args.rule_smirks_allowlist,
            rule_name_allowlist=args.rule_name_allowlist,
            compound_limit=args.compound_limit,
            start_row=args.start_row,
            row_count=args.row_count,
            sample_per_rule=args.sample_per_rule,
            source_label=source_label,
            show_progress=not args.no_progress,
        )
    print(json.dumps(stats, indent=2, sort_keys=True))
    return stats


if __name__ == "__main__":
    main()
