"""Convert USPTO-style reaction text files into pre-screen seed CSVs.

The rule pre-screen expects a compound table with ``Canonical_SMILES``. USPTO
files are reaction strings, usually ``reactants>>products`` or
``reactants>agents>products``. This helper extracts unique molecules from a
chosen reaction side and writes the common columns needed by
``envibiosynth.rule_prescreen``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

from rdkit import Chem, RDLogger

from envibiosynth.chem_utils import count_heavy_atoms, is_valid_organic


RDLogger.DisableLog("rdApp.*")


OUTPUT_COLUMNS = [
    "CompoundID",
    "SourceDataset",
    "SourceClass",
    "SourceAnnotation",
    "SourceFile",
    "SourceDatasets",
    "SourceFiles",
    "SourceIDs",
    "Name",
    "Original_SMILES",
    "Canonical_SMILES",
    "HeavyAtomCount",
]


@dataclass
class USPTOSeedStats:
    input_reactions: int = 0
    skipped_empty_lines: int = 0
    skipped_bad_reaction_format: int = 0
    molecule_tokens_seen: int = 0
    parse_fail: int = 0
    inorganic_or_metal: int = 0
    duplicate: int = 0
    output_rows: int = 0
    reaction_side: str = "left"
    source_class: str = ""


def clean_text(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.upper() in {"", "NA", "N/A", "NAN", "NONE", "NULL"}:
        return ""
    return text


def slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", clean_text(value)).strip("_")
    return slug or "uspto"


def parse_reaction_sides(reaction: str) -> Optional[tuple[str, str]]:
    text = clean_text(reaction)
    if not text:
        return None
    if ">>" in text:
        parts = text.split(">>")
        if len(parts) != 2:
            return None
        return parts[0].strip(), parts[1].strip()

    parts = text.split(">")
    if len(parts) == 3:
        return parts[0].strip(), parts[2].strip()
    return None


def selected_side_molecules(left: str, right: str, side: str) -> Iterable[str]:
    if side == "left":
        selected = [left]
    elif side == "right":
        selected = [right]
    elif side == "both":
        selected = [left, right]
    else:
        raise ValueError("side must be one of: left, right, both")

    for side_text in selected:
        for token in side_text.split("."):
            token = clean_text(token)
            if token:
                yield token


def canonicalize_molecule(smiles: str, isomeric: bool = True) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=isomeric)


def convert_uspto_reactions_to_compounds(
    input_txt: Path,
    output_csv: Path,
    stats_json: Optional[Path] = None,
    source_class: str = "",
    side: str = "left",
    isomeric: bool = True,
    limit: Optional[int] = None,
) -> USPTOSeedStats:
    if side not in {"left", "right", "both"}:
        raise ValueError("side must be one of: left, right, both")
    if not input_txt.exists():
        raise FileNotFoundError(f"USPTO reaction text file not found: {input_txt}")

    source_class = clean_text(source_class) or slugify(input_txt.stem)
    source_file = input_txt.name
    stats = USPTOSeedStats(reaction_side=side, source_class=source_class)
    seen: set[str] = set()
    rows: list[dict] = []

    with open(input_txt, "r", encoding="utf-8") as f:
        for line_index, line in enumerate(f, start=1):
            if limit is not None and stats.input_reactions >= limit:
                break

            reaction = clean_text(line)
            if not reaction:
                stats.skipped_empty_lines += 1
                continue

            stats.input_reactions += 1
            sides = parse_reaction_sides(reaction)
            if sides is None:
                stats.skipped_bad_reaction_format += 1
                continue
            left, right = sides

            for token_index, token in enumerate(selected_side_molecules(left, right, side), start=1):
                stats.molecule_tokens_seen += 1
                canonical = canonicalize_molecule(token, isomeric=isomeric)
                if not canonical:
                    stats.parse_fail += 1
                    continue
                if not is_valid_organic(canonical):
                    stats.inorganic_or_metal += 1
                    continue
                if canonical in seen:
                    stats.duplicate += 1
                    continue
                seen.add(canonical)

                compound_id = f"USPTO_{slugify(source_class).upper()}_{len(rows) + 1:08d}"
                rows.append(
                    {
                        "CompoundID": compound_id,
                        "SourceDataset": "USPTO",
                        "SourceClass": source_class,
                        "SourceAnnotation": f"USPTO reaction text {side} side",
                        "SourceFile": source_file,
                        "SourceDatasets": "USPTO",
                        "SourceFiles": source_file,
                        "SourceIDs": f"{input_txt.stem}:{line_index}:{side}:{token_index}",
                        "Name": compound_id,
                        "Original_SMILES": token,
                        "Canonical_SMILES": canonical,
                        "HeavyAtomCount": count_heavy_atoms(canonical),
                    }
                )

    stats.output_rows = len(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    if stats_json is not None:
        stats_json.parent.mkdir(parents=True, exist_ok=True)
        stats_json.write_text(json.dumps(asdict(stats), indent=2), encoding="utf-8")

    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert USPTO-style reaction text into a cleaned seed CSV for rule pre-screening",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, required=True, help="USPTO reaction text file")
    parser.add_argument("--output", type=Path, required=True, help="Output cleaned compound CSV")
    parser.add_argument("--stats-json", type=Path, default=None, help="Optional stats JSON")
    parser.add_argument("--source-class", default="", help="Source class label, e.g. USPTO_50k")
    parser.add_argument("--side", choices=["left", "right", "both"], default="left")
    parser.add_argument("--non-isomeric", action="store_true", help="Strip stereochemistry in canonical SMILES")
    parser.add_argument("--limit", type=int, default=None, help="Optional reaction-line limit for smoke tests")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> USPTOSeedStats:
    args = parse_args(argv)
    stats = convert_uspto_reactions_to_compounds(
        input_txt=args.input,
        output_csv=args.output,
        stats_json=args.stats_json,
        source_class=args.source_class,
        side=args.side,
        isomeric=not args.non_isomeric,
        limit=args.limit,
    )
    print(json.dumps(asdict(stats), indent=2))
    return stats


if __name__ == "__main__":
    main()
