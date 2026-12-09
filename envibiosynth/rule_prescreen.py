"""Fast rule-template and reaction pre-screening for cleaned seed tables.

This stage checks whether seed compounds match cached EAWAG-BBD SMIRKS rules
before running full product generation. Template mode tests reactant-side
substructure templates; reaction mode runs SMIRKS and keeps only matches that
yield valid, sanitized, non-identity organic products.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator, Optional

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from envibiosynth import config
from envibiosynth.chem_utils import (
    count_heavy_atoms,
    get_product_largest_fragment,
    is_valid_organic,
    mol_to_smiles,
    sanitize_product,
)

logger = logging.getLogger(__name__)
RDLogger.logger().setLevel(RDLogger.ERROR)
RDLogger.DisableLog("rdApp.*")


OUTPUT_COLUMNS = [
    "CompoundID",
    "Name",
    "CID",
    "Canonical_SMILES",
    "SourceDatasets",
    "SourceClasses",
    "MatchedRuleID",
    "MatchedRuleName",
    "CompositeRuleName",
    "MatchedSMIRKS",
    "ScreenMode",
    "ProductCount",
    "ProductSMILESPreview",
]


@dataclass
class PrescreenStats:
    screen_mode: str = "template"
    start_row: int = 0
    row_count: Optional[int] = None
    input_rows_scanned: int = 0
    compounds_considered: int = 0
    compounds_parse_fail: int = 0
    compounds_with_any_match: int = 0
    matched_compound_rule_pairs: int = 0
    generated_product_count: int = 0
    rules_loaded: int = 0
    rules_compiled: int = 0
    rules_skipped_invalid: int = 0
    rules_skipped_multi_reactant: int = 0
    unique_rule_names_with_matches: int = 0
    unique_smirks_with_matches: int = 0
    matches_by_rule_name: dict[str, int] = field(default_factory=dict)
    matches_by_composite_rule_name: dict[str, int] = field(default_factory=dict)


def _clean_text(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.upper() in {"NA", "N/A", "NAN", "NONE", "NULL"}:
        return ""
    return text


def _contains_filter(row: dict, column: str, needle: Optional[str]) -> bool:
    if not needle:
        return True
    return needle.lower() in _clean_text(row.get(column, "")).lower()


class ScreenRule:
    def __init__(self, rule: dict):
        self.rule_id = _clean_text(rule.get("rule_id", ""))
        self.rule_name = _clean_text(rule.get("rule_name", ""))
        self.composite_rule_name = _clean_text(rule.get("composite_rule_name", ""))
        self.smirks = _clean_text(rule.get("smirks", ""))
        self.rxn = None
        self.template = None
        self.reactant_filters = []
        self.product_filters = []
        self.valid = False
        self.multi_reactant = False

        try:
            rxn = AllChem.ReactionFromSmarts(self.smirks)
            if rxn is None:
                return
            rxn.Initialize()
            self.rxn = rxn
            if rxn.GetNumReactantTemplates() != 1:
                self.multi_reactant = True
                return
            self.template = rxn.GetReactantTemplate(0)
        except Exception:
            return

        for smarts in rule.get("reactant_filter_smarts", []):
            smarts = _clean_text(smarts)
            if not smarts:
                continue
            filt = Chem.MolFromSmarts(smarts)
            if filt is not None:
                self.reactant_filters.append(filt)

        for smarts in rule.get("product_filter_smarts", []):
            smarts = _clean_text(smarts)
            if not smarts:
                continue
            filt = Chem.MolFromSmarts(smarts)
            if filt is not None:
                self.product_filters.append(filt)

        self.valid = self.template is not None

    def matches(self, mol: Chem.Mol) -> bool:
        if not self.valid:
            return False
        try:
            for filt in self.reactant_filters:
                if mol.HasSubstructMatch(filt):
                    return False
            return mol.HasSubstructMatch(self.template)
        except Exception:
            return False

    def reaction_products(self, mol: Chem.Mol, parent_smiles: str) -> list[str]:
        if not self.valid or self.rxn is None:
            return []

        try:
            for filt in self.reactant_filters:
                if mol.HasSubstructMatch(filt):
                    return []
        except Exception:
            return []

        try:
            product_sets = self.rxn.RunReactants((mol,))
        except Exception:
            return []

        seen_smiles: set[str] = set()
        for products in product_sets:
            for product_mol in products:
                sanitized = sanitize_product(product_mol)
                if sanitized is None:
                    continue

                sanitized = get_product_largest_fragment(sanitized)
                if sanitized is None:
                    continue

                sanitized = sanitize_product(sanitized)
                if sanitized is None or not is_valid_organic(sanitized):
                    continue

                skip_product = False
                for filt in self.product_filters:
                    try:
                        if sanitized.HasSubstructMatch(filt):
                            skip_product = True
                            break
                    except Exception:
                        skip_product = True
                        break
                if skip_product:
                    continue

                product_smiles = mol_to_smiles(sanitized)
                if not product_smiles:
                    continue
                if product_smiles == parent_smiles:
                    continue
                if count_heavy_atoms(sanitized) < 2:
                    continue

                seen_smiles.add(product_smiles)

        return sorted(seen_smiles)


def load_screen_rules(rules_path: Path, stats: PrescreenStats) -> list[ScreenRule]:
    with open(rules_path, "r", encoding="utf-8") as f:
        raw_rules = json.load(f)

    stats.rules_loaded = len(raw_rules)
    rules: list[ScreenRule] = []
    for rule in raw_rules:
        compiled = ScreenRule(rule)
        if compiled.valid:
            rules.append(compiled)
            continue
        if compiled.multi_reactant:
            stats.rules_skipped_multi_reactant += 1
        else:
            stats.rules_skipped_invalid += 1
    stats.rules_compiled = len(rules)
    return rules


def iter_compounds(
    path: Path,
    start_row: int = 0,
    row_count: Optional[int] = None,
) -> Iterator[dict]:
    if start_row < 0:
        raise ValueError("start_row must be >= 0")
    if row_count is not None and row_count < 0:
        raise ValueError("row_count must be >= 0")

    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        yielded = 0
        for raw_row_index, row in enumerate(reader):
            if raw_row_index < start_row:
                continue
            if row_count is not None and yielded >= row_count:
                break
            yielded += 1
            yield row


def prescreen_rules(
    compounds_csv: Path,
    rules_json: Path,
    output_csv: Path,
    stats_json: Optional[Path] = None,
    limit: Optional[int] = None,
    source_dataset_contains: Optional[str] = None,
    source_class_contains: Optional[str] = None,
    mode: str = "template",
    progress_every: int = 50000,
    show_progress: bool = False,
    start_row: int = 0,
    row_count: Optional[int] = None,
) -> PrescreenStats:
    if start_row < 0:
        raise ValueError("start_row must be >= 0")
    if row_count is not None and row_count < 0:
        raise ValueError("row_count must be >= 0")

    stats = PrescreenStats()
    stats.screen_mode = mode
    stats.start_row = start_row
    stats.row_count = row_count
    rules = load_screen_rules(rules_json, stats)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    rule_name_counter: Counter[str] = Counter()
    composite_counter: Counter[str] = Counter()
    matched_smirks: set[str] = set()
    progress_bar = None

    if show_progress:
        try:
            from tqdm.auto import tqdm

            if row_count is not None:
                progress_total = row_count
                if limit is not None and not source_dataset_contains and not source_class_contains:
                    progress_total = min(progress_total, limit)
            elif limit is not None and not source_dataset_contains and not source_class_contains:
                progress_total = limit
            else:
                progress_total = None
            progress_bar = tqdm(
                total=progress_total,
                desc=f"{mode} pre-screen",
                unit="row",
                dynamic_ncols=True,
            )
        except Exception as exc:
            logger.warning("Could not initialize tqdm progress bar: %s", exc)

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()

        try:
            for row in iter_compounds(compounds_csv, start_row=start_row, row_count=row_count):
                if limit is not None and stats.compounds_considered >= limit:
                    break

                stats.input_rows_scanned += 1
                if progress_bar is not None:
                    progress_bar.update(1)

                if not _contains_filter(row, "SourceDatasets", source_dataset_contains):
                    continue
                if not _contains_filter(row, "SourceClasses", source_class_contains):
                    continue

                smiles = _clean_text(row.get("Canonical_SMILES", ""))
                mol = Chem.MolFromSmiles(smiles) if smiles else None
                stats.compounds_considered += 1
                if mol is None:
                    stats.compounds_parse_fail += 1
                    continue

                matched_any = False
                for rule in rules:
                    products: list[str] = []
                    if mode == "reaction":
                        products = rule.reaction_products(mol, smiles)
                        matched = bool(products)
                    else:
                        matched = rule.matches(mol)

                    if not matched:
                        continue

                    matched_any = True
                    stats.matched_compound_rule_pairs += 1
                    stats.generated_product_count += len(products)
                    rule_name_counter[rule.rule_name] += 1
                    composite_counter[rule.composite_rule_name or rule.rule_name] += 1
                    matched_smirks.add(rule.smirks)
                    writer.writerow(
                        {
                            "CompoundID": _clean_text(row.get("CompoundID", "")),
                            "Name": _clean_text(row.get("Name", "")),
                            "CID": _clean_text(row.get("CID", "")),
                            "Canonical_SMILES": smiles,
                            "SourceDatasets": _clean_text(row.get("SourceDatasets", "")),
                            "SourceClasses": _clean_text(row.get("SourceClasses", "")),
                            "MatchedRuleID": rule.rule_id,
                            "MatchedRuleName": rule.rule_name,
                            "CompositeRuleName": rule.composite_rule_name,
                            "MatchedSMIRKS": rule.smirks,
                            "ScreenMode": mode,
                            "ProductCount": str(len(products)) if mode == "reaction" else "",
                            "ProductSMILESPreview": ";".join(products[:5]),
                        }
                    )

                if matched_any:
                    stats.compounds_with_any_match += 1

                if progress_every and stats.input_rows_scanned % progress_every == 0:
                    progress_state = {
                        "considered": stats.compounds_considered,
                        "matched": stats.compounds_with_any_match,
                        "rule_hits": stats.matched_compound_rule_pairs,
                        "products": stats.generated_product_count,
                    }
                    if progress_bar is not None:
                        progress_bar.set_postfix(progress_state)
                    logger.info(
                        "scanned %s rows, considered %s compounds, %s matches",
                        stats.input_rows_scanned,
                        stats.compounds_considered,
                        stats.matched_compound_rule_pairs,
                    )
        finally:
            if progress_bar is not None:
                progress_bar.set_postfix(
                    {
                        "considered": stats.compounds_considered,
                        "matched": stats.compounds_with_any_match,
                        "rule_hits": stats.matched_compound_rule_pairs,
                        "products": stats.generated_product_count,
                    }
                )
                progress_bar.close()

    stats.unique_rule_names_with_matches = len(rule_name_counter)
    stats.unique_smirks_with_matches = len(matched_smirks)
    stats.matches_by_rule_name = dict(sorted(rule_name_counter.items()))
    stats.matches_by_composite_rule_name = dict(sorted(composite_counter.items()))

    if stats_json is not None:
        stats_json.parent.mkdir(parents=True, exist_ok=True)
        with open(stats_json, "w", encoding="utf-8") as f:
            json.dump(asdict(stats), f, indent=2)

    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pre-screen cleaned compounds against cached EAWAG-BBD rule templates",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--compounds",
        type=Path,
        default=config.DATA_DIR / "compounds_cleaned_xenobiotics_v1.csv",
        help="Cleaned compounds CSV",
    )
    parser.add_argument(
        "--rules",
        type=Path,
        default=config.RULES_CACHE_PATH,
        help="Cached rules JSON",
    )
    parser.add_argument("--output", type=Path, required=True, help="Rule-match output CSV")
    parser.add_argument("--stats-json", type=Path, default=None, help="Optional stats JSON")
    parser.add_argument("--limit", type=int, default=None, help="Max compounds to consider")
    parser.add_argument(
        "--start-row",
        type=int,
        default=0,
        help="Zero-based raw input data row offset to start screening from",
    )
    parser.add_argument(
        "--row-count",
        type=int,
        default=None,
        help="Maximum raw input data rows to scan after --start-row",
    )
    parser.add_argument(
        "--mode",
        choices=["template", "reaction"],
        default="template",
        help=(
            "template checks only reactant-side rule templates; reaction runs "
            "SMIRKS and keeps only rules with valid products"
        ),
    )
    parser.add_argument(
        "--source-dataset-contains",
        type=str,
        default=None,
        help="Only consider rows whose SourceDatasets contains this text",
    )
    parser.add_argument(
        "--source-class-contains",
        type=str,
        default=None,
        help="Only consider rows whose SourceClasses contains this text",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50000,
        help="Log progress every N scanned input rows; 0 disables progress logs",
    )
    parser.add_argument(
        "--progress-bar",
        action="store_true",
        help="Show a tqdm progress bar while screening compounds",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> PrescreenStats:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    stats = prescreen_rules(
        compounds_csv=args.compounds,
        rules_json=args.rules,
        output_csv=args.output,
        stats_json=args.stats_json,
        limit=args.limit,
        source_dataset_contains=args.source_dataset_contains,
        source_class_contains=args.source_class_contains,
        mode=args.mode,
        progress_every=args.progress_every,
        show_progress=args.progress_bar,
        start_row=args.start_row,
        row_count=args.row_count,
    )
    print(json.dumps(asdict(stats), indent=2))
    return stats


if __name__ == "__main__":
    main()
