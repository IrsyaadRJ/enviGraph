"""Quantify and scrub overlap between synthetic corpora and enviPath folds.

Why this exists
---------------
Fine-tune/test splits are constructed at fine-tuning time, so any reaction in
``bbd.json`` / ``sludge.json`` / ``soil.json`` may end up in a test or
validation fold. Overlap is therefore reported against the *entire* fold, which
is the conservative bound on leakage.

The EAWAG-BBD rule library is a fixed enviPath library curated from BBD rather
than re-derived from a train split. Two consequences shape this report:

1. Exact ``parent>>product`` overlap between a corpus and a fold is true
   leakage to remove. ``check_corpus_against_folds`` finds it and
   ``scrub_corpus_against_folds`` removes it.
2. Rules reproducing a fold reaction represent template coverage rather than
   deletable leakage, and ``rule_reproducibility`` measures it per reaction so
   each fold can be stratified into template-reproducible vs template-novel
   subsets for downstream evaluation.

Both overlap levels use two canonicalizations: ``iso`` (stereochemistry kept,
exact) and ``flat`` (stereochemistry stripped, the safety-relevant number).
Both sides are normalized identically (largest organic fragment, then RDKit
canonical SMILES) to avoid isomeric/non-isomeric undercounting.

Example
-------
    envibiosynth leakage \\
      --fold bbd=data/envipath/bbd.json \\
      --fold sludge=data/envipath/sludge.json \\
      --fold soil=data/envipath/soil.json \\
      --corpus pesticides=output/biotransformation_dataset.csv \\
      --rules data/rules.json \\
      --output-dir analysis/leakage
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from rdkit import RDLogger, rdBase

from envibiosynth.chem_utils import (
    count_heavy_atoms,
    get_largest_fragment,
    smiles_to_mol,
    standardize_smiles,
)

# Fold/corpus SMILES include some malformed structures; their RDKit valence and
# aromaticity messages are expected and would otherwise flood the log.
RDLogger.DisableLog("rdApp.*")

logger = logging.getLogger(__name__)

EXAMPLE_CAP = 5000  # max example rows dumped per overlap CSV
csv.field_size_limit(10_000_000)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

class Canonicalizer:
    """Largest-organic-fragment + RDKit canonical SMILES, cached.

    The same instance normalizes both fold and corpus sides so comparisons are
    apples-to-apples. Caching matters: corpora can have millions of rows but far
    fewer unique SMILES.
    """

    def __init__(self) -> None:
        self._cache: dict[tuple[str, bool, bool], Optional[str]] = {}

    def norm(self, smiles: str, isomeric: bool, clear_isotopes: bool = False) -> Optional[str]:
        if not smiles or not isinstance(smiles, str):
            return None
        key = (smiles, isomeric, clear_isotopes)
        cached = self._cache.get(key, False)
        if cached is not False:
            return cached  # str or None
        frag = get_largest_fragment(smiles) or smiles
        result = standardize_smiles(frag, isomeric=isomeric, clear_isotopes=clear_isotopes)
        self._cache[key] = result
        return result


# ---------------------------------------------------------------------------
# Fold loading
# ---------------------------------------------------------------------------

class Fold:
    """Canonical sets extracted from one enviPath package JSON."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.num_reactions = 0
        self.parents: dict[bool, set] = {True: set(), False: set()}
        self.products: dict[bool, set] = {True: set(), False: set()}
        self.compounds: dict[bool, set] = {True: set(), False: set()}
        self.pairs: dict[bool, set] = {True: set(), False: set()}
        self.raw_main_pairs: list[tuple[str, str]] = []


def _largest_by_heavy(smiles_list: list[str]) -> Optional[str]:
    """Return the largest-organic-fragment SMILES with the most heavy atoms."""
    best, best_n = None, -1
    for smi in smiles_list:
        frag = get_largest_fragment(smi) or smi
        n = count_heavy_atoms(frag)
        if n > best_n:
            best, best_n = frag, n
    return best


def load_fold(label: str, path: str, canon: Canonicalizer) -> Fold:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    fold = Fold(label)
    reactions = data.get("reactions", [])
    fold.num_reactions = len(reactions)

    for rxn in reactions:
        educts = [e.get("smiles") for e in rxn.get("educts", []) if e.get("smiles")]
        products = [p.get("smiles") for p in rxn.get("products", []) if p.get("smiles")]
        if not educts or not products:
            continue

        main_parent = _largest_by_heavy(educts)
        main_product = _largest_by_heavy(products)
        if main_parent and main_product:
            fold.raw_main_pairs.append((main_parent, main_product))

        for iso in (True, False):
            for smi in educts:
                c = canon.norm(smi, iso)
                if c:
                    fold.parents[iso].add(c)
                    fold.compounds[iso].add(c)
            for smi in products:
                c = canon.norm(smi, iso)
                if c:
                    fold.products[iso].add(c)
                    fold.compounds[iso].add(c)
            cp = canon.norm(main_parent, iso) if main_parent else None
            cq = canon.norm(main_product, iso) if main_product else None
            if cp and cq:
                fold.pairs[iso].add((cp, cq))

    logger.info(
        "Loaded fold '%s': %d reactions | iso parents=%d products=%d pairs=%d",
        label,
        fold.num_reactions,
        len(fold.parents[True]),
        len(fold.products[True]),
        len(fold.pairs[True]),
    )
    return fold


# ---------------------------------------------------------------------------
# Corpus reading
# ---------------------------------------------------------------------------

def iter_corpus(path: str, parent_col: str, product_col: str):
    """Yield (raw_parent, raw_product) from a .txt (``p>>q``) or .csv/.tsv corpus."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".txt":
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or ">>" not in line:
                    continue
                parent, _, product = line.partition(">>")
                parent, product = parent.strip(), product.strip()
                if parent and product:
                    yield parent, product
    elif ext in (".csv", ".tsv"):
        delim = "\t" if ext == ".tsv" else ","
        with open(path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delim)
            if (
                parent_col not in (reader.fieldnames or [])
                or product_col not in (reader.fieldnames or [])
            ):
                raise SystemExit(
                    f"{path}: expected columns '{parent_col}' and '{product_col}', "
                    f"found {reader.fieldnames}"
                )
            for row in reader:
                parent = (row.get(parent_col) or "").strip()
                product = (row.get(product_col) or "").strip()
                if parent and product:
                    yield parent, product
    else:
        raise SystemExit(f"Unsupported corpus extension: {ext} ({path})")


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)


def canonicalization_isomeric(policy: str) -> bool:
    if policy == "flat":
        return False
    if policy == "iso":
        return True
    raise SystemExit("--scrub-canonicalization must be 'flat' or 'iso'")


# ---------------------------------------------------------------------------
# Corpus vs fold overlap
# ---------------------------------------------------------------------------

def check_corpus_against_folds(
    corpus_label,
    corpus_path,
    parent_col,
    product_col,
    folds,
    canon,
    output_dir,
):
    """Stream a corpus once; accumulate overlap stats against every fold."""
    acc = {
        f.label: {
            iso: {
                "parents": set(),
                "products": set(),
                "compounds": set(),
                "pairs": set(),
                "pair_rows": 0,
                "parent_rows": 0,
            }
            for iso in (True, False)
        }
        for f in folds
    }
    pair_examples = {f.label: [] for f in folds}

    n_rows = n_bad = 0
    unique_pairs_iso = set()

    for raw_parent, raw_product in iter_corpus(corpus_path, parent_col, product_col):
        n_rows += 1
        cp_iso = canon.norm(raw_parent, True)
        cq_iso = canon.norm(raw_product, True)
        if cp_iso is None or cq_iso is None:
            n_bad += 1
            continue
        cp_flat = canon.norm(raw_parent, False)
        cq_flat = canon.norm(raw_product, False)
        unique_pairs_iso.add((cp_iso, cq_iso))

        for fold in folds:
            slot = acc[fold.label]
            for iso, cp, cq in ((True, cp_iso, cq_iso), (False, cp_flat, cq_flat)):
                if cp is None or cq is None:
                    continue
                s = slot[iso]
                if cp in fold.parents[iso]:
                    s["parents"].add(cp)
                    s["parent_rows"] += 1
                if cq in fold.products[iso]:
                    s["products"].add(cq)
                if cp in fold.compounds[iso]:
                    s["compounds"].add(cp)
                if cq in fold.compounds[iso]:
                    s["compounds"].add(cq)
                if (cp, cq) in fold.pairs[iso]:
                    s["pairs"].add((cp, cq))
                    s["pair_rows"] += 1
                    if iso and len(pair_examples[fold.label]) < EXAMPLE_CAP:
                        pair_examples[fold.label].append(
                            {"parent_smiles": cp, "product_smiles": cq}
                        )

        if n_rows % 200000 == 0:
            logger.info("  %s: scanned %d rows", corpus_label, n_rows)

    logger.info(
        "Corpus '%s': %d rows (%d unparsable), %d unique iso pairs",
        corpus_label,
        n_rows,
        n_bad,
        len(unique_pairs_iso),
    )

    os.makedirs(output_dir, exist_ok=True)
    rows = []
    for fold in folds:
        ex = pair_examples[fold.label]
        if ex:
            ep = os.path.join(output_dir, f"{corpus_label}__{fold.label}_pair_matches.csv")
            with open(ep, "w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["parent_smiles", "product_smiles"])
                w.writeheader()
                w.writerows(ex)

        a = acc[fold.label]
        row = {
            "corpus": corpus_label,
            "fold": fold.label,
            "corpus_rows": n_rows,
            "corpus_unique_pairs": len(unique_pairs_iso),
            "corpus_unparsable_rows": n_bad,
            "fold_reactions": fold.num_reactions,
            "fold_parents": len(fold.parents[True]),
            "fold_products": len(fold.products[True]),
            "fold_pairs": len(fold.pairs[True]),
            "fold_compounds": len(fold.compounds[True]),
            "iso_pair_overlap": len(a[True]["pairs"]),
            "iso_pair_rows": a[True]["pair_rows"],
            "iso_parent_overlap": len(a[True]["parents"]),
            "iso_parent_rows": a[True]["parent_rows"],
            "iso_product_overlap": len(a[True]["products"]),
            "iso_compound_overlap": len(a[True]["compounds"]),
            "flat_pair_overlap": len(a[False]["pairs"]),
            "flat_pair_rows": a[False]["pair_rows"],
            "flat_parent_overlap": len(a[False]["parents"]),
            "flat_parent_rows": a[False]["parent_rows"],
            "flat_product_overlap": len(a[False]["products"]),
            "flat_compound_overlap": len(a[False]["compounds"]),
        }
        row["flat_pair_overlap_frac"] = round(
            len(a[False]["pairs"]) / (len(fold.pairs[False]) or 1), 4
        )
        row["flat_parent_overlap_frac"] = round(
            len(a[False]["parents"]) / (len(fold.parents[False]) or 1), 4
        )
        rows.append(row)
    return rows


def scrub_corpus_against_folds(
    corpus_label,
    corpus_path,
    folds,
    canon,
    *,
    output_txt,
    removed_pairs_csv,
    substrate_overlap_csv,
    manifest_json,
    fold_paths,
    rules_path=None,
    canonicalization="flat",
    downstream_smiles_policy="unrecorded",
):
    """Write a pure-filter copy of a text corpus with exact fold pairs removed."""
    if os.path.splitext(corpus_path)[1].lower() != ".txt":
        raise SystemExit("scrub mode currently supports parent>>product .txt corpora only")

    isomeric = canonicalization_isomeric(canonicalization)
    os.makedirs(os.path.dirname(output_txt) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(removed_pairs_csv) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(substrate_overlap_csv) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(manifest_json) or ".", exist_ok=True)

    removed_fieldnames = [
        "row_index",
        "raw_parent_smiles",
        "raw_product_smiles",
        "canonical_parent_smiles",
        "canonical_product_smiles",
        "matching_folds",
    ]
    substrate: dict[tuple[str, str], dict] = {}
    removed_by_fold: Counter[str] = Counter()
    flat_pair_counts: Counter[tuple[str, str]] = Counter()
    removed_unique_pairs: set[tuple[str, str]] = set()

    input_rows = 0
    output_rows = 0
    removed_rows = 0
    malformed_rows = 0
    unparsable_rows = 0

    with (
        open(corpus_path, "r", encoding="utf-8") as in_f,
        open(output_txt, "w", encoding="utf-8", newline="") as out_f,
        open(removed_pairs_csv, "w", encoding="utf-8", newline="") as removed_f,
    ):
        removed_writer = csv.DictWriter(removed_f, fieldnames=removed_fieldnames)
        removed_writer.writeheader()

        for raw_index, line in enumerate(in_f, start=1):
            value = line.strip()
            if not value:
                continue
            if value.count(">>") != 1:
                malformed_rows += 1
                continue
            raw_parent, raw_product = (part.strip() for part in value.split(">>", 1))
            if not raw_parent or not raw_product:
                malformed_rows += 1
                continue

            input_rows += 1
            cp = canon.norm(raw_parent, isomeric)
            cq = canon.norm(raw_product, isomeric)
            if cp is None or cq is None:
                unparsable_rows += 1
                out_f.write(f"{raw_parent}>>{raw_product}\n")
                output_rows += 1
                continue

            pair = (cp, cq)
            flat_pair_counts[pair] += 1
            matching_folds = [fold.label for fold in folds if pair in fold.pairs[isomeric]]
            if matching_folds:
                removed_rows += 1
                removed_unique_pairs.add(pair)
                for fold_label in matching_folds:
                    removed_by_fold[fold_label] += 1
                removed_writer.writerow(
                    {
                        "row_index": raw_index,
                        "raw_parent_smiles": raw_parent,
                        "raw_product_smiles": raw_product,
                        "canonical_parent_smiles": cp,
                        "canonical_product_smiles": cq,
                        "matching_folds": ";".join(matching_folds),
                    }
                )
                continue

            for fold in folds:
                if cp in fold.parents[isomeric]:
                    key = (fold.label, cp)
                    row = substrate.setdefault(
                        key,
                        {
                            "corpus": corpus_label,
                            "fold": fold.label,
                            "canonical_parent_smiles": cp,
                            "example_raw_parent_smiles": raw_parent,
                            "row_count": 0,
                        },
                    )
                    row["row_count"] += 1

            out_f.write(f"{raw_parent}>>{raw_product}\n")
            output_rows += 1

    with open(substrate_overlap_csv, "w", encoding="utf-8", newline="") as fh:
        fieldnames = [
            "corpus",
            "fold",
            "canonical_parent_smiles",
            "example_raw_parent_smiles",
            "row_count",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for key in sorted(substrate):
            writer.writerow(substrate[key])

    duplicate_pair_rows = sum(max(0, count - 1) for count in flat_pair_counts.values())
    fold_sha256 = {label: sha256_file(path) for label, path in sorted(fold_paths.items())}
    manifest = {
        "canonicalization_policy": canonicalization,
        "command": " ".join(sys.argv),
        "corpus_label": corpus_label,
        "deterministic_order_policy": "preserve_input_order_filter_only",
        "downstream_smiles_policy": downstream_smiles_policy,
        "duplicate_input_pair_rows": duplicate_pair_rows,
        "fold_paths": dict(sorted(fold_paths.items())),
        "fold_sha256": fold_sha256,
        "input_corpus": corpus_path,
        "input_line_count": input_rows,
        "input_sha256": sha256_file(corpus_path),
        "malformed_input_rows": malformed_rows,
        "output_line_count": output_rows,
        "output_sha256": sha256_file(output_txt),
        "python_version": sys.version.split()[0],
        "rdkit_version": rdBase.rdkitVersion,
        "removed_by_fold": dict(sorted(removed_by_fold.items())),
        "removed_line_count": removed_rows,
        "removed_pairs_csv": removed_pairs_csv,
        "removed_unique_pairs": len(removed_unique_pairs),
        "rules_json": rules_path or "",
        "rules_sha256": sha256_file(rules_path) if rules_path else "",
        "scrub_policy": "remove_exact_fold_pairs_only",
        "scrubbed_output": output_txt,
        "substrate_overlap_csv": substrate_overlap_csv,
        "substrate_overlap_unique_parents": len(substrate),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "unparsable_input_rows": unparsable_rows,
    }
    write_json(manifest_json, manifest)
    logger.info(
        "Scrubbed %s: %d -> %d rows (%d removed)",
        corpus_label,
        input_rows,
        output_rows,
        removed_rows,
    )
    return manifest


# ---------------------------------------------------------------------------
# Template reproducibility (EAWAG-BBD circularity / stratification)
# ---------------------------------------------------------------------------

def rule_reproducibility(folds, rules_path, output_dir):
    """Per fold: which reactions the cached SMIRKS regenerate from the parent."""
    from envibiosynth.reaction_engine import ReactionEngine

    with open(rules_path, "r", encoding="utf-8") as fh:
        rules = json.load(fh)
    engine = ReactionEngine(rules)
    logger.info("Rule reproducibility: %d compiled rules", engine.num_rules)

    os.makedirs(output_dir, exist_ok=True)
    agg = []
    for fold in folds:
        per_path = os.path.join(output_dir, f"{fold.label}_rule_reproducibility.csv")
        reproduced = total = 0
        with open(per_path, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(
                fh,
                fieldnames=[
                    "parent_smiles",
                    "product_smiles",
                    "reproducible",
                    "n_reproducing_rules",
                    "reproducing_rule_ids",
                    "reproducing_rule_names",
                ],
            )
            w.writeheader()
            for raw_parent, raw_product in fold.raw_main_pairs:
                target = standardize_smiles(raw_product, isomeric=False)
                mol = smiles_to_mol(raw_parent)
                if mol is None or target is None:
                    continue
                total += 1
                parent_canon = standardize_smiles(raw_parent, isomeric=True) or raw_parent
                hits_ids, hits_names = [], []
                for r in engine.apply_all_rules(mol, parent_canon):
                    if standardize_smiles(r["product_smiles"], isomeric=False) == target:
                        hits_ids.append(r["rule_id"])
                        hits_names.append(r.get("rule_name", ""))
                ok = bool(hits_ids)
                reproduced += int(ok)
                w.writerow(
                    {
                        "parent_smiles": parent_canon,
                        "product_smiles": standardize_smiles(raw_product, isomeric=True) or raw_product,
                        "reproducible": int(ok),
                        "n_reproducing_rules": len(set(hits_ids)),
                        "reproducing_rule_ids": ";".join(sorted(set(hits_ids))),
                        "reproducing_rule_names": ";".join(sorted(set(hits_names))),
                    }
                )
        frac = round(reproduced / total, 4) if total else 0.0
        logger.info(
            "Fold '%s': %d/%d reproducible by cached SMIRKS (%.1f%%) -> %s",
            fold.label,
            reproduced,
            total,
            100 * frac,
            per_path,
        )
        agg.append(
            {
                "fold": fold.label,
                "reactions_evaluated": total,
                "reactions_reproduced": reproduced,
                "reproducible_fraction": frac,
                "template_novel": total - reproduced,
            }
        )

    out = os.path.join(output_dir, "rule_reproducibility_summary.csv")
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "fold",
                "reactions_evaluated",
                "reactions_reproduced",
                "reproducible_fraction",
                "template_novel",
            ],
        )
        w.writeheader()
        w.writerows(agg)
    return agg


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def write_summary(summary_rows, repro_rows, output_dir, summary_csv):
    fieldnames = [
        "corpus",
        "fold",
        "corpus_rows",
        "corpus_unique_pairs",
        "corpus_unparsable_rows",
        "fold_reactions",
        "fold_parents",
        "fold_products",
        "fold_pairs",
        "fold_compounds",
        "iso_pair_overlap",
        "iso_pair_rows",
        "iso_parent_overlap",
        "iso_parent_rows",
        "iso_product_overlap",
        "iso_compound_overlap",
        "flat_pair_overlap",
        "flat_pair_rows",
        "flat_parent_overlap",
        "flat_parent_rows",
        "flat_product_overlap",
        "flat_compound_overlap",
        "flat_pair_overlap_frac",
        "flat_parent_overlap_frac",
    ]
    if summary_rows:
        with open(summary_csv, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(summary_rows)

    md = os.path.join(output_dir, "leakage_summary.md")
    with open(md, "w", encoding="utf-8") as fh:
        fh.write("# Leakage Check Summary\n\n")
        fh.write(
            "`flat_*` columns strip stereochemistry and are the "
            "safety-relevant overlap numbers.\n\n"
        )
        if summary_rows:
            fh.write("## Corpus vs fold overlap (exact-pair leakage to remove)\n\n")
            fh.write(
                "| Corpus | Fold | Flat pairs | Flat pair rows | "
                "Flat parents (of fold) | Parent frac | Flat compounds (of fold) |\n"
            )
            fh.write("|:--|:--|--:|--:|--:|--:|--:|\n")
            for r in summary_rows:
                fh.write(
                    f"| {r['corpus']} | {r['fold']} | {r['flat_pair_overlap']} | "
                    f"{r['flat_pair_rows']} | {r['flat_parent_overlap']}/{r['fold_parents']} "
                    f"| {r['flat_parent_overlap_frac']} | "
                    f"{r['flat_compound_overlap']}/{r['fold_compounds']} |\n"
                )
        if repro_rows:
            fh.write("\n## Template reproducibility (BBD circularity / stratification)\n\n")
            fh.write(
                "Reactions the cached SMIRKS regenerate from the parent with no "
                "model. High = template-coverage measurement, not generalization. "
                "`template_novel` is the subset where a template-free model can "
                "show real gain.\n\n"
            )
            fh.write("| Fold | Reactions | Reproduced | Fraction | Template-novel |\n")
            fh.write("|:--|--:|--:|--:|--:|\n")
            for r in repro_rows:
                fh.write(
                    f"| {r['fold']} | {r['reactions_evaluated']} | "
                    f"{r['reactions_reproduced']} | {r['reproducible_fraction']} | "
                    f"{r['template_novel']} |\n"
                )
    logger.info("Wrote %s", md)


def parse_kv(values, what):
    out = []
    for item in values or []:
        if "=" not in item:
            raise SystemExit(f"--{what} expects label=path, got: {item}")
        label, path = item.split("=", 1)
        out.append((label.strip(), path.strip()))
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--fold",
        action="append",
        required=True,
        help="label=path to an enviPath package JSON (repeatable)",
    )
    ap.add_argument(
        "--corpus",
        action="append",
        default=[],
        help="label=path to a corpus .txt/.csv (repeatable)",
    )
    ap.add_argument("--parent-col", default="parent_smiles")
    ap.add_argument("--product-col", default="product_smiles")
    ap.add_argument(
        "--rules",
        default=None,
        help="data/rules.json for the template-reproducibility metric",
    )
    ap.add_argument("--output-dir", default="analysis/leakage")
    ap.add_argument("--summary-csv", default=None)
    ap.add_argument(
        "--scrub-output-txt",
        default=None,
        help="Write a .txt corpus with exact fold pairs removed",
    )
    ap.add_argument(
        "--removed-pairs-csv",
        default=None,
        help="CSV of rows removed by scrub mode",
    )
    ap.add_argument(
        "--substrate-overlap-csv",
        default=None,
        help="CSV of corpus parents that overlap fold parents without exact-pair leakage",
    )
    ap.add_argument(
        "--scrub-manifest-json",
        default=None,
        help="JSON manifest for scrubbed corpus",
    )
    ap.add_argument("--scrub-canonicalization", choices=["flat", "iso"], default="flat")
    ap.add_argument("--downstream-smiles-policy", default="unrecorded")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    args = parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    summary_csv = args.summary_csv or os.path.join(args.output_dir, "leakage_summary.csv")
    canon = Canonicalizer()

    fold_specs = parse_kv(args.fold, "fold")
    fold_paths = {label: path for label, path in fold_specs}
    folds = [load_fold(label, path, canon) for label, path in fold_specs]
    corpus_specs = parse_kv(args.corpus, "corpus")

    summary_rows = []
    for label, path in corpus_specs:
        logger.info("Checking corpus '%s' (%s)", label, path)
        summary_rows.extend(
            check_corpus_against_folds(
                label,
                path,
                args.parent_col,
                args.product_col,
                folds,
                canon,
                args.output_dir,
            )
        )

    scrub_requested = bool(args.scrub_output_txt)
    if scrub_requested:
        if len(corpus_specs) != 1:
            raise SystemExit("--scrub-output-txt requires exactly one --corpus")
        corpus_label, corpus_path = corpus_specs[0]
        removed_pairs_csv = args.removed_pairs_csv or os.path.join(
            args.output_dir, "removed_exact_pairs.csv"
        )
        substrate_overlap_csv = args.substrate_overlap_csv or os.path.join(
            args.output_dir, "substrate_overlap_by_fold.csv"
        )
        scrub_manifest_json = args.scrub_manifest_json or os.path.join(
            args.output_dir, "scrub_manifest.json"
        )
        scrub_corpus_against_folds(
            corpus_label,
            corpus_path,
            folds,
            canon,
            output_txt=args.scrub_output_txt,
            removed_pairs_csv=removed_pairs_csv,
            substrate_overlap_csv=substrate_overlap_csv,
            manifest_json=scrub_manifest_json,
            fold_paths=fold_paths,
            rules_path=args.rules,
            canonicalization=args.scrub_canonicalization,
            downstream_smiles_policy=args.downstream_smiles_policy,
        )

    repro_rows = rule_reproducibility(folds, args.rules, args.output_dir) if args.rules else []

    if summary_rows or repro_rows:
        write_summary(summary_rows, repro_rows, args.output_dir, summary_csv)
    else:
        logger.warning("No corpora and no --rules given; nothing to report.")


if __name__ == "__main__":
    main()
