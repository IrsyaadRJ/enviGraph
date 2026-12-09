"""Build auditable, training-ready Phase 1A QC variants from a generated reaction CSV.

Consumes an already-generated EAWAG-BBD depth-1 reaction CSV (without running
reaction chemistry) and writes a deterministic family of training corpora plus
audit manifests and dropped-row sidecars.

The pipeline is a single deterministic chain where each named variant is a
cumulative snapshot, and rule capping runs *after* concrete-SMILES filtering
and exact-pair fold scrubbing (otherwise per-rule counts drift below the cap):

    raw_tagged
      -> dedup (canonical parent>>product)
      -> isotope_clean        (isotope handling; see --isotope-policy)
      -> atom_delta_filtered  (asymmetric heavy-atom gain/loss bounds)
      -> concrete_clean       (drop canonical SMILES carrying '~' or '*')
      -> exact-pair fold scrub (BBD/Soil/Sludge; gated by --fold)
      -> balanced_rule_cap    (cap common rules, keep all rare-rule rows)
      -> qc_final

``substrate_clean`` is a parallel branch off the exact-pair-scrubbed set that
additionally removes rows whose parent is an evaluation-fold substrate, then
applies the same rule cap.

Canonicalization (largest organic fragment + RDKit canonical SMILES) is shared
with ``envibiosynth.leakage_check`` so the internal exact-pair scrub matches
the external leakage check exactly.

Example
-------
    envibiosynth curate \\
      --input-csv output/psd_depth1/biotransformation_psd_depth1.csv \\
      --dataset-name merged_xenobiotics_v1_depth1 \\
      --rules-json data/rules.json \\
      --output-dir output/psd_depth1/training_variants \\
      --rule-system bbd_envipath \\
      --source-label merged_xenobiotics_v1 \\
      --stereo-policy non_isomeric \\
      --isotope-policy normalize \\
      --max-heavy-atom-loss 45 \\
      --rule-cap 36526 \\
      --fold bbd=data/envipath/bbd.json \\
      --fold soil=data/envipath/soil.json \\
      --fold sludge=data/envipath/sludge.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from envibiosynth.chem_utils import count_heavy_atoms, get_largest_fragment
from envibiosynth.leakage_check import Canonicalizer, load_fold

try:  # rdkit is required for real runs but the module stays importable without it
    from rdkit import rdBase
except ImportError:  # pragma: no cover - non-RDKit hosts
    rdBase = None

logger = logging.getLogger(__name__)

ISOTOPE_PATTERN = re.compile(r"\[\d+[A-Za-z]")

# Isotope handling policies: ``normalize`` strips isotope labels during
# canonicalization (keeping the row); ``drop`` removes the row; ``keep`` is a no-op.
ISOTOPE_POLICIES = ("keep", "drop", "normalize")


def resolve_isotope_policy(isotope_policy: str, drop_isotopes: bool) -> str:
    """Resolve the legacy ``drop_isotopes`` flag against ``isotope_policy``."""
    if isotope_policy not in ISOTOPE_POLICIES:
        raise SystemExit(f"--isotope-policy must be one of {ISOTOPE_POLICIES}")
    if drop_isotopes:
        if isotope_policy not in ("keep", "drop"):
            raise SystemExit(
                f"--drop-isotopes conflicts with --isotope-policy {isotope_policy}; "
                "use one or the other"
            )
        return "drop"
    return isotope_policy


PREFERRED_INPUT_COLUMNS = [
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

COMPUTED_TAG_COLUMNS = [
    "corpus_source",
    "rule_system",
    "source_label",
    "stereo_policy",
    "parent_smiles_canonical",
    "product_smiles_canonical",
    "rxn_canonical",
    "parent_has_isotope",
    "product_has_isotope",
    "has_isotope",
    "isotope_normalized",
    "query_or_dummy_smiles",
    "parent_heavy_atoms",
    "product_heavy_atoms",
    "heavy_atom_delta",
    "abs_heavy_atom_delta",
    "variant_name",
    "qc_keep",
    "qc_drop_reason",
    "final_qc_keep",
    "final_qc_drop_reason",
]

MAIN_VARIANTS = [
    "raw_tagged",
    "isotope_clean",
    "atom_delta_filtered",
    "balanced_rule_cap",
    "qc_final",
]
BRANCH_VARIANTS = ["substrate_clean"]
ALL_VARIANTS = MAIN_VARIANTS + BRANCH_VARIANTS

REQUIRED_INPUT_COLUMNS = {"parent_smiles", "product_smiles", "smirks"}


# ---------------------------------------------------------------------------
# Small IO helpers
# ---------------------------------------------------------------------------

def clean_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def has_isotope(smiles: str) -> bool:
    return bool(ISOTOPE_PATTERN.search(smiles or ""))


QUERY_DUMMY_PATTERN = re.compile(r"[~*]")


def has_query_or_dummy(smiles: str) -> bool:
    """True if a (canonical) SMILES carries a query bond ('~') or dummy atom ('*')."""
    return bool(QUERY_DUMMY_PATTERN.search(smiles or ""))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def read_reaction_csv(path: Path, row_limit: Optional[int] = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        na_values=[],
        nrows=row_limit,
    )
    missing = sorted(REQUIRED_INPUT_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in {path}: {', '.join(missing)}")
    return df


def count_rules_in_json(path: Optional[Path]) -> int:
    if path is None or not path.exists():
        return 0
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return 0
    if isinstance(payload, list):
        return len(
            {clean_text(r.get("smirks")) for r in payload if isinstance(r, dict) and r.get("smirks")}
        )
    return 0


# ---------------------------------------------------------------------------
# Canonicalization + heavy-atom analysis (shared with leakage_check)
# ---------------------------------------------------------------------------

def stereo_isomeric(policy: str) -> bool:
    if policy == "non_isomeric":
        return False
    if policy == "isomeric":
        return True
    raise SystemExit("--stereo-policy must be 'non_isomeric' or 'isomeric'")


def build_canonical_maps(
    smiles_values: Iterable[str],
    canon: Canonicalizer,
    isomeric: bool,
    clear_isotopes: bool = False,
) -> tuple[dict[str, Optional[str]], dict[str, int]]:
    """Return canonical-SMILES and heavy-atom maps over unique input SMILES."""
    canon_map: dict[str, Optional[str]] = {}
    heavy_map: dict[str, int] = {}
    for smiles in smiles_values:
        if smiles in canon_map:
            continue
        canon_map[smiles] = canon.norm(smiles, isomeric, clear_isotopes=clear_isotopes)
        frag = get_largest_fragment(smiles) or smiles
        heavy_map[smiles] = count_heavy_atoms(frag)
    return canon_map, heavy_map


# ---------------------------------------------------------------------------
# Tagged base construction
# ---------------------------------------------------------------------------

def build_tagged_base(
    df: pd.DataFrame,
    *,
    corpus_source: str,
    rule_system: str,
    source_label: str,
    stereo_policy: str,
    canon: Canonicalizer,
    isotope_policy: str = "keep",
) -> pd.DataFrame:
    """Add canonical keys, isotope flags, heavy-atom deltas, and provenance tags."""
    df = df.reset_index(drop=True).copy()
    for column in ("parent_smiles", "product_smiles", "smirks"):
        df[column] = df[column].map(clean_text)
    if "reaction_id" not in df.columns:
        df["reaction_id"] = ""
    df["reaction_id"] = df["reaction_id"].map(clean_text)

    if isotope_policy not in ISOTOPE_POLICIES:
        raise SystemExit(f"--isotope-policy must be one of {ISOTOPE_POLICIES}")
    isomeric = stereo_isomeric(stereo_policy)
    clear_isotopes = isotope_policy == "normalize"
    canon_map, heavy_map = build_canonical_maps(
        pd.unique(pd.concat([df["parent_smiles"], df["product_smiles"]], ignore_index=True)),
        canon,
        isomeric,
        clear_isotopes=clear_isotopes,
    )

    df["corpus_source"] = corpus_source
    df["rule_system"] = rule_system
    df["source_label"] = source_label
    df["stereo_policy"] = stereo_policy

    df["parent_smiles_canonical"] = df["parent_smiles"].map(canon_map).fillna("")
    df["product_smiles_canonical"] = df["product_smiles"].map(canon_map).fillna("")
    df["rxn_canonical"] = df["parent_smiles_canonical"] + ">>" + df["product_smiles_canonical"]

    df["parent_has_isotope"] = df["parent_smiles"].map(has_isotope)
    df["product_has_isotope"] = df["product_smiles"].map(has_isotope)
    df["has_isotope"] = df["parent_has_isotope"] | df["product_has_isotope"]
    df["isotope_normalized"] = df["has_isotope"] & clear_isotopes
    df["query_or_dummy_smiles"] = (
        df["parent_smiles_canonical"].map(has_query_or_dummy)
        | df["product_smiles_canonical"].map(has_query_or_dummy)
    )

    df["parent_heavy_atoms"] = df["parent_smiles"].map(heavy_map).fillna(0).astype(int)
    df["product_heavy_atoms"] = df["product_smiles"].map(heavy_map).fillna(0).astype(int)
    df["heavy_atom_delta"] = df["product_heavy_atoms"] - df["parent_heavy_atoms"]
    df["abs_heavy_atom_delta"] = df["heavy_atom_delta"].abs()

    parent_ok = df["parent_smiles_canonical"] != ""
    product_ok = df["product_smiles_canonical"] != ""
    not_identity = df["parent_smiles_canonical"] != df["product_smiles_canonical"]
    df["train_ready"] = parent_ok & product_ok & not_identity
    return df


# ---------------------------------------------------------------------------
# Deterministic filter pipeline
# ---------------------------------------------------------------------------

DEDUP_SORT_KEYS = ["parent_smiles_canonical", "product_smiles_canonical", "smirks", "rule_id", "reaction_id"]
CAP_SORT_KEYS = ["smirks", "parent_smiles_canonical", "product_smiles_canonical", "rule_id", "reaction_id"]


def _stable_sort(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    keys = [key for key in keys if key in df.columns]
    if not keys:
        return df
    return df.sort_values(keys, kind="mergesort")


def _rule_cap_overflow_index(base: pd.DataFrame, keep: pd.Series, rule_cap: int) -> pd.Index:
    """Indices of rows that exceed ``rule_cap`` per smirks, deterministically."""
    kept = _stable_sort(base.loc[keep], CAP_SORT_KEYS)
    rank = kept.groupby("smirks", sort=False).cumcount()
    return kept.index[rank >= rule_cap]


def _derive_rule_cap(
    base: pd.DataFrame, keep: pd.Series, percentile: float
) -> tuple[Optional[int], dict]:
    """Derive a corpus-specific cap from post-scrub per-rule row counts."""
    if not 0.0 < percentile <= 1.0:
        raise ValueError("rule_cap_percentile must be in the interval (0, 1]")
    counts = base.loc[keep, "smirks"].value_counts().to_numpy(dtype=np.int64)
    if counts.size == 0:
        return None, {
            "percentile": float(percentile),
            "unique_rules": 0,
            "min_rule_count": 0,
            "median_rule_count": 0.0,
            "max_rule_count": 0,
            "quantile_raw": None,
            "ceil_cap": None,
        }
    quantile_raw = float(np.quantile(counts, percentile))
    cap = int(np.ceil(quantile_raw))
    return cap, {
        "percentile": float(percentile),
        "unique_rules": int(counts.size),
        "min_rule_count": int(counts.min()),
        "median_rule_count": float(np.median(counts)),
        "max_rule_count": int(counts.max()),
        "quantile_raw": quantile_raw,
        "ceil_cap": cap,
    }


def run_pipeline(
    base: pd.DataFrame,
    *,
    isotope_policy: str,
    max_heavy_atom_gain: Optional[int],
    max_heavy_atom_loss: Optional[int],
    rule_cap: Optional[int],
    rule_cap_percentile: Optional[float],
    fold_pairs: set[tuple[str, str]],
    fold_parents: set[str],
) -> dict:
    """Run the cumulative pipeline; return per-variant index masks and reasons."""
    n = len(base)
    keep = base["train_ready"].copy()
    reason = pd.Series([""] * n, index=base.index, dtype=object)
    reason.loc[base.index[~keep]] = "not_train_ready"

    # Stage: dedup on canonical parent>>product (deterministic first wins).
    kept = _stable_sort(base.loc[keep], DEDUP_SORT_KEYS)
    dup_mask = kept.duplicated(subset=["parent_smiles_canonical", "product_smiles_canonical"], keep="first")
    dup_index = kept.index[dup_mask]
    reason.loc[dup_index] = "duplicate_canonical_pair"
    keep.loc[dup_index] = False
    idx_raw_tagged = base.index[keep]

    # Stage: isotope_clean.
    if isotope_policy == "drop":
        iso_index = base.index[keep & base["has_isotope"]]
        reason.loc[iso_index] = "isotope"
        keep.loc[iso_index] = False
    idx_isotope_clean = base.index[keep]

    # Stage: atom_delta_filtered (asymmetric gain/loss).
    if max_heavy_atom_gain is not None:
        gain_index = base.index[keep & (base["heavy_atom_delta"] > max_heavy_atom_gain)]
        reason.loc[gain_index] = "heavy_atom_gain_exceeds_max"
        keep.loc[gain_index] = False
    if max_heavy_atom_loss is not None:
        loss_index = base.index[keep & (base["heavy_atom_delta"] < -max_heavy_atom_loss)]
        reason.loc[loss_index] = "heavy_atom_loss_exceeds_max"
        keep.loc[loss_index] = False
    idx_atom_delta = base.index[keep]

    # Stage: concrete-SMILES guard ('~' query bonds / '*' dummy atoms).
    if "query_or_dummy_smiles" in base.columns:
        qd_index = base.index[keep & base["query_or_dummy_smiles"].astype(bool)]
        reason.loc[qd_index] = "query_or_dummy_smiles"
        keep.loc[qd_index] = False
    idx_concrete_clean = base.index[keep]

    # Stage: exact-pair fold scrub (BBD/Soil/Sludge). Must run before balancing.
    if fold_pairs:
        pair_keys = list(zip(base["parent_smiles_canonical"], base["product_smiles_canonical"]))
        in_fold = pd.Series([pair in fold_pairs for pair in pair_keys], index=base.index)
        scrub_index = base.index[keep & in_fold]
        reason.loc[scrub_index] = "exact_fold_pair_leakage"
        keep.loc[scrub_index] = False
    keep_after_scrub = keep.copy()
    idx_scrubbed = base.index[keep]

    if rule_cap is not None and rule_cap_percentile is not None:
        raise ValueError("rule_cap and rule_cap_percentile are mutually exclusive")
    if rule_cap is not None and rule_cap < 1:
        raise ValueError("rule_cap must be positive")

    applied_rule_cap = rule_cap
    rule_cap_derivation = None
    if rule_cap_percentile is not None:
        applied_rule_cap, rule_cap_derivation = _derive_rule_cap(
            base, keep_after_scrub, rule_cap_percentile
        )
    rule_cap_policy = (
        "corpus_percentile"
        if rule_cap_percentile is not None
        else "fixed"
        if rule_cap is not None
        else "none"
    )

    # Stage: balanced_rule_cap == qc_final (main chain).
    keep_main = keep.copy()
    if applied_rule_cap is not None:
        overflow = _rule_cap_overflow_index(base, keep_main, applied_rule_cap)
        reason.loc[overflow] = "rule_cap"
        keep_main.loc[overflow] = False
    idx_qc_final = base.index[keep_main]

    # Branch: substrate_clean (off the scrubbed set), then same cap.
    keep_substrate = keep_after_scrub.copy()
    substrate_removed = 0
    if fold_parents:
        substrate_mask = keep_substrate & base["parent_smiles_canonical"].isin(fold_parents)
        substrate_removed = int(substrate_mask.sum())
        keep_substrate.loc[base.index[substrate_mask]] = False
    if applied_rule_cap is not None:
        sub_overflow = _rule_cap_overflow_index(base, keep_substrate, applied_rule_cap)
        keep_substrate.loc[sub_overflow] = False
    idx_substrate = base.index[keep_substrate]

    return {
        "reason": reason,
        "qc_keep": keep_main,
        "variant_index": {
            "raw_tagged": idx_raw_tagged,
            "isotope_clean": idx_isotope_clean,
            "atom_delta_filtered": idx_atom_delta,
            "balanced_rule_cap": idx_qc_final,
            "qc_final": idx_qc_final,
            "substrate_clean": idx_substrate,
        },
        "exact_pair_scrubbed_index": idx_scrubbed,
        "concrete_clean_index": idx_concrete_clean,
        "substrate_removed_rows": substrate_removed,
        "rule_cap_policy": rule_cap_policy,
        "applied_rule_cap": applied_rule_cap,
        "rule_cap_derivation": rule_cap_derivation,
    }


# ---------------------------------------------------------------------------
# Variant writing + summaries
# ---------------------------------------------------------------------------

def order_columns(df: pd.DataFrame) -> list[str]:
    preferred = [c for c in PREFERRED_INPUT_COLUMNS if c in df.columns]
    extra_input = [
        c
        for c in df.columns
        if c not in preferred and c not in COMPUTED_TAG_COLUMNS and c not in {"train_ready"}
    ]
    tags = [c for c in COMPUTED_TAG_COLUMNS if c in df.columns]
    return preferred + extra_input + tags


def materialize_variant(
    base: pd.DataFrame,
    index: pd.Index,
    *,
    variant_name: str,
    final_qc_keep: pd.Series,
    final_qc_reason: pd.Series,
) -> pd.DataFrame:
    df = base.loc[index].copy()
    df = _stable_sort(df, DEDUP_SORT_KEYS)
    df["variant_name"] = variant_name
    df["qc_keep"] = True
    df["qc_drop_reason"] = ""
    df["final_qc_keep"] = final_qc_keep.loc[df.index].astype(bool)
    df["final_qc_drop_reason"] = final_qc_reason.loc[df.index]
    return df[order_columns(df)]


def write_variant_files(df: pd.DataFrame, csv_path: Path, txt_path: Path) -> dict:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    reactions = df["rxn_canonical"].tolist()
    txt_path.write_text("\n".join(reactions) + ("\n" if reactions else ""), encoding="utf-8")
    return {
        "csv_path": str(csv_path),
        "txt_path": str(txt_path),
        "csv_sha256": sha256_file(csv_path),
        "txt_sha256": sha256_file(txt_path),
        "txt_lines": len(reactions),
    }


def top_share(counts: list[int], n: int) -> float:
    total = sum(counts)
    if not total:
        return 0.0
    ordered = sorted(counts, reverse=True)
    return float(sum(ordered[:n]) / total)


def rule_frequency_table(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["smirks", "rule_id", "rule_name"], dropna=False)
        .agg(
            reaction_count=("rxn_canonical", "size"),
            unique_parent_count=("parent_smiles_canonical", "nunique"),
            unique_product_count=("product_smiles_canonical", "nunique"),
            isotope_rows=("has_isotope", "sum"),
        )
        .reset_index()
        .sort_values(["reaction_count", "smirks"], ascending=[False, True], kind="mergesort")
    )
    total = int(grouped["reaction_count"].sum())
    if total:
        grouped["reaction_share"] = grouped["reaction_count"] / total
        grouped["cumulative_reaction_share"] = grouped["reaction_share"].cumsum()
    else:
        grouped["reaction_share"] = 0.0
        grouped["cumulative_reaction_share"] = 0.0
    return grouped


def variant_summary_row(dataset_name: str, variant_name: str, df: pd.DataFrame, file_info: dict) -> dict:
    counts = (
        df.groupby("smirks", dropna=False)["rxn_canonical"].size().tolist() if not df.empty else []
    )
    return {
        "dataset": dataset_name,
        "variant": variant_name,
        "rows": len(df),
        "unique_parents": int(df["parent_smiles_canonical"].nunique()) if not df.empty else 0,
        "unique_products": int(df["product_smiles_canonical"].nunique()) if not df.empty else 0,
        "unique_smirks": int(df["smirks"].nunique()) if not df.empty else 0,
        "isotope_rows": int(df["has_isotope"].sum()) if not df.empty else 0,
        "top_5_rule_share": round(top_share(counts, 5), 6),
        "top_10_rule_share": round(top_share(counts, 10), 6),
        "top_20_rule_share": round(top_share(counts, 20), 6),
        "min_heavy_atom_delta": int(df["heavy_atom_delta"].min()) if not df.empty else 0,
        "max_heavy_atom_delta": int(df["heavy_atom_delta"].max()) if not df.empty else 0,
        "csv_path": file_info["csv_path"],
        "txt_path": file_info["txt_path"],
        "csv_sha256": file_info["csv_sha256"],
        "txt_sha256": file_info["txt_sha256"],
    }


# ---------------------------------------------------------------------------
# Fold loading for the internal exact-pair scrub
# ---------------------------------------------------------------------------

def load_fold_keys(
    fold_specs: list[tuple[str, str]],
    canon: Canonicalizer,
    isomeric: bool,
    clear_isotopes: bool = False,
) -> tuple[set[tuple[str, str]], set[str], dict[str, str]]:
    pairs: set[tuple[str, str]] = set()
    parents: set[str] = set()
    fold_paths: dict[str, str] = {}
    for label, path in fold_specs:
        if not Path(path).exists():
            raise FileNotFoundError(f"Fold '{label}' not found: {path}")
        fold = load_fold(label, path, canon)
        pairs |= fold.pairs[isomeric]
        parents |= fold.parents[isomeric]
        fold_paths[label] = path
    if clear_isotopes:
        renorm_pairs = {
            (canon.norm(p, isomeric, clear_isotopes=True), canon.norm(q, isomeric, clear_isotopes=True))
            for p, q in pairs
        }
        pairs = {(p, q) for p, q in renorm_pairs if p and q}
        parents = {canon.norm(p, isomeric, clear_isotopes=True) for p in parents}
        parents = {p for p in parents if p}
    return pairs, parents, fold_paths


def parse_kv(values: Optional[list[str]], what: str) -> list[tuple[str, str]]:
    out = []
    for item in values or []:
        if "=" not in item:
            raise SystemExit(f"--{what} expects label=path, got: {item}")
        label, path = item.split("=", 1)
        out.append((label.strip(), path.strip()))
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def build_corpus_variants(
    *,
    input_csv: Path,
    dataset_name: str,
    rules_json: Path,
    output_dir: Path,
    rule_system: str = "bbd_envipath",
    source_label: str = "",
    corpus_source: Optional[str] = None,
    stereo_policy: str = "non_isomeric",
    isotope_policy: str = "keep",
    drop_isotopes: bool = False,
    max_heavy_atom_gain: Optional[int] = None,
    max_heavy_atom_loss: Optional[int] = None,
    rule_cap: Optional[int] = None,
    rule_cap_percentile: Optional[float] = None,
    fold_specs: Optional[list[tuple[str, str]]] = None,
    row_limit: Optional[int] = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_source = corpus_source or dataset_name
    source_label = source_label or dataset_name
    isotope_policy = resolve_isotope_policy(isotope_policy, drop_isotopes)
    isomeric = stereo_isomeric(stereo_policy)
    canon = Canonicalizer()

    fold_specs = fold_specs or []
    fold_pairs, fold_parents, fold_paths = load_fold_keys(
        fold_specs, canon, isomeric, clear_isotopes=(isotope_policy == "normalize")
    )

    df = read_reaction_csv(input_csv, row_limit=row_limit)
    input_rows = len(df)
    base = build_tagged_base(
        df,
        corpus_source=corpus_source,
        rule_system=rule_system,
        source_label=source_label,
        stereo_policy=stereo_policy,
        canon=canon,
        isotope_policy=isotope_policy,
    )

    pipeline = run_pipeline(
        base,
        isotope_policy=isotope_policy,
        max_heavy_atom_gain=max_heavy_atom_gain,
        max_heavy_atom_loss=max_heavy_atom_loss,
        rule_cap=rule_cap,
        rule_cap_percentile=rule_cap_percentile,
        fold_pairs=fold_pairs,
        fold_parents=fold_parents,
    )
    reason = pipeline["reason"]
    final_qc_keep = pipeline["qc_keep"]
    variant_index = pipeline["variant_index"]
    concrete_clean_index = pipeline["concrete_clean_index"]

    summary_rows = []
    variant_manifest: dict[str, dict] = {}
    for variant_name in ALL_VARIANTS:
        variant_df = materialize_variant(
            base,
            variant_index[variant_name],
            variant_name=variant_name,
            final_qc_keep=final_qc_keep,
            final_qc_reason=reason,
        )
        csv_path = output_dir / f"{dataset_name}_{variant_name}.csv"
        txt_path = output_dir / f"{dataset_name}_{variant_name}.txt"
        file_info = write_variant_files(variant_df, csv_path, txt_path)
        summary_rows.append(variant_summary_row(dataset_name, variant_name, variant_df, file_info))
        variant_manifest[variant_name] = {
            **file_info,
            "rows": len(variant_df),
            "unique_smirks": int(variant_df["smirks"].nunique()) if not variant_df.empty else 0,
            "isotope_rows": int(variant_df["has_isotope"].sum()) if not variant_df.empty else 0,
        }

    qc_final_df = materialize_variant(
        base,
        variant_index["qc_final"],
        variant_name="qc_final",
        final_qc_keep=final_qc_keep,
        final_qc_reason=reason,
    )
    rule_freq = rule_frequency_table(qc_final_df)
    rule_freq_path = output_dir / f"{dataset_name}_qc_final_rule_frequency.csv"
    rule_freq.to_csv(rule_freq_path, index=False)

    dropped_mask = reason != ""
    dropped_df = base.loc[base.index[dropped_mask]].copy()
    dropped_df["qc_drop_reason"] = reason.loc[dropped_df.index]
    dropped_df["variant_name"] = "dropped"
    dropped_df["qc_keep"] = False
    dropped_df["final_qc_keep"] = False
    dropped_df["final_qc_drop_reason"] = reason.loc[dropped_df.index]
    dropped_df = _stable_sort(dropped_df, ["qc_drop_reason", *DEDUP_SORT_KEYS])
    dropped_path = output_dir / f"{dataset_name}_dropped_rows.csv"
    dropped_df[order_columns(dropped_df)].to_csv(dropped_path, index=False)

    dropped_by_reason = {k: int(v) for k, v in reason[dropped_mask].value_counts().items()}
    exact_pair_scrub_removed_rows = int((reason == "exact_fold_pair_leakage").sum())

    qd_index = base.index[reason == "query_or_dummy_smiles"]
    query_or_dummy_rows = int(len(qd_index))
    if query_or_dummy_rows:
        qd_parent = base.loc[qd_index, "parent_smiles_canonical"].map(has_query_or_dummy)
        qd_product = base.loc[qd_index, "product_smiles_canonical"].map(has_query_or_dummy)
        query_or_dummy_rows_by_side = {
            "parent": int(qd_parent.sum()),
            "product": int(qd_product.sum()),
            "both": int((qd_parent & qd_product).sum()),
        }
        query_or_dummy_unique_smirks = int(base.loc[qd_index, "smirks"].nunique())
    else:
        query_or_dummy_rows_by_side = {"parent": 0, "product": 0, "both": 0}
        query_or_dummy_unique_smirks = 0

    atom_smirks = set(base.loc[variant_index["atom_delta_filtered"], "smirks"].unique())
    concrete_smirks = set(base.loc[concrete_clean_index, "smirks"].unique())
    concrete_dropped_smirks = sorted(atom_smirks - concrete_smirks)
    concrete_dropped_rules_path = output_dir / f"{dataset_name}_concrete_filter_dropped_rules.csv"
    _cdr_cols = ["smirks", "rule_id", "rule_name", "rows_before", "query_or_dummy_rows"]
    if concrete_dropped_smirks:
        _sub = base.loc[variant_index["atom_delta_filtered"]]
        _sub = _sub[_sub["smirks"].isin(concrete_dropped_smirks)]
        cdr = (
            _sub.groupby(["smirks", "rule_id", "rule_name"], dropna=False)
            .agg(
                rows_before=("rxn_canonical", "size"),
                query_or_dummy_rows=("query_or_dummy_smiles", "sum"),
            )
            .reset_index()
            .sort_values(["rows_before", "smirks"], ascending=[False, True], kind="mergesort")
        )
        cdr["query_or_dummy_rows"] = cdr["query_or_dummy_rows"].astype(int)
        cdr[_cdr_cols].to_csv(concrete_dropped_rules_path, index=False)
    else:
        pd.DataFrame(columns=_cdr_cols).to_csv(concrete_dropped_rules_path, index=False)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = output_dir / f"{dataset_name}_variant_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    def _unique_smirks(index: pd.Index) -> int:
        return int(base.loc[index, "smirks"].nunique()) if len(index) else 0

    input_unique_smirks = int(base["smirks"].nunique())
    raw_rules = _unique_smirks(variant_index["raw_tagged"])
    iso_rules = _unique_smirks(variant_index["isotope_clean"])
    atom_rules = _unique_smirks(variant_index["atom_delta_filtered"])
    concrete_rules = _unique_smirks(concrete_clean_index)
    qc_rules = variant_manifest["qc_final"]["unique_smirks"]
    rule_coverage = {
        "input_unique_smirks": input_unique_smirks,
        "raw_tagged_unique_smirks": raw_rules,
        "isotope_clean_unique_smirks": iso_rules,
        "atom_delta_filtered_unique_smirks": atom_rules,
        "concrete_clean_unique_smirks": concrete_rules,
        "qc_final_unique_smirks": qc_rules,
        "substrate_clean_unique_smirks": _unique_smirks(variant_index["substrate_clean"]),
        "rules_dropped_by_isotope_stage": raw_rules - iso_rules,
        "rules_dropped_by_atom_delta_stage": iso_rules - atom_rules,
        "rules_dropped_by_concrete_filter": atom_rules - concrete_rules,
        "rules_dropped_by_scrub_and_cap_stages": concrete_rules - qc_rules,
        "rules_dropped_by_qc_total": raw_rules - qc_rules,
    }
    isotope_rows_flagged = int(base.loc[variant_index["raw_tagged"], "has_isotope"].sum())

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "dataset_name": dataset_name,
        "corpus_source": corpus_source,
        "rule_system": rule_system,
        "source_label": source_label,
        "stereo_policy": stereo_policy,
        "isotope_policy": isotope_policy,
        "scrub_canonicalization": "iso" if isomeric else "flat",
        "input_csv": str(input_csv),
        "input_sha256": sha256_file(input_csv),
        "input_rows": input_rows,
        "row_limit": row_limit,
        "rules_json": str(rules_json),
        "rules_loaded_from_json": count_rules_in_json(rules_json),
        "parameters": {
            "isotope_policy": isotope_policy,
            "drop_isotopes": drop_isotopes,
            "max_heavy_atom_gain": max_heavy_atom_gain,
            "max_heavy_atom_loss": max_heavy_atom_loss,
            "rule_cap": pipeline["applied_rule_cap"],
            "rule_cap_requested": rule_cap,
            "rule_cap_policy": pipeline["rule_cap_policy"],
            "rule_cap_percentile": rule_cap_percentile,
        },
        "rule_cap_derivation": pipeline["rule_cap_derivation"],
        "rule_cap_removed_rows": int((reason == "rule_cap").sum()),
        "rule_coverage": rule_coverage,
        "isotope_rows_flagged": isotope_rows_flagged,
        "isotope_rows_normalized": isotope_rows_flagged if isotope_policy == "normalize" else 0,
        "fold_paths": fold_paths,
        "fold_pairs_loaded": len(fold_pairs),
        "fold_parents_loaded": len(fold_parents),
        "dedup_sort_keys": DEDUP_SORT_KEYS,
        "cap_sort_keys": CAP_SORT_KEYS,
        "rows_after_exact_pair_scrub": int(len(pipeline["exact_pair_scrubbed_index"])),
        "exact_pair_scrub_removed_rows": exact_pair_scrub_removed_rows,
        "substrate_removed_rows": int(pipeline["substrate_removed_rows"]),
        "query_or_dummy_rows": query_or_dummy_rows,
        "query_or_dummy_rows_by_side": query_or_dummy_rows_by_side,
        "query_or_dummy_unique_smirks": query_or_dummy_unique_smirks,
        "concrete_filter_dropped_rules_csv": str(concrete_dropped_rules_path),
        "dropped_rows_total": int(dropped_mask.sum()),
        "dropped_rows_by_reason": dropped_by_reason,
        "variants": variant_manifest,
        "rule_frequency_csv": str(rule_freq_path),
        "variant_summary_csv": str(summary_csv),
        "dropped_rows_csv": str(dropped_path),
        "rdkit_version": rdBase.rdkitVersion if rdBase is not None else "",
        "python_version": sys.version.split()[0],
        "oversampling": "disabled_keep_all_rare_rule_rows",
    }
    manifest_path = output_dir / f"{dataset_name}_variant_manifest.json"
    write_json(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path)

    logger.info(
        "Built %d variants for '%s' from %d input rows (qc_final=%d rows, %d dropped)",
        len(ALL_VARIANTS),
        dataset_name,
        input_rows,
        variant_manifest["qc_final"]["rows"],
        int(dropped_mask.sum()),
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Phase 1A QC/training variants from a generated reaction CSV",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--rules-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rule-system", default="bbd_envipath")
    parser.add_argument("--source-label", default="")
    parser.add_argument("--corpus-source", default=None)
    parser.add_argument("--stereo-policy", choices=["non_isomeric", "isomeric"], default="non_isomeric")
    parser.add_argument(
        "--isotope-policy",
        choices=list(ISOTOPE_POLICIES),
        default="keep",
        help="keep | drop | normalize (strip labels, keep rows). 'normalize' is recommended.",
    )
    parser.add_argument(
        "--drop-isotopes",
        action="store_true",
        help="Legacy alias for --isotope-policy drop.",
    )
    parser.add_argument(
        "--max-heavy-atom-gain",
        type=int,
        default=None,
        help="Optional gain bound; omit for loss-only filtering (recommended).",
    )
    parser.add_argument("--max-heavy-atom-loss", type=int, default=None)
    cap_group = parser.add_mutually_exclusive_group()
    cap_group.add_argument(
        "--rule-cap",
        type=int,
        default=None,
        help="Fixed maximum rows retained per rule.",
    )
    cap_group.add_argument(
        "--rule-cap-percentile",
        type=float,
        default=None,
        help=(
            "Derive a corpus-specific cap after hard QC and exact-pair scrub as "
            "ceil(quantile(per-rule row counts, percentile)); Phase 2 uses 0.90."
        ),
    )
    parser.add_argument(
        "--fold",
        action="append",
        default=[],
        help="label=path to an enviPath fold JSON for the exact-pair scrub (repeatable)",
    )
    parser.add_argument("--row-limit", type=int, default=None, help="Smoke-test row cap")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    manifest = build_corpus_variants(
        input_csv=args.input_csv,
        dataset_name=args.dataset_name,
        rules_json=args.rules_json,
        output_dir=args.output_dir,
        rule_system=args.rule_system,
        source_label=args.source_label,
        corpus_source=args.corpus_source,
        stereo_policy=args.stereo_policy,
        isotope_policy=args.isotope_policy,
        drop_isotopes=args.drop_isotopes,
        max_heavy_atom_gain=args.max_heavy_atom_gain,
        max_heavy_atom_loss=args.max_heavy_atom_loss,
        rule_cap=args.rule_cap,
        rule_cap_percentile=args.rule_cap_percentile,
        fold_specs=parse_kv(args.fold, "fold"),
        row_limit=args.row_limit,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


if __name__ == "__main__":
    main()
