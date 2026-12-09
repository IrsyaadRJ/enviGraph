"""Post-processing, deduplication, and quality control for generated reactions."""

import logging

import pandas as pd
from rdkit import Chem

from envibiosynth.chem_utils import reaction_hash, standardize_smiles

logger = logging.getLogger(__name__)


def postprocess(reactions: list[dict]) -> pd.DataFrame:
    """Clean and deduplicate raw reaction results.

    Steps:
        1. Convert to DataFrame and canonicalize parent/product SMILES.
        2. Remove identity transformations (``parent_smiles == product_smiles``).
        3. Remove empty, trivially short (<= 2 chars), and unkekulizable products.
        4. Deduplicate on ``(parent_smiles, product_smiles)``.
        5. Generate deterministic ``reaction_id`` UUIDs.

    Args:
        reactions: Raw list of reaction dicts from ``pathway_generator``.

    Returns:
        Cleaned pandas DataFrame.
    """
    if not reactions:
        logger.warning("No reactions to post-process")
        return pd.DataFrame()

    df = pd.DataFrame(reactions)
    initial_count = len(df)
    logger.info("Post-processing %s raw reactions", initial_count)

    df["parent_smiles"] = df["parent_smiles"].apply(
        lambda s: standardize_smiles(s) if pd.notna(s) else None
    )
    df["product_smiles"] = df["product_smiles"].apply(
        lambda s: standardize_smiles(s) if pd.notna(s) else None
    )

    before = len(df)
    df = df.dropna(subset=["parent_smiles", "product_smiles"])
    dropped = before - len(df)
    if dropped > 0:
        logger.info("Dropped %s rows with invalid SMILES", dropped)

    before = len(df)
    df = df[df["parent_smiles"] != df["product_smiles"]]
    identity_removed = before - len(df)
    if identity_removed > 0:
        logger.info("Removed %s identity transformations", identity_removed)

    before = len(df)
    df = df[df["product_smiles"].str.len() > 0]
    df = df[df["product_smiles"].str.len() > 2]
    garbage_removed = before - len(df)
    if garbage_removed > 0:
        logger.info("Removed %s garbage products", garbage_removed)

    before = len(df)
    df = df[df["product_smiles"].apply(lambda s: Chem.MolFromSmiles(s) is not None)]
    unkek_removed = before - len(df)
    if unkek_removed > 0:
        logger.info("Removed %s unkekulizable product SMILES", unkek_removed)

    before = len(df)
    df = df.drop_duplicates(
        subset=["parent_smiles", "product_smiles"],
        keep="first",
    )
    dedup_removed = before - len(df)
    if dedup_removed > 0:
        logger.info("Removed %s duplicate reactions", dedup_removed)

    df["reaction_id"] = df.apply(
        lambda row: reaction_hash(
            row["parent_smiles"], row["product_smiles"], row["rule_id"]
        ),
        axis=1,
    )

    final_count = len(df)
    unique_parents = df["parent_smiles"].nunique()
    unique_products = df["product_smiles"].nunique()
    unique_rules = df["rule_id"].nunique()

    logger.info("── Post-processing complete ──")
    logger.info("  Raw reactions:     %s", initial_count)
    logger.info("  Final reactions:   %s", final_count)
    logger.info("  Unique parents:    %s", unique_parents)
    logger.info("  Unique products:   %s", unique_products)
    logger.info("  Rules triggered:   %s", unique_rules)

    if "generation_depth" in df.columns:
        depth_dist = df["generation_depth"].value_counts().sort_index()
        logger.info("  Depth distribution:")
        for depth, count in depth_dist.items():
            logger.info("    Gen %s: %s reactions", depth, count)

    return df
