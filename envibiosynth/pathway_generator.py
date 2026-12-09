"""Recursive multi-generation BFS pathway generator applying compiled SMIRKS rules."""

import logging

import pandas as pd
from tqdm import tqdm

from envibiosynth import config
from envibiosynth.chem_utils import count_heavy_atoms, smiles_to_mol
from envibiosynth.reaction_engine import ReactionEngine

logger = logging.getLogger(__name__)


def generate_pathways(
    engine: ReactionEngine,
    pesticides_df: pd.DataFrame,
    max_depth: int | None = None,
    min_atoms: int | None = None,
    show_progress: bool = True,
) -> list[dict]:
    """Generate biotransformation pathways using BFS across generations.

    Generation 0: Seed compounds.
    Generation 1: Products from applying all rules to Generation 0.
    Generation 2: Products from applying all rules to Generation 1.
    Continues until ``max_depth`` is reached or products fall below ``min_atoms``.

    Args:
        engine: Initialized ReactionEngine with compiled rules.
        pesticides_df: DataFrame with columns ``[CID, Name, Canonical_SMILES, ...]``.
        max_depth: Maximum generation depth (defaults to ``config.MAX_GENERATION_DEPTH``).
        min_atoms: Minimum heavy atoms to queue intermediates (defaults to ``config.MIN_HEAVY_ATOMS``).
        show_progress: Show tqdm progress bars for each generation.

    Returns:
        List of reaction dicts with parent, product, rule, and lineage metadata.
    """
    max_depth = max_depth if max_depth is not None else config.MAX_GENERATION_DEPTH
    min_atoms = min_atoms if min_atoms is not None else config.MIN_HEAVY_ATOMS

    all_reactions: list[dict] = []
    seen_smiles: set[str] = set()

    current_generation: list[dict] = []
    for _, row in pesticides_df.iterrows():
        smi = row["Canonical_SMILES"]
        if smi and smi not in seen_smiles:
            current_generation.append(
                {
                    "smiles": smi,
                    "name": row.get("Name", ""),
                    "cid": str(row.get("CID", "")),
                    "origin_name": row.get("Name", ""),
                    "origin_cid": str(row.get("CID", "")),
                }
            )
            seen_smiles.add(smi)

    logger.info("Starting pathway generation with %s seed compounds", len(current_generation))
    logger.info("Max depth: %s, Min atoms: %s", max_depth, min_atoms)
    logger.info("Rules loaded: %s", engine.num_rules)

    for depth in range(1, max_depth + 1):
        if not current_generation:
            logger.info("No more compounds to process at depth %s", depth)
            break

        logger.info("── Generation %s: Processing %s compounds ──", depth, len(current_generation))

        next_generation: list[dict] = []
        gen_reaction_count = 0

        for compound in tqdm(
            current_generation,
            desc=f"Gen {depth}",
            unit="cpd",
            disable=not show_progress,
        ):
            parent_smi = compound["smiles"]
            mol = smiles_to_mol(parent_smi)
            if mol is None:
                continue

            products = engine.apply_all_rules(
                mol=mol,
                parent_smiles=parent_smi,
                parent_name=compound["name"],
                parent_cid=compound["cid"],
            )

            for prod in products:
                product_smi = prod["product_smiles"]

                reaction = {
                    "parent_name": prod["parent_name"],
                    "parent_smiles": prod["parent_smiles"],
                    "parent_cid": prod["parent_cid"],
                    "product_smiles": product_smi,
                    "rule_id": prod["rule_id"],
                    "rule_name": prod["rule_name"],
                    "smirks": prod["smirks"],
                    "generation_depth": depth,
                    "origin_name": compound["origin_name"],
                    "origin_cid": compound["origin_cid"],
                }
                all_reactions.append(reaction)
                gen_reaction_count += 1

                if product_smi not in seen_smiles:
                    ha_count = count_heavy_atoms(product_smi)
                    if ha_count >= min_atoms:
                        next_generation.append(
                            {
                                "smiles": product_smi,
                                "name": f"Metabolite_of_{compound['name']}",
                                "cid": "",
                                "origin_name": compound["origin_name"],
                                "origin_cid": compound["origin_cid"],
                            }
                        )
                    seen_smiles.add(product_smi)

        logger.info(
            "Generation %s: %s reactions, %s new products queued",
            depth,
            gen_reaction_count,
            len(next_generation),
        )

        current_generation = next_generation

    logger.info("Total reactions across all generations: %s", len(all_reactions))
    return all_reactions
