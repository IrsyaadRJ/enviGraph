"""Download, validate, deduplicate, and cache EAWAG-BBD rules from enviPath."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

from tqdm import tqdm

from envibiosynth import config

logger = logging.getLogger(__name__)


def deduplicate_rules(
    patterns: list[dict],
    validation_log: Optional[list[str]] = None,
) -> list[dict]:
    """Deduplicate extracted rule patterns by exact SMIRKS string.

    The enviPath API exposes rules at two levels: composite rules (e.g.
    ``bt0029``) and their child simple rules (e.g. ``bt0029-3674``), both
    carrying identical SMIRKS. This helper retains one entry per unique SMIRKS,
    prefers the more specific simple-rule name as ``rule_name``, and records the
    composite parent name in ``composite_rule_name`` for traceability.

    Args:
        patterns: Raw extracted pattern dicts (each with ``smirks``, ``rule_id``,
            ``rule_name``, and ``envipath_uri`` keys).
        validation_log: Optional list to append duplicate-merge audit lines to.

    Returns:
        Deduplicated list of pattern dicts (shallow copies; inputs are not mutated).
    """
    smirks_index: dict[str, int] = {}
    unique_patterns: list[dict] = []

    for pat in patterns:
        entry = dict(pat)
        smirks = entry["smirks"]
        if smirks not in smirks_index:
            entry.setdefault("composite_rule_name", "")
            smirks_index[smirks] = len(unique_patterns)
            unique_patterns.append(entry)
            continue

        existing = unique_patterns[smirks_index[smirks]]
        existing_name = existing["rule_name"]
        dup_name = entry["rule_name"]

        # Simple rules have a dash+number suffix (e.g. bt0029-3674);
        # composite rules are just btXXXX.
        existing_is_simple = "-" in existing_name
        dup_is_simple = "-" in dup_name

        if dup_is_simple and not existing_is_simple:
            existing["composite_rule_name"] = existing_name
            existing["rule_name"] = dup_name
            existing["rule_id"] = entry["rule_id"]
            existing["envipath_uri"] = entry["envipath_uri"]
        elif existing_is_simple and not dup_is_simple:
            existing["composite_rule_name"] = dup_name
        else:
            existing["composite_rule_name"] = dup_name

        if validation_log is not None:
            validation_log.append(
                f"DUPLICATE_SMIRKS: {dup_name} ({entry['rule_id']}) merged "
                f"with {existing['rule_name']}: {smirks[:60]}"
            )

    return unique_patterns


def fetch_rules(
    cache_path: Optional[Path] = None,
    force_refetch: bool = False,
    validation_log_path: Optional[Path] = None,
) -> list[dict]:
    """Fetch all biotransformation rules from the EAWAG-BBD package via enviPath.

    Each rule may expose multiple SMIRKS patterns. The output is a flat list
    where each entry is one exact-SMIRKS-deduplicated pattern with parent rule
    metadata.

    Args:
        cache_path: Path to cache the rules JSON.
        force_refetch: If True, re-fetch from API even if cache exists.
        validation_log_path: Optional path for the SMIRKS validation log.

    Returns:
        List of rule dicts with keys including ``rule_id``, ``rule_name``,
        ``composite_rule_name``, ``smirks``, ``reactant_filter_smarts``,
        ``product_filter_smarts``, ``envipath_uri``, and ``pattern_index``.
    """
    cache_path = Path(cache_path) if cache_path is not None else config.RULES_CACHE_PATH
    validation_log_path = (
        Path(validation_log_path) if validation_log_path is not None else config.RULE_VALIDATION_LOG
    )

    if not force_refetch and cache_path.exists():
        logger.info("Loading cached rules from %s", cache_path)
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    logger.info("Connecting to enviPath...")
    from enviPath_python import enviPath
    from enviPath_python.objects import Package

    eP = None
    bbd = None

    # Strategy 1: New API with credentials (api/legacy/)
    if config.ENVIPATH_USERNAME and config.ENVIPATH_PASSWORD:
        try:
            api_url = config.ENVIPATH_BASE_URL.rstrip("/") + "/api/legacy/"
            logger.info("Trying new API: %s", api_url)
            eP = enviPath(api_url, new_api=True)
            eP.login(config.ENVIPATH_USERNAME, config.ENVIPATH_PASSWORD)
            logger.info("Logged in as: %s", config.ENVIPATH_USERNAME)
            bbd = eP.get_package(config.BBD_PACKAGE_URI)
        except Exception as e:
            logger.warning("New API login failed (%s), falling back to public API", e)
            eP = None
            bbd = None

    # Strategy 2: Public API fallback
    if bbd is None:
        logger.info("Using public API: %s", config.ENVIPATH_BASE_URL)
        eP = enviPath(config.ENVIPATH_BASE_URL)
        try:
            bbd = eP.get_package(config.BBD_PACKAGE_URI)
        except Exception:
            bbd = Package(eP.requester, id=config.BBD_PACKAGE_URI)

    logger.info("Fetching rules from EAWAG-BBD...")
    raw_rules = bbd.get_rules()
    logger.info("Found %s top-level rules", len(raw_rules))

    all_patterns: list[dict] = []
    validation_log: list[str] = []
    skipped_count = 0

    for rule in tqdm(raw_rules, desc="Processing rules"):
        rule_uri = str(rule.get_id()) if hasattr(rule, "get_id") else str(rule)
        rule_name = ""
        smirks_list: list[str] = []
        reactant_filters: list[str] = []
        product_filters: list[str] = []

        try:
            rule_name = rule.get_name()
        except (AttributeError, Exception):
            try:
                rule_name = rule.get_description()
            except (AttributeError, Exception):
                rule_name = rule_uri.split("/")[-1]

        try:
            extracted = rule.get_smirks()
            smirks_list = [extracted] if isinstance(extracted, str) else list(extracted)
        except (AttributeError, Exception):
            try:
                simple_rules = rule.get_simple_rules()
                for sr in simple_rules:
                    try:
                        s = sr.get_smirks()
                        if s:
                            smirks_list.append(s)
                    except (AttributeError, Exception):
                        continue
            except (AttributeError, Exception):
                logger.warning("Cannot extract SMIRKS from rule: %s", rule_uri)
                validation_log.append(f"NO_SMIRKS_METHOD: {rule_uri}")
                skipped_count += 1
                continue

        if not smirks_list:
            logger.warning("Empty SMIRKS for rule: %s", rule_uri)
            validation_log.append(f"EMPTY_SMIRKS: {rule_uri}")
            skipped_count += 1
            continue

        try:
            reactant_filters = rule.get_reactant_filter_smarts()
            if isinstance(reactant_filters, str):
                reactant_filters = [reactant_filters]
        except (AttributeError, ValueError, Exception):
            reactant_filters = []

        try:
            product_filters = rule.get_product_filter_smarts()
            if isinstance(product_filters, str):
                product_filters = [product_filters]
        except (AttributeError, ValueError, Exception):
            product_filters = []

        for idx, smirks in enumerate(smirks_list):
            smirks_str = str(smirks).strip()
            if not smirks_str:
                continue

            if not _validate_smirks(smirks_str):
                validation_log.append(f"INVALID_SMIRKS: {rule_uri} pattern[{idx}]: {smirks_str}")
                logger.warning("Invalid SMIRKS skipped: %s...", smirks_str[:60])
                continue

            short_id = rule_uri.split("/")[-1] if "/" in rule_uri else rule_uri

            all_patterns.append(
                {
                    "rule_id": short_id,
                    "rule_name": rule_name,
                    "smirks": smirks_str,
                    "reactant_filter_smarts": reactant_filters,
                    "product_filter_smarts": product_filters,
                    "envipath_uri": rule_uri,
                    "pattern_index": idx,
                }
            )

    logger.info("Total SMIRKS patterns extracted: %s", len(all_patterns))
    logger.info("Rules skipped (no SMIRKS / invalid): %s", skipped_count)

    unique_patterns = deduplicate_rules(all_patterns, validation_log=validation_log)
    dup_count = len(all_patterns) - len(unique_patterns)
    if dup_count > 0:
        logger.info(
            "Merged %s duplicate SMIRKS patterns (%s -> %s)",
            dup_count,
            len(all_patterns),
            len(unique_patterns),
        )
    all_patterns = unique_patterns

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(all_patterns, f, indent=2)
    logger.info("Cached %s patterns to %s", len(all_patterns), cache_path)

    if validation_log:
        validation_log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(validation_log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(validation_log))
        logger.info("Validation log: %s", validation_log_path)

    return all_patterns


def _validate_smirks(smirks: str) -> bool:
    """Validate a SMIRKS string by attempting to parse it with RDKit."""
    try:
        from rdkit.Chem import AllChem

        rxn = AllChem.ReactionFromSmarts(smirks)
        return rxn is not None
    except Exception:
        return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch and validate EAWAG-BBD transformation rules from enviPath",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.RULES_CACHE_PATH,
        help="Path to write the cached rules JSON",
    )
    parser.add_argument(
        "--validation-log",
        type=Path,
        default=config.RULE_VALIDATION_LOG,
        help="Path to write the SMIRKS validation and deduplication log",
    )
    parser.add_argument(
        "--force-refetch",
        action="store_true",
        help="Re-fetch from the enviPath API even if the output cache already exists",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict]:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    rules = fetch_rules(
        cache_path=args.output,
        force_refetch=args.force_refetch,
        validation_log_path=args.validation_log,
    )
    print(f"Fetched {len(rules)} SMIRKS patterns -> {args.output}")
    return rules


if __name__ == "__main__":
    main()
