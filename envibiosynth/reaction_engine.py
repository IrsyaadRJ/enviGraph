"""Core RDKit engine applying EAWAG-BBD SMIRKS rules to parent molecules."""

import logging

from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem import AllChem

from envibiosynth.chem_utils import (
    count_heavy_atoms,
    get_product_largest_fragment,
    is_valid_organic,
    mol_to_smiles,
    sanitize_product,
)

RDLogger.logger().setLevel(RDLogger.ERROR)
logger = logging.getLogger(__name__)


class CompiledRule:
    """A pre-compiled reaction rule ready for fast application."""

    def __init__(self, rule_dict: dict):
        self.rule_id = rule_dict["rule_id"]
        self.rule_name = rule_dict.get("rule_name", "")
        self.smirks = rule_dict["smirks"]
        self.envipath_uri = rule_dict.get("envipath_uri", "")
        self.pattern_index = rule_dict.get("pattern_index", 0)

        try:
            self.rxn = AllChem.ReactionFromSmarts(self.smirks)
            if self.rxn is not None:
                self.rxn.Initialize()
        except Exception:
            self.rxn = None

        self.reactant_filters = []
        for smarts in rule_dict.get("reactant_filter_smarts", []):
            if smarts and isinstance(smarts, str):
                pat = Chem.MolFromSmarts(smarts)
                if pat is not None:
                    self.reactant_filters.append(pat)

        self.product_filters = []
        for smarts in rule_dict.get("product_filter_smarts", []):
            if smarts and isinstance(smarts, str):
                pat = Chem.MolFromSmarts(smarts)
                if pat is not None:
                    self.product_filters.append(pat)

    @property
    def is_valid(self) -> bool:
        return self.rxn is not None


class ReactionEngine:
    """Applies EAWAG-BBD reaction rules to molecules.

    Pre-compiles all SMIRKS at initialization for speed.
    """

    def __init__(self, rules: list[dict]):
        """Initialize the engine from a list of rule dicts."""
        self.compiled_rules: list[CompiledRule] = []
        valid_count = 0
        invalid_count = 0

        for r in rules:
            cr = CompiledRule(r)
            if cr.is_valid:
                self.compiled_rules.append(cr)
                valid_count += 1
            else:
                invalid_count += 1

        logger.info(
            "ReactionEngine initialized: %s valid rules, %s invalid (skipped)",
            valid_count,
            invalid_count,
        )

    def apply_rule(
        self,
        mol: Chem.Mol,
        rule: CompiledRule,
        keep_all_products: bool = False,
    ) -> list[dict]:
        """Apply a single rule to a molecule.

        Steps:
            1. Check negative filters (reactant SMARTS) — skip if matched.
            2. Execute the SMIRKS reaction.
            3. Sanitize each product molecule in every RDKit product tuple.
            4. If ``keep_all_products=False`` (default), collapse disconnected
               fragments *within* each individual product molecule via
               ``get_product_largest_fragment`` (note: this does not discard
               other molecules emitted in a multi-product RDKit reaction tuple).
            5. Filter inorganic/invalid/negative-filtered products and
               deduplicate product SMILES within this rule application.

        Args:
            mol: RDKit Mol of the parent compound.
            rule: Pre-compiled reaction rule.
            keep_all_products: If False, keep only the largest organic fragment
                inside any disconnected product molecule; if True, retain
                disconnected fragments within each product molecule as-is.

        Returns:
            List of dicts with keys: ``product_mol``, ``product_smiles``,
            ``rule_id``, ``rule_name``, and ``smirks``.
        """
        if mol is None or not rule.is_valid:
            return []

        for filt in rule.reactant_filters:
            if mol.HasSubstructMatch(filt):
                return []

        try:
            product_sets = rule.rxn.RunReactants((mol,))
        except Exception as e:
            logger.debug("Reaction failed for rule %s: %s", rule.rule_id, e)
            return []

        if not product_sets:
            return []

        results = []
        seen_smiles: set[str] = set()

        for products in product_sets:
            for product_mol in products:
                sanitized = sanitize_product(product_mol)
                if sanitized is None:
                    continue

                if not keep_all_products:
                    sanitized = get_product_largest_fragment(sanitized)
                    if sanitized is None:
                        continue

                sanitized = sanitize_product(sanitized)
                if sanitized is None:
                    continue

                if not is_valid_organic(sanitized):
                    continue

                skip_product = False
                for filt in rule.product_filters:
                    if sanitized.HasSubstructMatch(filt):
                        skip_product = True
                        break
                if skip_product:
                    continue

                product_smi = mol_to_smiles(sanitized)
                if product_smi is None or not product_smi:
                    continue

                if product_smi in seen_smiles:
                    continue
                seen_smiles.add(product_smi)

                results.append(
                    {
                        "product_mol": sanitized,
                        "product_smiles": product_smi,
                        "rule_id": rule.rule_id,
                        "rule_name": rule.rule_name,
                        "smirks": rule.smirks,
                    }
                )

        return results

    def apply_all_rules(
        self,
        mol: Chem.Mol,
        parent_smiles: str,
        parent_name: str = "",
        parent_cid: str = "",
    ) -> list[dict]:
        """Apply every compiled rule to a single compound."""
        all_results = []

        for rule in self.compiled_rules:
            products = self.apply_rule(mol, rule)

            for prod in products:
                if prod["product_smiles"] == parent_smiles:
                    continue

                if count_heavy_atoms(prod["product_mol"]) < 2:
                    continue

                prod["parent_smiles"] = parent_smiles
                prod["parent_name"] = parent_name
                prod["parent_cid"] = parent_cid
                all_results.append(prod)

        return all_results

    @property
    def num_rules(self) -> int:
        return len(self.compiled_rules)
