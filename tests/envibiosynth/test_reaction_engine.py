"""Unit tests for envibiosynth.reaction_engine."""

import pytest

pytest.importorskip("rdkit")

from envibiosynth.chem_utils import smiles_to_mol, standardize_smiles
from envibiosynth.reaction_engine import CompiledRule, ReactionEngine


DEHALOGENATION_SMIRKS = "[c:1][Cl:2]>>[c:1][OH]"
HYDROLYSIS_SMIRKS = "[C:1](=[O:2])[O:3][C:4]>>[C:1](=[O:2])[OH].[C:4][OH]"
IDENTITY_SMIRKS = "[C:1]>>[C:1]"


def make_rule(
    smirks: str,
    rule_id: str = "test_rule",
    name: str = "Test",
    reactant_filters: list | None = None,
) -> dict:
    return {
        "rule_id": rule_id,
        "rule_name": name,
        "smirks": smirks,
        "reactant_filter_smarts": reactant_filters or [],
        "product_filter_smarts": [],
        "envipath_uri": f"http://test/{rule_id}",
        "pattern_index": 0,
    }


class TestCompiledRule:
    def test_valid_rule(self):
        rule = CompiledRule(make_rule(DEHALOGENATION_SMIRKS))
        assert rule.is_valid

    def test_invalid_smirks(self):
        rule = CompiledRule(make_rule("not>>valid>>smirks"))
        assert not rule.is_valid


class TestReactionEngine:
    def test_init_counts(self):
        rules = [
            make_rule(DEHALOGENATION_SMIRKS, "r1"),
            make_rule(HYDROLYSIS_SMIRKS, "r2"),
            make_rule("garbage>>$$", "r3"),
        ]
        engine = ReactionEngine(rules)
        assert engine.num_rules == 2

    def test_dehalogenation(self):
        """Chlorobenzene + dehalogenation -> Phenol."""
        engine = ReactionEngine([make_rule(DEHALOGENATION_SMIRKS)])
        mol = smiles_to_mol("c1ccc(Cl)cc1")
        results = engine.apply_all_rules(mol, "c1ccc(Cl)cc1")

        assert len(results) > 0
        product_smiles = {r["product_smiles"] for r in results}
        phenol = standardize_smiles("Oc1ccccc1")
        assert phenol in product_smiles

    def test_no_match(self):
        """Benzene without Cl produces no results under aromatic dehalogenation."""
        engine = ReactionEngine([make_rule(DEHALOGENATION_SMIRKS)])
        mol = smiles_to_mol("c1ccccc1")
        results = engine.apply_all_rules(mol, "c1ccccc1")
        assert len(results) == 0

    def test_identity_filtered(self):
        """Identity transformations (parent == product) should be removed."""
        engine = ReactionEngine([make_rule(IDENTITY_SMIRKS)])
        mol = smiles_to_mol("CCO")
        results = engine.apply_all_rules(mol, standardize_smiles("CCO"))
        assert len(results) == 0

    def test_hydrolysis_largest_fragment(self):
        """Hydrolysis splits methyl benzoate -> produces benzoic acid."""
        engine = ReactionEngine([make_rule(HYDROLYSIS_SMIRKS)])
        mol = smiles_to_mol("O=C(OC)c1ccccc1")
        parent_smi = standardize_smiles("O=C(OC)c1ccccc1")
        results = engine.apply_all_rules(mol, parent_smi)

        assert len(results) > 0
        largest = max(results, key=lambda r: len(r["product_smiles"]))
        benzoic_acid = standardize_smiles("OC(=O)c1ccccc1")
        assert largest["product_smiles"] == benzoic_acid

    def test_negative_filter(self):
        """If a reactant filter matches, the rule must not apply."""
        rule = make_rule(
            DEHALOGENATION_SMIRKS,
            rule_id="filtered",
            reactant_filters=["[N+](=O)[O-]"],
        )
        engine = ReactionEngine([rule])

        mol = smiles_to_mol("c1cc(Cl)cc([N+](=O)[O-])c1")
        parent_smi = standardize_smiles("c1cc(Cl)cc([N+](=O)[O-])c1")
        results = engine.apply_all_rules(mol, parent_smi)
        assert len(results) == 0


class TestReactionEngineEdgeCases:
    def test_empty_rules(self):
        engine = ReactionEngine([])
        assert engine.num_rules == 0
        mol = smiles_to_mol("CCO")
        assert engine.apply_all_rules(mol, "CCO") == []

    def test_none_mol(self):
        engine = ReactionEngine([make_rule(DEHALOGENATION_SMIRKS)])
        assert engine.apply_all_rules(None, "") == []
