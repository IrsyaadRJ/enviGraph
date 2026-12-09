"""End-to-end offline integration tests with synthetic rules and seed pesticides."""

import pandas as pd
import pytest

pytest.importorskip("rdkit")

from envibiosynth.chem_utils import smiles_to_mol, standardize_smiles
from envibiosynth.export import export_dataset
from envibiosynth.pathway_generator import generate_pathways
from envibiosynth.postprocessing import postprocess
from envibiosynth.reaction_engine import ReactionEngine


TEST_PESTICIDES = pd.DataFrame(
    [
        {
            "CID": "2256",
            "Name": "Atrazine",
            "Canonical_SMILES": standardize_smiles("CCNc1nc(Cl)nc(NC(C)C)n1"),
            "InChIKey": "MXWJVTOOROXGIU-UHFFFAOYSA-N",
            "MolecularFormula": "C8H14ClN5",
            "HeavyAtomCount": 14,
        },
        {
            "CID": "3496",
            "Name": "DDT",
            "Canonical_SMILES": standardize_smiles("ClC(Cl)(Cl)C(c1ccc(Cl)cc1)c1ccc(Cl)cc1"),
            "InChIKey": "YVGGHNCTFXOJER-UHFFFAOYSA-N",
            "MolecularFormula": "C14H9Cl5",
            "HeavyAtomCount": 19,
        },
        {
            "CID": "4004",
            "Name": "Malathion",
            "Canonical_SMILES": standardize_smiles("CCOC(=O)CC(SP(=S)(OC)OC)C(=O)OCC"),
            "InChIKey": "JXSJBGJIGXNWCI-UHFFFAOYSA-N",
            "MolecularFormula": "C10H19O6PS2",
            "HeavyAtomCount": 19,
        },
    ]
)

TEST_RULES = [
    {
        "rule_id": "test_dehalogenation",
        "rule_name": "Aromatic Dehalogenation",
        "smirks": "[c:1][Cl:2]>>[c:1][OH]",
        "reactant_filter_smarts": [],
        "product_filter_smarts": [],
        "envipath_uri": "http://test/dehalogenation",
        "pattern_index": 0,
    },
    {
        "rule_id": "test_ester_hydrolysis",
        "rule_name": "Ester Hydrolysis",
        "smirks": "[C:1](=[O:2])[O:3][C:4]>>[C:1](=[O:2])[OH]",
        "reactant_filter_smarts": [],
        "product_filter_smarts": [],
        "envipath_uri": "http://test/hydrolysis",
        "pattern_index": 0,
    },
]


class TestIntegration:
    def test_pipeline_runs(self):
        engine = ReactionEngine(TEST_RULES)
        assert engine.num_rules == 2

        reactions = generate_pathways(
            engine=engine,
            pesticides_df=TEST_PESTICIDES,
            max_depth=1,
            min_atoms=4,
            show_progress=False,
        )
        assert len(reactions) > 0

        df = postprocess(reactions)
        assert len(df) > 0

        for col in ["reaction_id", "parent_smiles", "product_smiles", "rule_id", "generation_depth"]:
            assert col in df.columns
        assert (df["generation_depth"] == 1).all()

    def test_atrazine_dehalogenation(self):
        engine = ReactionEngine([TEST_RULES[0]])
        atrazine_smi = TEST_PESTICIDES.iloc[0]["Canonical_SMILES"]
        mol = smiles_to_mol(atrazine_smi)

        results = engine.apply_all_rules(mol, atrazine_smi, "Atrazine")
        assert len(results) > 0
        for r in results:
            assert (
                "Cl" not in r["product_smiles"]
                or r["product_smiles"].count("Cl") < atrazine_smi.count("Cl")
            )

    def test_ddt_dehalogenation(self):
        engine = ReactionEngine([TEST_RULES[0]])
        ddt_smi = TEST_PESTICIDES.iloc[1]["Canonical_SMILES"]
        mol = smiles_to_mol(ddt_smi)
        results = engine.apply_all_rules(mol, ddt_smi, "DDT")
        assert len(results) > 0

    def test_multi_generation(self):
        engine = ReactionEngine(TEST_RULES)
        reactions = generate_pathways(
            engine=engine,
            pesticides_df=TEST_PESTICIDES,
            max_depth=2,
            min_atoms=4,
            show_progress=False,
        )
        df = postprocess(reactions)
        assert len(df) > 0
        assert 1 in df["generation_depth"].unique()

    def test_export_csv(self, tmp_path):
        engine = ReactionEngine(TEST_RULES)
        reactions = generate_pathways(
            engine=engine,
            pesticides_df=TEST_PESTICIDES,
            max_depth=1,
            min_atoms=4,
            show_progress=False,
        )
        df = postprocess(reactions)

        csv_path = tmp_path / "test_output.csv"
        export_dataset(df, output_csv=csv_path, fmt="csv")

        assert csv_path.exists()
        loaded = pd.read_csv(csv_path)
        assert len(loaded) == len(df)
