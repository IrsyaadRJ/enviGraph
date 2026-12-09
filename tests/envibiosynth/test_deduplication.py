"""Unit tests for reaction-pair and SMIRKS rule deduplication."""

import pytest

pytest.importorskip("rdkit")

from envibiosynth.postprocessing import postprocess
from envibiosynth.rule_fetcher import deduplicate_rules


class TestPostprocessingDedup:
    """Verify postprocess() deduplicates on (parent, product), not rule_id."""

    def _make_reaction(self, parent, product, rule_id, rule_name, smirks="[C:1]>>[C:1]"):
        return {
            "parent_name": "Test",
            "parent_smiles": parent,
            "parent_cid": "123",
            "product_smiles": product,
            "rule_id": rule_id,
            "rule_name": rule_name,
            "smirks": smirks,
            "generation_depth": 1,
            "origin_name": "Test",
            "origin_cid": "123",
        }

    def test_same_reaction_different_rule_ids_deduplicated(self):
        reactions = [
            self._make_reaction("CCO", "CC=O", "rule-001", "bt0029", smirks="[C:1][OH]>>[C:1]=O"),
            self._make_reaction("CCO", "CC=O", "rule-002", "bt0029-3674", smirks="[C:1][OH]>>[C:1]=O"),
        ]
        df = postprocess(reactions)
        assert len(df) == 1

    def test_different_products_not_deduplicated(self):
        reactions = [
            self._make_reaction("c1ccc(Cl)cc1", "c1ccccc1", "rule-001", "bt0029"),
            self._make_reaction("c1ccc(Cl)cc1", "Oc1ccccc1", "rule-002", "bt0291"),
        ]
        df = postprocess(reactions)
        assert len(df) == 2

    def test_different_parents_same_product_not_deduplicated(self):
        reactions = [
            self._make_reaction("ClCCCC", "CCCC", "rule-001", "bt0029"),
            self._make_reaction("BrCCCC", "CCCC", "rule-001", "bt0029"),
        ]
        df = postprocess(reactions)
        assert len(df) == 2

    def test_triple_duplicate_reduced_to_one(self):
        reactions = [
            self._make_reaction("CCO", "CC=O", "rule-001", "bt0029"),
            self._make_reaction("CCO", "CC=O", "rule-002", "bt0029-3674"),
            self._make_reaction("CCO", "CC=O", "rule-003", "bt0029-3675"),
        ]
        df = postprocess(reactions)
        assert len(df) == 1

    def test_identity_transformations_removed(self):
        reactions = [
            self._make_reaction("CCO", "CCO", "rule-001", "identity_rule"),
            self._make_reaction("CCO", "CCCO", "rule-002", "real_rule"),
        ]
        df = postprocess(reactions)
        assert len(df) == 1
        assert df.iloc[0]["product_smiles"] != df.iloc[0]["parent_smiles"]


class TestSmirksDedup:
    """Directly test envibiosynth.rule_fetcher.deduplicate_rules() offline."""

    def _make_pattern(self, smirks, rule_id, rule_name):
        return {
            "rule_id": rule_id,
            "rule_name": rule_name,
            "smirks": smirks,
            "reactant_filter_smarts": [],
            "product_filter_smarts": [],
            "envipath_uri": f"http://test/{rule_id}",
            "pattern_index": 0,
        }

    def test_duplicate_smirks_prefers_simple_rule_name_and_tracks_composite(self):
        patterns = [
            self._make_pattern("[C:1]=[C:2]>>[C:1]-[C:2]", "id-001", "bt0291"),
            self._make_pattern("[C:1]=[C:2]>>[C:1]-[C:2]", "id-002", "bt0291-1129"),
        ]
        log: list[str] = []
        result = deduplicate_rules(patterns, validation_log=log)
        assert len(result) == 1
        assert result[0]["rule_name"] == "bt0291-1129"
        assert result[0]["rule_id"] == "id-002"
        assert result[0]["composite_rule_name"] == "bt0291"
        assert len(log) == 1
        assert "DUPLICATE_SMIRKS" in log[0]

    def test_simple_first_keeps_simple_and_records_composite(self):
        patterns = [
            self._make_pattern("[C:1]=[C:2]>>[C:1]-[C:2]", "id-002", "bt0291-1129"),
            self._make_pattern("[C:1]=[C:2]>>[C:1]-[C:2]", "id-001", "bt0291"),
        ]
        result = deduplicate_rules(patterns)
        assert len(result) == 1
        assert result[0]["rule_name"] == "bt0291-1129"
        assert result[0]["rule_id"] == "id-002"
        assert result[0]["composite_rule_name"] == "bt0291"

    def test_different_smirks_preserved(self):
        patterns = [
            self._make_pattern("[C:1]=[C:2]>>[C:1]-[C:2]", "id-001", "bt0291"),
            self._make_pattern("[C:1][Cl]>>[C:1][OH]", "id-002", "bt0029"),
        ]
        result = deduplicate_rules(patterns)
        assert len(result) == 2

    def test_many_duplicates(self):
        patterns = []
        for i in range(65):
            smirks = f"[C:1]{i}>>[C:1]"
            patterns.append(self._make_pattern(smirks, f"composite-{i}", f"bt{i:04d}"))
            patterns.append(self._make_pattern(smirks, f"simple-{i}", f"bt{i:04d}-{i + 1000}"))
        for i in range(200):
            patterns.append(self._make_pattern(f"[N:1]{i}>>[N:1]", f"unique-{i}", f"btU{i:04d}"))

        result = deduplicate_rules(patterns)
        assert len(result) == 265
        assert len({r["smirks"] for r in result}) == 265
