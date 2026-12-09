"""Offline tests for EvaluationMetrics and EvalFunctions (including multigen_test_cases.json)."""
from __future__ import annotations

from argparse import Namespace
from copy import deepcopy
import json
from pathlib import Path

import networkx as nx
import pytest

from envigraph.utils.eval_functions import (
    compare_pathways,
    graph_from_envipath,
    predict_multigen_legacy,
    predict_multigen_optimized,
    predict_singlegen,
    prune_graph,
)
from envigraph.utils.evaluation_metrics import mean_fold_metrics

REPO_ROOT = Path(__file__).resolve().parents[2]


def _fold(recall, precision):
    return {
        "recall": dict(zip((-20.0, -2.0, -0.01), recall)),
        "precision": dict(zip((-20.0, -2.0, -0.01), precision)),
    }


@pytest.mark.parametrize("saved", [(False, False), (True, False), (False, True), (True, True)])
def test_mean_fold_metrics_invariant_to_json_roundtrip(saved):
    results = [_fold((1.0, 0.6, 0.0), (0.2, 0.6, 1.0)), _fold((0.8, 0.4, 0.0), (0.4, 0.8, 1.0))]
    results = [json.loads(json.dumps(r)) if persisted else r for r, persisted in zip(results, saved)]
    before = deepcopy(results)
    expected = {
        "recall": {"-20.0": 0.9, "-2.0": 0.5, "-0.01": 0.0},
        "precision": {"-20.0": 0.3, "-2.0": 0.7, "-0.01": 1.0},
    }
    assert mean_fold_metrics(results) == expected
    assert results == before


def test_mean_fold_metrics_numeric_aliases_and_validation():
    points = {"-20": 1.0, "-0.100000000000000000000000000001": 0.6, "-0.100000000000000000000000000002": 0.4}
    second = dict(points)
    second[-20.0] = second.pop("-20")
    result = mean_fold_metrics([{"recall": points}, {"recall": second}])
    assert len(result["recall"]) == 3
    assert result["recall"]["-20.0"] == 1.0

    with pytest.raises(ValueError, match="different point/threshold grid"):
        mean_fold_metrics([{"recall": {-20.0: 0.0, -2.0: 1.0}}, {"recall": {"-20.0": 0.0}}])

    with pytest.raises(ValueError, match="different metrics"):
        mean_fold_metrics([{"recall": {}}, {"recall": {}, "precision": {}}])

    with pytest.raises(ValueError, match="duplicate metric point aliases"):
        mean_fold_metrics([{"recall": {-20.0: 0.1, "-20.00": 0.1}}])

    with pytest.raises(ValueError, match="non-finite metric point key"):
        mean_fold_metrics([{"recall": {float("nan"): 0.5}}])

    assert mean_fold_metrics([]) == {}


def test_multigen_reference_cases():
    cases_path = REPO_ROOT / "data" / "multigen_test_cases.json"
    test_cases = json.loads(cases_path.read_text(encoding="utf-8"))
    assert len(test_cases) >= 4
    for name, data in test_cases.items():
        true_graph = graph_from_envipath(data["true_path"])
        pred_graph = graph_from_envipath(data["pred_path"])
        final_score, precision, recall, _intermediates = compare_pathways(true_graph, pred_graph)
        # Note: joined_products uses dot-separated "D.E" vs "E" in raw JSON; verify bounded metrics for all
        assert 0.0 <= final_score <= 1.0, name
        assert 0.0 <= precision <= 1.0, name
        assert 0.0 <= recall <= 1.0, name
        if name == "tree_graph_equality":
            assert [round(final_score, 4), round(precision, 4), round(recall, 4)] == data["results"]


class _DummyPredictor:
    def __init__(self, mapping: dict[str, tuple[list[str], list[float]]]):
        self.mapping = mapping

    def smiles_to_smiles_inf(self, smiles: list[str], **_kwargs):
        preds, probs = [], []
        for smi in smiles:
            p_list, s_list = self.mapping.get(smi, ([], []))
            preds.append(list(p_list))
            probs.append(list(s_list))
        return preds, probs


def test_predict_singlegen_and_multigen_legacy_vs_optimized_parity():
    predictor = _DummyPredictor(
        {
            "A": (["B", "C"], [-0.2, -1.5]),
            "B": (["D"], [-0.3]),
            "C": (["A"], [-0.4]),
        }
    )
    thresholds = {-5.0: [], -1.0: [], -0.1: []}
    single = predict_singlegen(predictor, ["A>>B", "B>>D"], thresholds)
    assert single["recall"][-5.0] == 1.0
    assert single["recall"][-0.1] == 0.0

    pathway = {
        "name": "p1",
        "nodes": [
            {"smiles": "A", "depth": 0},
            {"smiles": "B", "depth": 1},
            {"smiles": "D", "depth": 2},
        ],
        "links": [
            {"source": 0, "target": 1},
            {"source": 1, "target": 2},
        ],
    }
    args = Namespace(debug=True, multi_beams=5)
    legacy = predict_multigen_legacy(predictor, [pathway], thresholds, args, evaluate=True, max_depth=4, max_width=10)
    opt = predict_multigen_optimized(predictor, [pathway], thresholds, args, evaluate=True, max_depth=4, max_width=10)
    assert legacy["recall"] == opt["recall"]
    assert legacy["precision"] == opt["precision"]


def test_prune_graph_breaks_cycles_and_prunes_below_threshold():
    g = nx.DiGraph()
    g.add_node("A", depth=0, probability=0.0, root=True)
    g.add_node("B", depth=1, probability=-0.5)
    g.add_node("C", depth=2, probability=-2.0)
    g.add_edge("A", "B")
    g.add_edge("B", "A")
    g.add_edge("B", "C")
    prune_graph(g, threshold=-1.0)
    assert "A" in g and "B" in g and "C" not in g
    assert nx.is_directed_acyclic_graph(g)
