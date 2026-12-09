"""
EnviFormer a transformer based method for the prediction of biodegradation products and pathways
Copyright (C) 2024  Liam Brydon
Contact at: lbry121@aucklanduni.ac.nz

Modified 2025-2026 by the enviGraph authors (University of Auckland) for
package integration, optimized multi-generation pathway expansion, and
repository-relative example test case resolution.

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as
published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""
import json
import os
from pathlib import Path

from joblib import Parallel, delayed
import networkx as nx
from tqdm import tqdm

from envigraph.utils.format_data import get_workers, plot_pr_curve, sort_recall_precision


def get_shortest_path(pathway, in_start_node, in_end_node):
    try:
        pred = nx.shortest_path(pathway, source=in_start_node, target=in_end_node)
    except nx.NetworkXNoPath:
        return []
    pred.remove(in_start_node)
    pred.remove(in_end_node)
    return pred


def set_pathway_eval_weight(pathway):
    node_eval_weights = {}
    for node in pathway.nodes:
        node_eval_weights[node] = (
            1 / (2 ** pathway.nodes[node]["depth"]) if pathway.nodes[node]["depth"] >= 0 else 0
        )
    return node_eval_weights


def get_depth_adjusted_pathway(data_pathway, pred_pathway, intermediates):
    if len(intermediates) < 1:
        return pred_pathway
    root_nodes = pred_pathway.graph["root_nodes"]
    for node in pred_pathway.nodes:
        if node in root_nodes:
            continue
        if node in intermediates and node not in data_pathway:
            pred_pathway.nodes[node]["depth"] = -99
        else:
            shortest_path_list = []
            for root_node in root_nodes:
                shortest_path_nodes = get_shortest_path(pred_pathway, root_node, node)
                if shortest_path_nodes:
                    shortest_path_list.append(shortest_path_nodes)

            if shortest_path_list:
                shortest_path_nodes = min(shortest_path_list, key=len)
                num_ints = sum(
                    1
                    for shortest_path_node in shortest_path_nodes
                    if shortest_path_node in intermediates
                )
                pred_pathway.nodes[node]["depth"] -= num_ints
    return pred_pathway


def assign_next_depth(pathway, current_depth):
    new_assigned_nodes = False
    current_depth_nodes = {n for n in pathway.nodes if pathway.nodes[n]["depth"] == current_depth}
    for node in current_depth_nodes:
        successors = pathway.successors(node)
        for s in successors:
            if pathway.nodes[s]["depth"] < 0:
                pathway.nodes[s]["depth"] = current_depth + 1
                new_assigned_nodes = True
    return new_assigned_nodes


def get_pathway_with_depth(pathway):
    """Recalculates depths in the pathway."""
    current_depth = 0
    for node in pathway.nodes:
        if node in pathway.graph["root_nodes"]:
            pathway.nodes[node]["depth"] = current_depth
        else:
            pathway.nodes[node]["depth"] = -99

    while assign_next_depth(pathway, current_depth):
        current_depth += 1
    return pathway


def initialise_pathway(pathway):
    pathway.graph["root_nodes"] = {n for n in pathway.nodes if pathway.nodes[n]["depth"] == 0}
    pathway = get_pathway_with_depth(pathway)
    return pathway


def compare_pathways(data_pathway, pred_pathway):
    """Compare two pathways for multi-gen evaluation.
    Requires the input pathways to be NetworkX directed graphs created by
    graph_from_envipath or graph_from_serializable.
    """
    data_pathway = initialise_pathway(data_pathway)
    pred_pathway = initialise_pathway(pred_pathway)
    intermediates = find_intermediates(data_pathway, pred_pathway)

    if intermediates:
        pred_pathway = get_depth_adjusted_pathway(data_pathway, pred_pathway, intermediates)

    test_pathway_eval_weights = set_pathway_eval_weight(data_pathway)
    pred_pathway_eval_weights = set_pathway_eval_weight(pred_pathway)

    common_nodes = get_common_nodes(pred_pathway, data_pathway)

    data_only_nodes = {n for n in data_pathway.nodes if n not in common_nodes}
    pred_only_nodes = {n for n in pred_pathway.nodes if n not in common_nodes}

    score_TP, score_FP, score_FN = 0.0, 0.0, 0.0

    for node in common_nodes:
        if pred_pathway.nodes[node]["depth"] > 0:
            score_TP += test_pathway_eval_weights[node]

    for node in data_only_nodes:
        if data_pathway.nodes[node]["depth"] > 0:
            score_FN += test_pathway_eval_weights[node]

    for node in pred_only_nodes:
        if pred_pathway.nodes[node]["depth"] > 0:
            score_FP += pred_pathway_eval_weights[node]

    final_score = score_TP / denom if (denom := score_TP + score_FP + score_FN) > 0 else 0.0
    precision = score_TP / denom if (denom := score_TP + score_FP) > 0 else 0.0
    recall = score_TP / denom if (denom := score_TP + score_FN) > 0 else 0.0
    return final_score, precision, recall, intermediates


def find_intermediates(data_pathway, pred_pathway):
    common_nodes = get_common_nodes(pred_pathway, data_pathway)
    intermediates = set()
    for node in common_nodes:
        down_stream_nodes = data_pathway.successors(node)
        for down_stream_node in down_stream_nodes:
            if down_stream_node in pred_pathway:
                all_ints = get_shortest_path(pred_pathway, node, down_stream_node)
                intermediates.update(all_ints)
    return intermediates


def get_common_nodes(pred_pathway, data_pathway):
    common_nodes = set()
    for node in data_pathway.nodes:
        is_pathway_root_node = node in data_pathway.graph["root_nodes"]
        is_this_root_node = node in pred_pathway.graph["root_nodes"]
        if node in pred_pathway.nodes:
            if is_pathway_root_node is False and is_this_root_node is False:
                common_nodes.add(node)
            elif is_pathway_root_node and is_this_root_node:
                common_nodes.add(node)
    return common_nodes


def predict_singlegen(model, test_reactions, thresholds):
    """Evaluate single-generation model performance on standardized test_reactions."""
    correct = {t: 0 for t in thresholds}
    predicted = {t: 0 for t in thresholds}
    predictions, probabilities = model.smiles_to_smiles_inf([r.split(">>")[0] for r in test_reactions])
    true_dict = {}
    for r in test_reactions:
        reactant, true_product_set = r.split(">>")
        true_product_set = {p for p in true_product_set.split(".")}
        if reactant not in true_dict:
            true_dict[reactant] = []
        true_dict[reactant].append(true_product_set)
    pred_dict = {}
    assert len(test_reactions) == len(predictions)
    for k, (pred_smiles, pred_proba) in enumerate(zip(predictions, probabilities)):
        reactant, _true_product = test_reactions[k].split(">>")
        if reactant not in pred_dict:
            pred_dict[reactant] = {"predict": [], "scores": []}
        for smiles, proba in zip(pred_smiles, pred_proba):
            smiles = set(smiles.split("."))
            if smiles not in pred_dict[reactant]["predict"]:
                pred_dict[reactant]["predict"].append(smiles)
                pred_dict[reactant]["scores"].append(proba)
    for threshold in correct:
        for reactant, product_sets in true_dict.items():
            pred_smiles = pred_dict[reactant]["predict"]
            pred_scores = pred_dict[reactant]["scores"]
            pred_smiles = [s for i, s in enumerate(pred_smiles) if pred_scores[i] > threshold]
            predicted[threshold] += len(pred_smiles)
            for true_set in product_sets:
                for pred_set in pred_smiles:
                    if len(true_set - pred_set) == 0:
                        correct[threshold] += 1
                        break
    recall = {k: v / len(test_reactions) for k, v in correct.items()}
    precision = {k: v / predicted[k] if predicted[k] > 0 else 0 for k, v in correct.items()}
    save_predictions = {}
    for reactant, true_products in true_dict.items():
        pred_smiles = pred_dict[reactant]["predict"]
        pred_smiles = [".".join(p) for p in pred_smiles]
        pred_scores = pred_dict[reactant]["scores"]
        true_products = [".".join(t) for t in true_products]
        save_predictions[reactant] = {"actual": true_products, "predict": pred_smiles, "scores": pred_scores}
    return {"predictions": save_predictions, "recall": recall, "precision": precision}


def _cache_multigen_predictions(model, input_mols, prediction_cache, num_beams):
    missing_mols = []
    seen = set()
    for mol in input_mols:
        if mol not in prediction_cache and mol not in seen:
            missing_mols.append(mol)
            seen.add(mol)

    if missing_mols:
        predictions, probabilities = model.smiles_to_smiles_inf(missing_mols, num_beams=num_beams)
        for mol, pred, prob in zip(missing_mols, predictions, probabilities):
            prediction_cache[mol] = (list(pred), [float(p) for p in prob])


def _select_top_layer_predictions(input_mols, output_mols, output_probabilities, max_width):
    if max_width <= 0:
        return input_mols, output_mols, output_probabilities

    flat_predictions = []
    for i, probs in enumerate(output_probabilities):
        for j, prob in enumerate(probs):
            flat_predictions.append((float(prob), i, j))

    flat_predictions.sort(key=lambda prediction: prediction[0], reverse=True)
    sorted_layer = {}
    for _, i, j in flat_predictions[:max_width]:
        sorted_layer.setdefault(input_mols[i], []).append([output_mols[i][j], output_probabilities[i][j]])

    sorted_input, sorted_output, sorted_probs = [], [], []
    for in_mol, pred in sorted_layer.items():
        sorted_input.append(in_mol)
        sorted_output.append([p[0] for p in pred])
        sorted_probs.append([p[1] for p in pred])

    return sorted_input, sorted_output, sorted_probs


def predict_multigen(model, test_pathways, thresholds, args, evaluate=True, max_depth=7, max_width=50):
    eval_mode = getattr(args, "multigen_eval_mode", "legacy")
    if eval_mode == "optimized":
        return predict_multigen_optimized(
            model,
            test_pathways,
            thresholds,
            args,
            evaluate=evaluate,
            max_depth=max_depth,
            max_width=max_width,
        )
    if eval_mode != "legacy":
        raise ValueError(f"Unknown multigen evaluation mode: {eval_mode}")
    return predict_multigen_legacy(
        model,
        test_pathways,
        thresholds,
        args,
        evaluate=evaluate,
        max_depth=max_depth,
        max_width=max_width,
    )


def predict_multigen_legacy(model, test_pathways, thresholds, args, evaluate=True, max_depth=7, max_width=50):
    thresholds = {t: [] for t in thresholds}
    min_threshold = min(thresholds.keys())
    co2 = {"O=C=O", "C(=O)=O"}
    multi_test_output = {"predictions": [], "recall": [], "precision": []}
    if getattr(args, "debug", False):
        test_pathways = test_pathways[:2]
    for pathway in tqdm(test_pathways, desc="Testing multigen"):
        graph = nx.DiGraph(name=pathway.get("name", ""))
        root_nodes = []
        pathway_max_depth = pathway.get("max_depth", max_depth)
        for node in pathway["nodes"]:
            if node["depth"] == 0:
                root_nodes.append(node["smiles"])
        if len(root_nodes) == 0:
            print(f"Can't find root for pathway {pathway.get('name', '')}, skipping pathway")
            continue
        if len(root_nodes) > 1:
            print(f"More than one root node for pathway {pathway.get('name', '')}, skipping")
            continue
        for node in root_nodes:
            graph.add_node(node, depth=0, probability=0.0, root=True)
        input_mols = root_nodes
        for d in range(1, pathway_max_depth):
            next_layer = []
            output_mols, output_probabilities = model.smiles_to_smiles_inf(input_mols, num_beams=5)

            if max_width > 0:
                flat_indices = []
                flat_probabilities = []
                for i, probs in enumerate(output_probabilities):
                    for j, prob in enumerate(probs):
                        flat_indices.append([i, j])
                        flat_probabilities.append(prob)
                flat_indices = sorted(zip(flat_indices, flat_probabilities), key=lambda x: x[1], reverse=True)
                sorted_layer = {}
                for indices, _ in flat_indices[:max_width]:
                    i, j = indices
                    sorted_layer[input_mols[i]] = sorted_layer.setdefault(input_mols[i], []) + [
                        [output_mols[i][j], output_probabilities[i][j]]
                    ]
                sorted_input, sorted_output, sorted_probs = [], [], []
                for in_mol, pred in sorted_layer.items():
                    sorted_input.append(in_mol)
                    out = [p[0] for p in pred]
                    prob = [p[1] for p in pred]
                    sorted_output.append(out)
                    sorted_probs.append(prob)
                input_mols, output_mols, output_probabilities = sorted_input, sorted_output, sorted_probs

            for input_mol, output_mol, output_probability in zip(input_mols, output_mols, output_probabilities):
                if input_mol not in graph:
                    continue

                for mol_smiles, mol_probability in zip(output_mol, output_probability):
                    conditional_probability = graph.nodes[input_mol]["probability"] + mol_probability

                    for mol in mol_smiles.split("."):
                        mol = mol.replace("*", "")
                        if conditional_probability >= min_threshold and mol not in co2:
                            if mol not in graph:
                                graph.add_node(mol, depth=d, probability=conditional_probability)
                                next_layer.append(mol)
                            if input_mol != mol:
                                graph.add_edge(input_mol, mol, edge_probability=mol_probability)

            if len(next_layer) == 0 or len(graph.nodes) > 1000:
                break
            input_mols = next_layer
        multi_test_output["predictions"].append([pathway, graph])
    if evaluate:
        recall, precision = process_compare_pathways_legacy(args, multi_test_output, thresholds, plot_curve=False)
        multi_test_output["precision"] = precision
        multi_test_output["recall"] = recall
    return multi_test_output


def predict_multigen_optimized(model, test_pathways, thresholds, args, evaluate=True, max_depth=7, max_width=50):
    thresholds = {t: [] for t in thresholds}
    min_threshold = min(thresholds.keys())
    num_beams = getattr(args, "multi_beams", 5)
    co2 = {"O=C=O", "C(=O)=O"}
    multi_test_output = {"predictions": [], "recall": [], "precision": []}
    if getattr(args, "debug", False):
        test_pathways = test_pathways[:2]

    pathway_states = []
    for pathway in tqdm(test_pathways, desc="Testing multigen"):
        graph = nx.DiGraph(name=pathway.get("name", ""))
        root_nodes = []
        pathway_max_depth = pathway.get("max_depth", max_depth)
        for node in pathway["nodes"]:
            if node["depth"] == 0:
                root_nodes.append(node["smiles"])
        if len(root_nodes) == 0:
            print(f"Can't find root for pathway {pathway.get('name', '')}, skipping pathway")
            continue
        if len(root_nodes) > 1:
            print(f"More than one root node for pathway {pathway.get('name', '')}, skipping")
            continue
        for node in root_nodes:
            graph.add_node(node, depth=0, probability=0.0, root=True)
        pathway_states.append(
            {
                "pathway": pathway,
                "graph": graph,
                "frontier": root_nodes,
                "max_depth": pathway_max_depth,
                "done": False,
            }
        )

    prediction_cache = {}
    max_pathway_depth = max((state["max_depth"] for state in pathway_states), default=0)
    for d in tqdm(range(1, max_pathway_depth), desc="Expanding multigen"):
        active_states = []
        input_mols_to_predict = []
        for state in pathway_states:
            if state["done"] or d >= state["max_depth"]:
                continue
            if len(state["frontier"]) == 0 or len(state["graph"].nodes) > 1000:
                state["done"] = True
                continue
            active_states.append(state)
            input_mols_to_predict.extend(state["frontier"])

        if len(active_states) == 0:
            break

        _cache_multigen_predictions(model, input_mols_to_predict, prediction_cache, num_beams)

        for state in active_states:
            graph = state["graph"]
            input_mols = state["frontier"]
            next_layer = []
            cached_predictions = [prediction_cache[mol] for mol in input_mols]
            output_mols = [pred for pred, _ in cached_predictions]
            output_probabilities = [prob for _, prob in cached_predictions]
            input_mols, output_mols, output_probabilities = _select_top_layer_predictions(
                input_mols, output_mols, output_probabilities, max_width
            )

            for input_mol, output_mol, output_probability in zip(input_mols, output_mols, output_probabilities):
                if input_mol not in graph:
                    continue

                for mol_smiles, mol_probability in zip(output_mol, output_probability):
                    conditional_probability = graph.nodes[input_mol]["probability"] + mol_probability

                    for mol in mol_smiles.split("."):
                        mol = mol.replace("*", "")
                        if conditional_probability >= min_threshold and mol not in co2:
                            if mol not in graph:
                                graph.add_node(mol, depth=d, probability=conditional_probability)
                                next_layer.append(mol)
                            if input_mol != mol:
                                graph.add_edge(input_mol, mol, edge_probability=mol_probability)

            if len(next_layer) == 0 or len(graph.nodes) > 1000:
                state["done"] = True
            state["frontier"] = next_layer

    for state in pathway_states:
        multi_test_output["predictions"].append([state["pathway"], state["graph"]])

    if evaluate:
        recall, precision = process_compare_pathways_optimized(args, multi_test_output, thresholds, plot_curve=False)
        multi_test_output["precision"] = precision
        multi_test_output["recall"] = recall
    return multi_test_output


def graph_to_serializable(graph):
    """Convert a NetworkX graph to a serializable dictionary."""
    return {
        "nodes": {node: graph.nodes[node] for node in graph.nodes()},
        "edges": nx.to_dict_of_dicts(graph),
    }


def graph_from_serializable(data):
    """Recreate a NetworkX graph from a serializable dictionary."""
    graph = nx.from_dict_of_dicts(data["edges"], create_using=nx.DiGraph)
    nx.set_node_attributes(graph, data["nodes"])
    return graph


def graph_from_envipath(data):
    graph = nx.DiGraph(name=data.get("name", ""))
    nodes = data["nodes"]
    co2 = {"O=C=O", "C(=O)=O"}
    for link in data["links"]:
        source = nodes[link["source"]]
        target = nodes[link["target"]]
        if source["smiles"] not in graph:
            graph.add_node(source["smiles"], depth=source["depth"])
        else:
            graph.nodes[source["smiles"]]["depth"] = min(source["depth"], graph.nodes[source["smiles"]]["depth"])
        if target["smiles"] not in graph and target["smiles"] not in co2:
            graph.add_node(target["smiles"], depth=target["depth"])
        elif target["smiles"] not in co2:
            graph.nodes[target["smiles"]]["depth"] = min(target["depth"], graph.nodes[target["smiles"]]["depth"])
        if target["smiles"] not in co2 and target["smiles"] != source["smiles"]:
            graph.add_edge(source["smiles"], target["smiles"])
    return graph


def process_compare_pathways(args, test_output, thresholds, plot_curve=True):
    return process_compare_pathways_legacy(args, test_output, thresholds, plot_curve=plot_curve)


def process_compare_pathways_legacy(args, test_output, thresholds, plot_curve=True):
    for i, (_true, pred) in enumerate(test_output["predictions"]):
        if not isinstance(pred, dict):
            test_output["predictions"][i][1] = graph_to_serializable(pred)
    results = Parallel(n_jobs=get_workers(getattr(args, "debug", False)), verbose=2)(
        delayed(pathway_analysis)(test_output, threshold, args) for threshold in thresholds
    )
    for threshold, result in results:
        thresholds[threshold] = result
    precision = {}
    recall = {}
    for threshold in thresholds:
        precision_sum = [result[1] for result in thresholds[threshold]]
        recall_sum = [result[2] for result in thresholds[threshold]]
        precision[threshold] = sum(precision_sum) / len(precision_sum) if precision_sum else 0.0
        recall[threshold] = sum(recall_sum) / len(recall_sum) if recall_sum else 0.0

    if plot_curve:
        sorted_recall, sorted_precision, area_under_curve = sort_recall_precision(recall, precision)
        plot_pr_curve(
            sorted_recall,
            sorted_precision,
            area_under_curve,
            f"{args.data_name} MultiGen",
            f"{args.model_name}/{args.data_name}_{args.preprocessor}",
            "multigen",
        )
    return recall, precision


def process_compare_pathways_optimized(args, test_output, thresholds, plot_curve=True):
    pathway_records = []
    for i, (true, pred) in enumerate(test_output["predictions"]):
        predicted_graph_dict = pred if isinstance(pred, dict) else graph_to_serializable(pred)
        test_output["predictions"][i][1] = predicted_graph_dict
        pathway_records.append((graph_from_envipath(true), predicted_graph_dict))

    results = Parallel(n_jobs=get_workers(getattr(args, "debug", False)), verbose=2)(
        delayed(pathway_analysis_optimized)(pathway_records, threshold, args) for threshold in thresholds
    )
    for threshold, result in results:
        thresholds[threshold] = result
    precision = {}
    recall = {}
    for threshold in thresholds:
        precision_sum = [result[1] for result in thresholds[threshold]]
        recall_sum = [result[2] for result in thresholds[threshold]]
        precision[threshold] = sum(precision_sum) / len(precision_sum) if precision_sum else 0.0
        recall[threshold] = sum(recall_sum) / len(recall_sum) if recall_sum else 0.0

    if plot_curve:
        sorted_recall, sorted_precision, area_under_curve = sort_recall_precision(recall, precision)
        plot_pr_curve(
            sorted_recall,
            sorted_precision,
            area_under_curve,
            f"{args.data_name} MultiGen",
            f"{args.model_name}/{args.data_name}_{args.preprocessor}",
            "multigen",
        )
    return recall, precision


def pathway_analysis(test_output, threshold, args):
    scores = []
    for pathway in test_output["predictions"]:
        true, predicted_graph_dict = pathway
        predicted_graph = graph_from_serializable(predicted_graph_dict)
        true_graph = graph_from_envipath(true)

        prune_graph(predicted_graph, threshold)
        p_way_score, precision, recall, _intermediates = compare_pathways(true_graph, predicted_graph)
        scores.append((p_way_score, precision, recall))

    return threshold, scores


def pathway_analysis_optimized(pathway_records, threshold, args):
    scores = []
    for true_graph, predicted_graph_dict in pathway_records:
        predicted_graph = graph_from_serializable(predicted_graph_dict)
        prune_graph(predicted_graph, threshold)
        p_way_score, precision, recall, _intermediates = compare_pathways(true_graph, predicted_graph)
        scores.append((p_way_score, precision, recall))

    return threshold, scores


def prune_graph(graph, threshold):
    """Prunes nodes in the graph based on their precomputed log probabilities."""
    while True:
        try:
            cycle = nx.find_cycle(graph)
            graph.remove_edge(*cycle[-1])
        except nx.NetworkXNoCycle:
            break

    for node in list(graph.nodes):
        if graph.nodes[node]["probability"] < threshold:
            graph.remove_node(node)
    for node in list(nx.isolates(graph)):
        if graph.nodes[node]["depth"] != 0:
            graph.remove_node(node)
    root_nodes = [n for n in graph.nodes if "root" in graph.nodes[n]]
    if not root_nodes:
        return
    root_node = root_nodes[0]
    descendants = nx.descendants(graph, root_node)
    descendants.add(root_node)
    for node in list(graph.nodes):
        if node not in descendants:
            graph.remove_node(node)


def multi_gen_examples():
    cwd_path = Path("data/multigen_test_cases.json")
    path = cwd_path if cwd_path.is_file() else Path(__file__).resolve().parents[2] / "data" / "multigen_test_cases.json"
    with path.open(encoding="utf-8") as file:
        test_cases = json.load(file)
    score_type = ["Accuracy", "Precision", "Recall"]
    for case, data in test_cases.items():
        print(f"Testing case {case}")
        true_path = graph_from_envipath(data["true_path"])
        pred_path = graph_from_envipath(data["pred_path"])
        expected_results = data["results"]
        final_score, precision, recall, _ = compare_pathways(true_path, pred_path)
        results = [round(final_score, 4), round(precision, 4), round(recall, 4)]
        for i, r in enumerate(results):
            pass_metric = "PASS" if r == expected_results[i] else "FAILED"
            print(f"{score_type[i]}: {pass_metric}")
            if pass_metric == "FAILED":
                print(f"Expected {score_type[i]} to be {expected_results[i]}, got {results[i]}")


if __name__ == "__main__":
    multi_gen_examples()
