"""
EnviFormer a transformer based method for the prediction of biodegradation products and pathways
Copyright (C) 2024  Liam Brydon
Contact at: lbry121@aucklanduni.ac.nz

Modified 2025-2026 by the enviGraph authors (University of Auckland) for
package integration, published synthetic corpus registry, explicit payload
provenance verification, and repository-relative tokenizer resolution.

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
import re
from typing import Iterable

from joblib import Parallel, delayed
import numpy as np
from py4j.java_gateway import JavaGateway
from rdkit import Chem
from sklearn.metrics import auc
from sklearn.model_selection import KFold, train_test_split
import torch
from torch import Tensor, tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# Global gateway instance
_gateway = None


REACTION_FILE_DATASETS = {
    "merged_xenobiotics_v1_depth1__qc_final": (
        "data/synthetic_pretraining/merged_xenobiotics_v1_depth1__qc_final.txt"
    ),
    "merged_xenobiotics_v1_depth1__raw_tagged": (
        "data/synthetic_pretraining/merged_xenobiotics_v1_depth1__raw_tagged.txt"
    ),
    "susdat_pubchem_expanded_depth1__qc_final": (
        "data/synthetic_pretraining/susdat_pubchem_expanded_depth1__qc_final.txt"
    ),
    "susdat_pubchem_expanded_depth1__raw_tagged": (
        "data/synthetic_pretraining/susdat_pubchem_expanded_depth1__raw_tagged.txt"
    ),
}


def default_tokenizer_path() -> Path:
    """Resolve data/tokenizers_stereo.json from CWD or the repository root."""
    cwd_path = Path("data/tokenizers_stereo.json")
    if cwd_path.is_file():
        return cwd_path
    return Path(__file__).resolve().parents[2] / "data" / "tokenizers_stereo.json"


def load_registered_tokenizer(
    tokenizer_name: str = "regex", tokenizer_path: str | Path | None = None
) -> tuple[dict[str, int], dict[int, str]]:
    """Load the tracked 194-token vocabulary without requiring a pretrained checkpoint."""
    path = Path(tokenizer_path) if tokenizer_path else default_tokenizer_path()
    with path.open(encoding="utf-8") as token_file:
        tokenizers = json.load(token_file)
    try:
        char_to_i = tokenizers[tokenizer_name]
    except KeyError as exc:
        raise KeyError(f"{tokenizer_name} is not a valid tokenizer") from exc
    i_to_char = {int(i): char for char, i in char_to_i.items()}
    return char_to_i, i_to_char


def get_gateway():
    global _gateway
    if _gateway is None:
        try:
            _gateway = JavaGateway()
        except Exception as e:
            print(f"Failed to connect to Java Gateway: {e}")
            raise e
    return _gateway


def get_thresholds(value_type=list):
    thresholds = {}
    thresholds.update({i / 100: value_type() for i in range(-2000, -200, 10)})
    thresholds.update({i / 1000: value_type() for i in range(-2000, 0, 10)})
    return thresholds


def regex_tokenizer(smile: str) -> list:
    """Tokenizes a SMILES string using a regular expression."""
    pattern = r"(\[|\]|[A-Z][a-z]|[A-Z]|[a-z]|\%[0-9]{2}|:[0-9]{3}|:[0-9]{2}|:[0-9]|[0-9]{2}|[0-9]|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$)"
    regex = re.compile(pattern)
    tokens = regex.findall(smile)
    assert smile == "".join(tokens), "Regex SMILE is not the same as original SMILE"
    return tokens


def encode_mol(mol: str, tokenizer: dict, args, enclose: bool = True) -> Tensor | None:
    """Encode a SMILES string into a LongTensor of token IDs, or None on failure."""
    tokenizer_type = getattr(args, "tokenizer", "regex")
    max_len = getattr(args, "max_len", 256)
    min_len = getattr(args, "min_len", 0)
    if tokenizer_type == "regex":
        try:
            tokens = [tokenizer[token] for token in regex_tokenizer(mol)]
        except (KeyError, AssertionError):
            return None
        if enclose:
            tokens = [tokenizer["som"]] + tokens + [tokenizer["eom"]]
        if len(tokens) > max_len or len(tokens) < min_len:
            return None
        return tensor(tokens, dtype=torch.long)
    raise ValueError(f"Invalid tokenizer, {tokenizer_type}")


def encode_reactions(data: list, tokenizer: dict, args, dropout: float = 0.0) -> TensorDataset:
    x = [None for _ in range(len(data))]
    y = [None for _ in range(len(data))]
    failed_encoding = 0
    max_len = 0
    parallel_out = Parallel(n_jobs=get_workers(getattr(args, "debug", False)))(
        delayed(inner)(reaction, tokenizer, args, i) for i, reaction in enumerate(tqdm(data))
    )
    for p_out in parallel_out:
        if None not in p_out:
            max_len = max(len(p_out[0]), len(p_out[1]), max_len)
            x[p_out[-1]] = p_out[0]
            y[p_out[-1]] = p_out[1]
        else:
            failed_encoding += p_out.count(None)
    x = [v for v in x if v is not None]
    y = [v for v in y if v is not None]
    print(f"Failed to encode {failed_encoding} SMILES")
    print(f"Longest SMILES is {max_len} tokens.")
    x = pad_sequence(x, padding_value=tokenizer["[nop]"], batch_first=True)
    y = pad_sequence(y, padding_value=tokenizer["[nop]"], batch_first=True)
    return TensorDataset(x, y)


def inner(reaction: str, tokenizer: dict, args, batch_num) -> tuple:
    reactant, product = reaction.split(">>")[:2]
    enc_r = encode_mol(reactant, tokenizer, args, enclose=False)
    enc_p = encode_mol(product, tokenizer, args)
    return enc_r, enc_p, reactant, batch_num


def canon_smirk(smirk, canon_func):
    smirk = smirk.strip()
    reactant, product = smirk.split(">>")[:2]

    def canon_r_side(side):
        canon = []
        for r in side.split(">"):
            c_r = [canon_func(smile) for smile in r.split(".")]
            c_r = [smile for smile in c_r if smile is not None and len(smile) > 0]
            if len(c_r) > 0:
                canon.append(".".join(c_r))
        canon = ">".join(canon)
        if len(canon) == 0:
            return None
        return canon

    canon_reactant = canon_r_side(reactant)
    if canon_reactant is None:
        return None
    canon_product = canon_r_side(product)
    if canon_product is None:
        return None
    return canon_reactant + ">>" + canon_product


def get_uspto_smirks(args) -> list:
    return load_smirks("data/uspto/full-stereo/stereo_joined.txt", args)


def load_smirks(file_name: str, args) -> list:
    with open(file_name, encoding="utf-8") as d_file:
        lines = list(d_file.readlines())
    if getattr(args, "debug", False):
        lines = lines[:2000]
    n_jobs = get_workers(getattr(args, "debug", False))
    results = Parallel(n_jobs=n_jobs)(
        delayed(canon_smirk)(line, get_canon_func(args))
        for line in tqdm(lines, desc="Preprocessing Reactions")
    )
    result_set = set()
    output = []
    for r in results:
        if r is not None and r not in result_set:
            output.append(r)
            result_set.add(r)
    return output


def get_canon_func(args):
    preprocessor = getattr(args, "preprocessor", "rdkit")
    if preprocessor == "envipath":
        return canon_smile_envipath
    if preprocessor == "rdkit":
        return canon_smile_rdkit
    raise ValueError(f"Unknown preprocessor: {preprocessor}")


def split_data(data: list, split: float = None) -> tuple[Iterable, Iterable, Iterable]:
    if split is None:
        split = 0.9
        if len(data) >= 100000:
            split = 0.95
        elif len(data) >= 600000:
            split = 0.98
    train_val_data, test_data = train_test_split(data, train_size=split, shuffle=True, random_state=1)
    train_data, val_data = train_test_split(
        train_val_data, test_size=len(test_data), shuffle=True, random_state=1
    )
    return train_data, val_data, test_data


def get_reaction_smirks(package_name: str, args) -> list:
    with open(f"data/envipath/{package_name}.json", encoding="utf-8") as d_file:
        data = json.load(d_file)
    n_jobs = get_workers(getattr(args, "debug", False))
    data = [d["smirks"] for d in data["reactions"]]
    results = Parallel(n_jobs=n_jobs)(
        delayed(canon_smirk)(r, get_canon_func(args)) for r in tqdm(data)
    )
    r_set = set()
    reactions = []
    for r in results:
        if r is not None and r not in r_set:
            r_set.add(r)
            reactions.append(r)
    return reactions


def get_raw_envipath(package_name: str) -> dict:
    with open(f"data/envipath/{package_name}.json", encoding="utf-8") as d_file:
        return json.load(d_file)


def get_all_envipath_smirks(args, files: list = None) -> list:
    if files is None:
        files = ["bbd", "soil", "sludge"]
    reactions = []
    for file in files:
        reactions.extend(get_reaction_smirks(file, args))
        if getattr(args, "debug", False) and len(reactions) > 5000:
            reactions = reactions[:5000]
            break
    return reactions


def get_workers(debug: bool = False) -> int:
    if debug:
        return 1

    cpu_count = os.cpu_count() or 2
    if "MAX_WORKERS" in os.environ:
        max_workers = int(os.environ["MAX_WORKERS"])
        return min(max_workers, max(1, cpu_count - 2))

    try:
        import psutil

        available_ram_gb = psutil.virtual_memory().available / (1024**3)
        ram_for_workers = available_ram_gb * 0.8
        ram_based_workers = max(1, int(ram_for_workers / 1.5))
    except ImportError:
        ram_based_workers = 4

    cpu_based_workers = max(1, cpu_count - 2)
    return min(ram_based_workers, cpu_based_workers)


def get_loaders(train: TensorDataset, val: TensorDataset, test: TensorDataset, batch_size: int | tuple, args):
    """Generate DataLoaders for training, validation, and test sets."""
    num_workers = get_workers(getattr(args, "debug", False))
    if isinstance(batch_size, tuple):
        train_size, val_size, test_size = batch_size
    else:
        train_size = val_size = test_size = batch_size
    train_loader = DataLoader(
        train,
        batch_size=train_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=False,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val,
        batch_size=val_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=False,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test,
        batch_size=test_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=False,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, test_loader


def get_data_splits(data: list, train_ratio: float = None) -> tuple[list, list, list]:
    reactants = []
    reactant_set = set()
    for r in data:
        reactant = r.split(">>")[0]
        if reactant not in reactant_set:
            reactants.append(reactant)
            reactant_set.add(reactant)
    mapping = False
    if any(":" in r for r in reactants):
        mapping = True
        reactants = [remove_mapping(r) for r in reactants]
    train, val, test = split_data(reactants, train_ratio)
    train = set(train)
    val = set(val)
    test = set(test)
    if mapping:
        train = [r for r in data if remove_mapping(r.split(">>")[0]) in train]
        val = [r for r in data if remove_mapping(r.split(">>")[0]) in val]
        test = [r for r in data if remove_mapping(r.split(">>")[0]) in test]
    else:
        train = [r for r in data if r.split(">>")[0] in train]
        val = [r for r in data if r.split(">>")[0] in val]
        test = [r for r in data if r.split(">>")[0] in test]
    return train, val, test


def reaction_file_folds(args, n_splits: int = 10) -> list[list]:
    """Build folds for flat reaction-file datasets (single-generation only)."""
    data, _ = get_dataset(args)
    if not data:
        raise ValueError(f"No reactions loaded for flat reaction-file dataset: {args.data_name}")

    reactants = []
    seen = set()
    mapping = False
    for reaction in data:
        reactant = reaction.split(">>")[0]
        if ":" in reactant:
            mapping = True
        key = remove_mapping(reactant) if ":" in reactant else reactant
        if key not in seen:
            reactants.append(key)
            seen.add(key)

    if len(reactants) < 2:
        raise ValueError(
            f"Need at least two unique reactants for reaction-file folds; "
            f"got {len(reactants)} for {args.data_name}"
        )

    n_splits = min(n_splits, len(reactants))
    reactants = np.array(reactants)
    folds = []

    for train_idx, test_idx in KFold(n_splits=n_splits, shuffle=True, random_state=1).split(reactants):
        train_keys = set(reactants[train_idx])
        test_keys = set(reactants[test_idx])
        train_reactions = []
        test_reactions = []

        for reaction in data:
            reactant = reaction.split(">>")[0]
            key = remove_mapping(reactant) if mapping else reactant
            if key in train_keys:
                train_reactions.append(reaction)
            elif key in test_keys:
                test_reactions.append(reaction)

        folds.append([train_reactions, [], test_reactions])

    return folds


def canon_smile_envipath(smile: str) -> str:
    gateway = get_gateway()
    return gateway.entry_point.standardSmiles(smile)


def canon_smile_rdkit(smile: str) -> str:
    mol = Chem.MolFromSmiles(smile)
    if mol is None:
        return ""
    return Chem.MolToSmiles(mol)


def get_dataset(args, num_rules: int = 1, *, tokenizer_override=None) -> tuple[list, tuple[dict, dict]]:
    """Load and cache standardized reaction SMIRKS and the vocabulary tokenizer.

    Supported pretraining identifiers:
      - USPTO: uspto_50k, uspto_mit, uspto_stereo, uspto
      - Published synthetic corpora under data/synthetic_pretraining/:
        merged_xenobiotics_v1_depth1__qc_final, merged_xenobiotics_v1_depth1__raw_tagged,
        susdat_pubchem_expanded_depth1__qc_final, susdat_pubchem_expanded_depth1__raw_tagged
      - enviPath: envipath, envipath_soil, envipath_bbd, envipath_sludge
      - Arbitrary local reaction text file via --data-file
    """
    data_name = args.data_name
    tokenizer_name = args.tokenizer
    saved_split = getattr(args, "_validated_pretraining_split", "")
    if saved_split:
        if tokenizer_override is None:
            raise ValueError("Saved-split continuation requires the saved tokenizer")
        with open(saved_split, encoding="utf-8") as stream:
            split = json.load(stream)
        if not isinstance(split, dict) or any(
            not isinstance(split.get(key), list) for key in ("train", "val", "test")
        ):
            raise ValueError(f"Invalid saved pretraining partitions: {saved_split}")
        data = [reaction for key in ("train", "val", "test") for reaction in split[key]]
        if not data or any(not isinstance(reaction, str) or ">>" not in reaction for reaction in data):
            raise ValueError(f"Saved split lacks original reaction rows: {saved_split}")
        print(f"Using validated saved pretraining split: {saved_split}; original raw payload is not required")
        return data, tokenizer_override

    cache_dir = str(
        getattr(args, "output_dir", None)
        or f"results/{args.model_name}/{data_name}_{args.preprocessor}"
    )
    cache_suffix = "_debug" if getattr(args, "debug", False) else ""
    cache_path = os.path.join(cache_dir, f"raw_data_cache{cache_suffix}.json")
    exact_payload = getattr(args, "data_file", "")
    provenance = None
    cache_usable = os.path.exists(cache_path)
    if exact_payload:
        from envigraph.utils.artifacts import file_digest

        payload_path = Path(exact_payload).resolve()
        if not payload_path.is_file():
            raise FileNotFoundError(f"Selected pretraining payload is missing: {payload_path}")
        digest = file_digest(payload_path)
        expected = getattr(args, "data_sha256", "")
        if expected and expected != digest:
            raise ValueError(f"Selected pretraining payload changed after preparation: {payload_path}")
        with payload_path.open(encoding="utf-8-sig") as stream:
            raw_rows = sum(bool(line.strip()) for line in stream)
        provenance = {
            "schema_version": 1,
            "data_name": data_name,
            "path": str(payload_path),
            "sha256": digest,
            "raw_rows": raw_rows,
            "preprocessor": args.preprocessor,
            "preprocessing_sha256": file_digest(__file__),
            "debug": bool(getattr(args, "debug", False)),
            "tokenizer": tokenizer_name,
        }
        provenance_path = Path(cache_dir) / f"raw_data_cache{cache_suffix}_identity.json"
        if cache_usable:
            previous = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.is_file() else {}
            keys = ("data_name", "sha256", "preprocessor", "preprocessing_sha256", "debug", "tokenizer")
            cache_usable = all(previous.get(key) == provenance[key] for key in keys)
            if cache_usable and previous.get("cache_sha256") != file_digest(cache_path):
                raise ValueError(f"Raw cache digest does not match its recorded payload: {cache_path}")
            if not cache_usable and (Path(cache_dir) / "split.json").exists():
                raise ValueError(
                    f"Existing saved split/cache cannot be matched to the selected payload: {cache_dir}. "
                    "Use a fresh output directory or restore the matching saved data provenance."
                )
        print(f"Selected pretraining payload: {payload_path} (SHA-256 {digest})")

    if cache_usable:
        print(f"Loading cached raw data from {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as cache_file:
            data = json.load(cache_file)
        print(f"Loaded {len(data)} reactions from cache")
    else:
        if exact_payload:
            data = load_smirks(str(payload_path), args)
        elif "uspto" in data_name:
            if data_name == "uspto":
                data = get_uspto_smirks(args)
            else:
                suffix = data_name.replace("uspto_", "")
                possible_paths = [
                    f"data/uspto/{suffix}.txt",
                    f"data/uspto/{suffix}/{suffix}.txt",
                    f"data/uspto/{suffix}/stereo_joined.txt",
                ]
                found = False
                for p in possible_paths:
                    if os.path.exists(p):
                        data = load_smirks(p, args)
                        found = True
                        break
                if not found:
                    raise FileNotFoundError(
                        f"Could not find data file for {data_name}. Checked: {possible_paths}"
                    )
        elif data_name == "envipath":
            data = get_all_envipath_smirks(args)
        elif data_name == "envipath_soil":
            data = get_all_envipath_smirks(args, files=["soil"])
        elif data_name == "envipath_bbd":
            data = get_all_envipath_smirks(args, files=["bbd"])
        elif data_name == "envipath_sludge":
            data = get_all_envipath_smirks(args, files=["sludge"])
        elif data_name in REACTION_FILE_DATASETS:
            data = load_smirks(REACTION_FILE_DATASETS[data_name], args)
        else:
            raise ValueError(f"Unknown dataset: {data_name}")

        os.makedirs(cache_dir, exist_ok=True)
        print(f"Saving raw data cache to {cache_path}")
        with open(cache_path, "w", encoding="utf-8") as cache_file:
            json.dump(data, cache_file)
        print(f"Cached {len(data)} reactions")

    if provenance is not None:
        from envigraph.utils.artifacts import file_digest

        provenance.update(retained_rows=len(data), cache_sha256=file_digest(cache_path))
        os.makedirs(cache_dir, exist_ok=True)
        for target in (provenance_path, Path(cache_dir) / "dataset_provenance.json"):
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
            temporary.replace(target)
        args.data_sha256 = provenance["sha256"]

    if tokenizer_override is not None:
        return data, tokenizer_override

    tokenizer = load_registered_tokenizer(tokenizer_name)
    return data, tokenizer


def remove_mapping(smiles, canonical=True):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=canonical)


def threshold_process(threshold, predictions):
    pred_set = set()
    max_score = float("-inf")
    min_score = 0.0
    for input_smiles, prediction in predictions.items():
        input_smiles = input_smiles.split(" ")[0]
        scores = prediction["scores"][0]
        prediction = prediction["predict"]
        product_scores = {}
        top_k = list(prediction.keys())
        top_k = max(top_k, key=lambda x: int(x.split("_")[-1]))
        k_product = prediction[top_k]
        i = int(top_k.split("_")[-1])
        k_product = k_product[:i]
        for idx, p in enumerate(k_product):
            if p in product_scores:
                product_scores[p].append(scores[idx])
            else:
                product_scores[p] = [scores[idx]]
        for product, score in product_scores.items():
            score = max(score)
            max_score = max(max_score, score)
            min_score = min(min_score, score)
            pred_reaction = input_smiles + ">>" + product
            if score >= threshold:
                pred_set.add(pred_reaction)
    return threshold, pred_set, max_score, min_score


def precision_recall_threshold(predictions, path, args, data_name=None, thresholds=None, save=True, extra_pr=None):
    if data_name is None:
        data_name = os.path.basename(os.path.normpath(path))
    reactions = set()
    for input_smiles, prediction in predictions.items():
        input_smiles = input_smiles.split(" ")[0]
        actual_p = prediction["actual"]
        for a_p in actual_p:
            reactions.add(input_smiles + ">>" + a_p)
    if thresholds is None:
        thresholds = get_thresholds(value_type=set)
    max_score = float("-inf")
    min_score = 0.0
    results = Parallel(n_jobs=get_workers(getattr(args, "debug", False)))(
        delayed(threshold_process)(t, predictions) for t in tqdm(thresholds, desc="Calculating PR curve")
    )
    for threshold, pred_set, max_s, min_s in results:
        thresholds[threshold] = pred_set
        max_score = max(max_score, max_s)
        min_score = min(min_score, min_s)
    print(f"Minimum score: {min_score}")
    print(f"Maximum score: {max_score}")

    recall = {}
    precision = {}
    for threshold, pred_set in thresholds.items():
        num_correct = len(reactions) - len(reactions - pred_set)
        recall[threshold] = num_correct / len(reactions) if reactions else 0.0
        precision[threshold] = num_correct / len(pred_set) if pred_set else 0.0

    sorted_recall, sorted_precision, area_under_curve = sort_recall_precision(recall, precision)
    if save:
        plot_pr_curve(sorted_recall, sorted_precision, area_under_curve, data_name, path, extra_pr=extra_pr)
    return recall, precision


def plot_pr_curve(recall, precision, area, data_name, path, file_name=None, extra_pr=None, plot_title=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = os.fspath(path)
    explicit_file = path.lower().endswith(".png")
    output_dir = os.path.dirname(path) if explicit_file else os.path.join("results", path)
    os.makedirs(output_dir or ".", exist_ok=True)
    fig_size = (7, 7)

    plt.figure(figsize=fig_size)
    try:
        plt.style.use("seaborn-v0_8-dark-palette")
    except OSError:
        pass
    if len(recall) > 0:
        plt.plot(recall, precision, label=f"{data_name} (AUC: {area:.4f})")
    if extra_pr is not None:
        for pr in extra_pr:
            plt.plot(pr[0], pr[1], label=pr[2])
    plt.xlim(0, 1)
    plt.ylim(0, 1)

    plt.xlabel("Recall", fontsize=16)
    plt.xticks(fontsize=16)
    plt.ylabel("Precision", fontsize=16)
    plt.yticks(fontsize=16)
    plt.title(f"Precision-Recall Curve: {data_name if plot_title is None else plot_title}", fontsize=18)
    plt.legend(fontsize=15, loc="upper right")

    try:
        if explicit_file:
            plt.savefig(path, dpi=120)
        else:
            for i in range(1, 100):
                save_loc = os.path.join(output_dir, f"precision_recall_{i if file_name is None else file_name}.png")
                if not os.path.exists(save_loc) or file_name is not None:
                    plt.savefig(save_loc, dpi=120)
                    break
    finally:
        plt.close()


def reactions_from_pathways(pathways):
    co2 = {"O=C=O", "C(=O)=O"}
    reactions_set = set()
    reactions_list = []
    for pathway in pathways:
        for edge in pathway["links"]:
            reactant = pathway["nodes"][edge["source"]]["smiles"]
            product = pathway["nodes"][edge["target"]]["smiles"]
            if product not in co2:
                reaction = reactant + ">>" + product
                if reaction not in reactions_set:
                    reactions_list.append(reaction)
                    reactions_set.add(reaction)
    return reactions_list


def standardise_pathways(pathways, canon_func):
    for pathway in tqdm(pathways, desc="Fixing pathway edges and canonicalising SMILES"):
        edges_list = pathway["links"]
        nodes_list = pathway["nodes"]
        source_changes = {}
        target_changes = {}
        for i, edge in enumerate(edges_list):
            source = nodes_list[edge["source"]]
            source_i = edge["source"]
            target = nodes_list[edge["target"]]
            target_i = edge["target"]
            while source["depth"] == -1:
                for edge2 in edges_list:
                    if nodes_list[edge2["target"]] == source:
                        source = nodes_list[edge2["source"]]
                        source_i = edge2["source"]
                        break
            while target["depth"] == -1:
                for edge2 in edges_list:
                    if nodes_list[edge2["source"]] == target:
                        target = nodes_list[edge2["target"]]
                        target_i = edge2["target"]
                        break
            if edge["source"] != source_i:
                source_changes[i] = source_i
            if edge["target"] != target_i:
                target_changes[i] = target_i
        for i in source_changes:
            edges_list[i]["source"] = source_changes[i]
        for i in target_changes:
            edges_list[i]["target"] = target_changes[i]
        for node in pathway["nodes"]:
            if "smiles" in node:
                node["smiles"] = canon_func(node["smiles"])

    return pathways


def get_all_pathways(args):
    files = ["soil", "bbd", "sludge"]
    pathways = []
    canon_func = get_canon_func(args)
    for file in files:
        with open(f"data/envipath/{file}.json", encoding="utf-8") as stream:
            data = json.load(stream)
        pathways.extend(data["pathways"])
    return standardise_pathways(pathways, canon_func)


def pathways_split(args):
    pathway_file = []
    if "soil" in args.data_name:
        pathway_file = ["soil"]
    if "bbd" in args.data_name:
        pathway_file = ["bbd"]
    if "sludge" in args.data_name:
        pathway_file = ["sludge"]
    if "all" in args.data_name:
        pathway_file = ["soil", "bbd", "sludge"]
    pathways = []
    for file in pathway_file:
        with open(f"data/envipath/{file}.json", encoding="utf-8") as stream:
            data = json.load(stream)
        pathways.extend(data["pathways"])

    pathways = standardise_pathways(pathways, get_canon_func(args))

    folds = []
    for train, test in KFold(n_splits=10, shuffle=True, random_state=1).split(pathways):
        train_pathways = [pathways[i] for i in train]
        test_pathways = [pathways[i] for i in test]

        training_set = reactions_from_pathways(train_pathways)
        test_set = reactions_from_pathways(test_pathways)

        to_remove = set()
        for r in training_set:
            reactant, product = r.split(">>")
            for test_r in test_set:
                test_reactant, test_product = test_r.split(">>")
                if test_reactant == reactant or test_product == product:
                    to_remove.add(r)
                    break
        for r in to_remove:
            training_set.remove(r)
        folds.append([training_set, test_pathways, test_set])
    return folds


def sort_recall_precision(recall, precision):
    sorted_recall = sorted(recall.items(), key=lambda x: x[1])
    order = [r[0] for r in sorted_recall]
    sorted_recall = np.array([r[1] for r in sorted_recall])
    sorted_precision = np.array([precision[key] for key in order])
    area_under_curve = auc(sorted_recall, sorted_precision)
    return sorted_recall, sorted_precision, area_under_curve
