"""
Graph2SMILES directed molecular graph featurization and batch collation.

Adapted from Graph2SMILES (Tu & Coley, 2022, Journal of Chemical Information
and Modeling, 62(15), 3503-3513; https://github.com/coleygroup/Graph2SMILES).

MIT License

Copyright (c) 2021 coleygroup

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
import os
from typing import List, Tuple

import networkx as nx
import numpy as np
import torch
from rdkit import Chem, RDLogger

# Suppress RDKit warnings
RDLogger.DisableLog("rdApp.*")

# Exact atom and bond featurization constants (must remain invariant for checkpoint compatibility)
ATOM_LIST = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca", "Fe",
    "As", "Al", "I", "B", "V", "K", "Tl", "Yb", "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti",
    "Zn", "H", "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn", "Zr", "Cr", "Pt", "Hg", "Pb",
    "W", "Ru", "Nb", "Re", "Te", "Rh", "Ta", "Tc", "Ba", "Bi", "Hf", "Mo", "U", "Sm", "Os", "Ir",
    "Ce", "Gd", "Ga", "Cs", "*", "unk",
]
ATOM_DICT = {symbol: i for i, symbol in enumerate(ATOM_LIST)}

MAX_NB = 10
DEGREES = list(range(MAX_NB))
HYBRIDIZATION = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
HYBRIDIZATION_DICT = {hb: i for i, hb in enumerate(HYBRIDIZATION)}

FORMAL_CHARGE = [-1, -2, 1, 2, 0]
FC_DICT = {fc: i for i, fc in enumerate(FORMAL_CHARGE)}

VALENCE = [0, 1, 2, 3, 4, 5, 6]
VALENCE_DICT = {vl: i for i, vl in enumerate(VALENCE)}

NUM_Hs = [0, 1, 3, 4, 5]
NUM_Hs_DICT = {nH: i for i, nH in enumerate(NUM_Hs)}

CHIRAL_TAG = [
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
]
CHIRAL_TAG_DICT = {ct: i for i, ct in enumerate(CHIRAL_TAG)}

RS_TAG = ["R", "S", "None"]
RS_TAG_DICT = {rs: i for i, rs in enumerate(RS_TAG)}

BOND_TYPES = [
    None,
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

BOND_STEREO = [
    Chem.rdchem.BondStereo.STEREOE,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREONONE,
]

ATOM_FDIM = [
    len(ATOM_LIST),
    len(DEGREES),
    len(FORMAL_CHARGE),
    len(HYBRIDIZATION),
    len(VALENCE),
    len(NUM_Hs),
    len(CHIRAL_TAG),
    len(RS_TAG),
    2,
]
BOND_FDIM = 9


def get_atom_features_sparse(atom: Chem.Atom, use_rxn_class: bool = False, rxn_class: int = 0) -> List[int]:
    """Get atom features as sparse indices."""
    feature_array = []
    symbol = atom.GetSymbol()
    symbol_id = ATOM_DICT.get(symbol, ATOM_DICT["unk"])
    feature_array.append(symbol_id)

    if symbol in ["*", "unk"]:
        padding = [999999999] * len(ATOM_FDIM) if use_rxn_class else [999999999] * (len(ATOM_FDIM) - 1)
        feature_array.extend(padding)
    else:
        degree_id = atom.GetDegree()
        if degree_id not in DEGREES:
            degree_id = 9
        formal_charge_id = FC_DICT.get(atom.GetFormalCharge(), 4)
        hybridization_id = HYBRIDIZATION_DICT.get(atom.GetHybridization(), 4)
        valence_id = VALENCE_DICT.get(atom.GetTotalValence(), 6)
        num_h_id = NUM_Hs_DICT.get(atom.GetTotalNumHs(), 4)
        chiral_tag_id = CHIRAL_TAG_DICT.get(atom.GetChiralTag(), 2)

        rs_tag = atom.GetPropsAsDict().get("_CIPCode", "None")
        rs_tag_id = RS_TAG_DICT.get(rs_tag, 2)

        is_aromatic = int(atom.GetIsAromatic())
        feature_array.extend(
            [
                degree_id,
                formal_charge_id,
                hybridization_id,
                valence_id,
                num_h_id,
                chiral_tag_id,
                rs_tag_id,
                is_aromatic,
            ]
        )

        if use_rxn_class:
            feature_array.append(rxn_class)

    return feature_array


def get_bond_features(bond: Chem.Bond) -> List[int]:
    """Get bond features."""
    bt = bond.GetBondType()
    bond_features = [int(bt == bond_type) for bond_type in BOND_TYPES[1:]]
    bs = bond.GetStereo()
    bond_features.extend([int(bs == bond_stereo) for bond_stereo in BOND_STEREO])
    bond_features.extend([int(bond.GetIsConjugated()), int(bond.IsInRing())])
    return bond_features


class RxnElement:
    """RxnElement for dealing with a single molecule."""

    def __init__(self, mol: Chem.Mol, rxn_class: int = None):
        self.mol = mol
        self.rxn_class = rxn_class
        self._build_mol()
        self._build_graph()

    def _build_mol(self):
        """Builds the molecule attributes."""
        self.num_atoms = self.mol.GetNumAtoms()
        self.num_bonds = self.mol.GetNumBonds()

    def _build_graph(self):
        """Builds the graph attributes."""
        self.G_dir = nx.DiGraph(Chem.rdmolops.GetAdjacencyMatrix(self.mol))

        for atom in self.mol.GetAtoms():
            self.G_dir.nodes[atom.GetIdx()]["label"] = atom.GetSymbol()

        for bond in self.mol.GetBonds():
            a1 = bond.GetBeginAtom().GetIdx()
            a2 = bond.GetEndAtom().GetIdx()
            bond_type = bond.GetBondType()
            try:
                btype = BOND_TYPES.index(bond_type)
            except ValueError:
                btype = 1  # Default to SINGLE bond
            self.G_dir[a1][a2]["label"] = btype
            self.G_dir[a2][a1]["label"] = btype

        self.atom_scope = [(0, self.num_atoms)]
        self.bond_scope = [(0, self.num_bonds)]


def get_graph_from_smiles(smi: str):
    """Get directed graph from SMILES."""
    mol = Chem.MolFromSmiles(smi)
    return RxnElement(mol=mol) if mol else None


def get_graph_features_from_smi(smi: str, use_rxn_class: bool = False):
    """Extract graph features from SMILES string."""
    atom_features = []
    bond_features = []
    edge_dict = {}

    if not smi.strip():
        smi = "CC"  # hardcode to ignore

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None

    graph = RxnElement(mol=mol)
    G = nx.convert_node_labels_to_integers(graph.G_dir, first_label=0)

    # Node iteration to get sparse atom features
    for v, _attr in G.nodes(data="label"):
        atom_feat = get_atom_features_sparse(
            mol.GetAtomWithIdx(v),
            use_rxn_class=use_rxn_class,
            rxn_class=0,
        )
        atom_features.append(atom_feat)

    a_graphs = [[] for _ in range(len(atom_features))]

    # Edge iteration to get bond features
    for u, v, _attr in G.edges(data="label"):
        bond_feat = get_bond_features(mol.GetBondBetweenAtoms(u, v))
        bond_feat = [u, v] + bond_feat
        bond_features.append(bond_feat)

        eid = len(edge_dict)
        edge_dict[(u, v)] = eid
        a_graphs[v].append(eid)

    b_graphs = [[] for _ in range(len(bond_features))]

    # Second edge iteration to get neighboring edges
    for bond_feat in bond_features:
        u, v = bond_feat[:2]
        eid = edge_dict[(u, v)]

        for w in G.predecessors(u):
            if w != v:
                b_graphs[eid].append(edge_dict[(w, u)])

    # Padding
    for a_graph in a_graphs:
        while len(a_graph) < 11:
            a_graph.append(int(1e9))

    for b_graph in b_graphs:
        while len(b_graph) < 11:
            b_graph.append(int(1e9))

    a_scopes = np.array(graph.atom_scope, dtype=np.int32)
    a_scopes_lens = a_scopes.shape[0]
    b_scopes = np.array(graph.bond_scope, dtype=np.int32)
    b_scopes_lens = b_scopes.shape[0]
    a_features = np.array(atom_features, dtype=np.int32)
    a_features_lens = a_features.shape[0]
    if bond_features:
        b_features = np.array(bond_features, dtype=np.int32)
    else:
        b_features = np.empty((0, 2 + BOND_FDIM), dtype=np.int32)
    b_features_lens = b_features.shape[0]
    a_graphs = np.array(a_graphs, dtype=np.int32)
    if b_graphs:
        b_graphs = np.array(b_graphs, dtype=np.int32)
    else:
        b_graphs = np.empty((0, 11), dtype=np.int32)

    return (
        a_scopes,
        a_scopes_lens,
        b_scopes,
        b_scopes_lens,
        a_features,
        a_features_lens,
        b_features,
        b_features_lens,
        a_graphs,
        b_graphs,
    )


def _encode_g2s_reaction(reaction: str, tokenizer: dict, args, idx: int):
    """Encode a single reaction for EnviGraphModel."""
    from envigraph.utils.format_data import encode_mol, remove_mapping

    parts = reaction.split(">>")
    if len(parts) != 2:
        return None, None, None, idx

    reactant = remove_mapping(parts[0])
    product = remove_mapping(parts[1])

    graph_features = get_graph_features_from_smi(reactant)
    if graph_features is None:
        return None, None, None, idx

    src_tokens = encode_mol(reactant, tokenizer, args, enclose=True)
    tgt_tokens = encode_mol(product, tokenizer, args, enclose=True)

    if src_tokens is None or tgt_tokens is None:
        return None, None, None, idx

    (
        a_scope,
        _a_scope_len,
        b_scope,
        _b_scope_len,
        a_features,
        _a_features_len,
        b_features,
        _b_features_len,
        a_graph,
        b_graph,
    ) = graph_features

    graph_tuple = (a_scope, b_scope, a_features, b_features, a_graph, b_graph)
    return graph_tuple, src_tokens, tgt_tokens, idx


def encode_g2s_reactions(data: list, tokenizer: dict, args, cache_path: str = None) -> list:
    """Encode reactions into directed graph features and token sequences with optional caching."""
    from joblib import Parallel, delayed
    from tqdm import tqdm

    from envigraph.utils.format_data import get_workers

    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached G2S data from {cache_path}")
        return torch.load(cache_path, weights_only=False)

    n_jobs = get_workers(getattr(args, "debug", False))

    print(f"Encoding {len(data)} G2S reactions...")
    parallel_out = Parallel(n_jobs=n_jobs)(
        delayed(_encode_g2s_reaction)(reaction, tokenizer, args, i)
        for i, reaction in enumerate(tqdm(data, desc="Encoding G2S reactions"))
    )

    results = [None] * len(data)
    failed_encoding = 0
    max_len = 0

    for graph_features, src_tokens, tgt_tokens, idx in parallel_out:
        if graph_features is not None and src_tokens is not None and tgt_tokens is not None:
            a_scope = graph_features[0]
            a_length = a_scope[-1][0] + a_scope[-1][1] - a_scope[0][0] if len(a_scope) > 0 else 0
            results[idx] = (graph_features, src_tokens, tgt_tokens, a_length)
            max_len = max(max_len, len(tgt_tokens))
        else:
            failed_encoding += 1

    results = [r for r in results if r is not None]

    print(f"Failed to encode {failed_encoding} reactions")
    print(f"Longest target sequence is {max_len} tokens")
    print(f"Successfully encoded {len(results)} reactions")

    if cache_path:
        print(f"Saving cached G2S data to {cache_path}")
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(results, cache_path)

    return results


def collate_graph_features(
    graph_features: List[Tuple], directed: bool = True, use_rxn_class: bool = False
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[np.ndarray], List[np.ndarray]]:
    """Collate multiple graph features into batched tensors."""
    if directed:
        padded_features = get_atom_features_sparse(
            Chem.Atom("*"), use_rxn_class=use_rxn_class, rxn_class=0
        )
        fnode = [np.array(padded_features)]
        fmess = [np.zeros(shape=[1, 2 + BOND_FDIM], dtype=np.int32)]
        agraph = [np.zeros(shape=[1, 11], dtype=np.int32)]
        bgraph = [np.zeros(shape=[1, 11], dtype=np.int32)]

        n_unique_bonds = 1
        edge_offset = 1

        atom_scope, bond_scope = [], []

        for _bid, graph_feature in enumerate(graph_features):
            a_scope, b_scope, atom_features, bond_features, a_graph, b_graph = graph_feature

            a_scope = a_scope.copy()
            b_scope = b_scope.copy()
            atom_features = atom_features.copy()
            bond_features = bond_features.copy()
            a_graph = a_graph.copy()
            b_graph = b_graph.copy()

            atom_offset = len(fnode)
            bond_offset = n_unique_bonds
            n_unique_bonds += int(bond_features.shape[0] / 2)

            a_scope[:, 0] += atom_offset
            b_scope[:, 0] += bond_offset
            atom_scope.append(a_scope)
            bond_scope.append(b_scope)

            fnode.extend(atom_features)
            bond_features[:, :2] += atom_offset
            fmess.append(bond_features)

            a_graph += edge_offset
            a_graph[a_graph >= 999999999] = 0
            agraph.append(a_graph)

            b_graph += edge_offset
            b_graph[b_graph >= 999999999] = 0
            bgraph.append(b_graph)

            edge_offset += bond_features.shape[0]

        # Densification
        fnode = np.stack(fnode, axis=0)
        fnode_one_hot = np.zeros([fnode.shape[0], sum(ATOM_FDIM)], dtype=np.float32)

        for i in range(len(ATOM_FDIM) - 1):
            fnode[:, i + 1 :] += ATOM_FDIM[i]

        for i, feat in enumerate(fnode):
            fnode_one_hot[i, feat[feat < sum(ATOM_FDIM)]] = 1

        fnode = torch.as_tensor(fnode_one_hot, dtype=torch.float)
        fmess = torch.as_tensor(np.concatenate(fmess, axis=0), dtype=torch.float)

        agraph = np.concatenate(agraph, axis=0)
        column_idx = np.argwhere(np.all(agraph[..., :] == 0, axis=0))
        agraph = agraph[:, : column_idx[0, 0] + 1]

        bgraph = np.concatenate(bgraph, axis=0)
        column_idx = np.argwhere(np.all(bgraph[..., :] == 0, axis=0))
        bgraph = bgraph[:, : column_idx[0, 0] + 1]

        agraph = torch.as_tensor(agraph, dtype=torch.long)
        bgraph = torch.as_tensor(bgraph, dtype=torch.long)
    else:
        raise NotImplementedError

    return fnode, fmess, agraph, bgraph, atom_scope, bond_scope


def collate_graph_distances(
    graph_features: List[Tuple], a_lengths: List[int], max_distance: int = 15
) -> torch.Tensor:
    """Compute shortest-path distance matrices for graphs."""
    max_len = max(a_lengths)
    distances = []

    for _bid, (graph_feature, a_length) in enumerate(zip(graph_features, a_lengths)):
        _, _, _, bond_features, _, _ = graph_feature
        bond_features = bond_features.copy()

        adjacency = np.zeros((a_length, a_length), dtype=np.int32)
        for bond_feature in bond_features:
            u, v = bond_feature[:2]
            adjacency[u, v] = 1

        distance = adjacency.copy()
        shortest_paths = adjacency.copy()
        path_length = 2
        stop_counter = 0
        non_zeros = 0

        while 0 in distance:
            shortest_paths = np.matmul(shortest_paths, adjacency)
            shortest_paths = path_length * (shortest_paths > 0)
            new_distance = distance + (distance == 0) * shortest_paths

            if np.count_nonzero(new_distance) <= non_zeros:
                stop_counter += 1
            else:
                non_zeros = np.count_nonzero(new_distance)
                stop_counter = 0

            if stop_counter == 3:
                break

            distance = new_distance
            path_length += 1

        # Bucket
        distance[(distance > 8) & (distance < 15)] = 8
        distance[distance >= 15] = 9
        distance[distance == 0] = 10

        # Reset diagonal
        np.fill_diagonal(distance, 0)

        # Padding
        padded_distance = np.ones((max_len, max_len), dtype=np.int32) * 11
        padded_distance[:a_length, :a_length] = distance

        distances.append(padded_distance)

    distances = np.stack(distances)
    return torch.as_tensor(distances, dtype=torch.long)


class G2SBatch:
    """Batch container for directed Graph2SMILES data."""

    def __init__(
        self,
        fnode: torch.Tensor,
        fmess: torch.Tensor,
        agraph: torch.Tensor,
        bgraph: torch.Tensor,
        atom_scope: List,
        bond_scope: List,
        tgt_token_ids: torch.Tensor,
        tgt_lengths: torch.Tensor,
        distances: torch.Tensor = None,
    ):
        self.fnode = fnode
        self.fmess = fmess
        self.agraph = agraph
        self.bgraph = bgraph
        self.atom_scope = atom_scope
        self.bond_scope = bond_scope
        self.tgt_token_ids = tgt_token_ids
        self.tgt_lengths = tgt_lengths
        self.distances = distances
        self.size = len(tgt_lengths)

    def to(self, device):
        self.fnode = self.fnode.to(device)
        self.fmess = self.fmess.to(device)
        self.agraph = self.agraph.to(device)
        self.bgraph = self.bgraph.to(device)
        self.tgt_token_ids = self.tgt_token_ids.to(device)
        self.tgt_lengths = self.tgt_lengths.to(device)
        if self.distances is not None:
            self.distances = self.distances.to(device)

    def pin_memory(self):
        self.fnode = self.fnode.pin_memory()
        self.fmess = self.fmess.pin_memory()
        self.agraph = self.agraph.pin_memory()
        self.bgraph = self.bgraph.pin_memory()
        self.tgt_token_ids = self.tgt_token_ids.pin_memory()
        self.tgt_lengths = self.tgt_lengths.pin_memory()
        if self.distances is not None:
            self.distances = self.distances.pin_memory()
        return self
