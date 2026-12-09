"""Offline tests for EnviGraphModel, EnviFormerModel, encoders, decoders, and graph features."""
from __future__ import annotations

from argparse import Namespace
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from envigraph.models import (
    BaseModel,
    EnviFormerModel,
    EnviGraphFormerModel,
    EnviGraphModel,
    G2SDataset,
    Graph2SMILESOriginal,
)
from envigraph.models.g2s_decoder import TransformerDecoderXL, generate_relative_positions
from envigraph.models.g2s_encoder import (
    AttnEncoderXL,
    DGATEncoder,
    DGATGRU,
    GraphFeatEncoder,
    MultiHeadedRelAttention,
    SALayerXL,
)
from envigraph.utils.format_data import default_tokenizer_path, load_registered_tokenizer
from envigraph.utils.graph_features import (
    ATOM_FDIM,
    BOND_FDIM,
    G2SBatch,
    collate_graph_distances,
    collate_graph_features,
    get_graph_features_from_smi,
)
from envigraph.utils.torch_extensions import beam_decode


def _mock_vocab():
    tokens = ["[nop]", "som", "eom", "C", "N", "O", "=", "(", ")", "[", "]", "H", "c", "n", "o", "1", "2", "3"]
    char_to_i = {t: i for i, t in enumerate(tokens)}
    i_to_char = {i: t for t, i in char_to_i.items()}
    return char_to_i, i_to_char


def _envigraph_config(buckets: int = 4) -> dict:
    return {
        "d_model": 32,
        "n_heads": 4,
        "n_layers": 2,
        "d_feedforward": 64,
        "dropout": 0.0,
        "smoothing": 0.0,
        "warm_up": 10,
        "lr": 1.0,
        "weight_decay": 0.0,
        "length_norm": 0.0,
        "beam_size": 3,
        "encoder_hidden_size": 32,
        "encoder_num_layers": 2,
        "encoder_attn_heads": 4,
        "attn_enc_num_layers": 2,
        "attn_enc_hidden_size": 32,
        "attn_enc_heads": 4,
        "attn_enc_filter_size": 64,
        "rel_pos_buckets": 11,
        "rel_pos_type": "emb_only",
        "compute_graph_distance": True,
        "decoder_rel_pos_buckets": buckets,
        "decoder_rel_pos_type": "emb_only",
        "batch_size": 2,
    }


def _enviformer_config() -> dict:
    return {
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 4,
        "d_feedforward": 64,
        "dropout": 0.0,
        "embed_dropout": 0.0,
        "smoothing": 0.0,
        "batch_size": 4,
        "lr": 2.0,
        "warm_up": 10,
        "weight_decay": 0.0,
        "length_norm": -0.5,
        "loss": "cross",
    }


def _args(tmp_path: Path, model_name: str = "enviGraph") -> Namespace:
    return Namespace(
        model_name=model_name,
        data_name="unit_test",
        preprocessor="rdkit",
        debug=True,
        tokenizer="regex",
        max_len=32,
        min_len=0,
        top_k=3,
        batch_size=4,
        score_all=False,
        output_dir=str(tmp_path / "run"),
    )


def _real_g2s_batch(vocab=None):
    forward, _ = vocab or _mock_vocab()
    samples = []
    for smiles in ("CCO", "c1ccccc1"):
        raw = get_graph_features_from_smi(smiles)
        assert raw is not None
        graph = (raw[0], raw[2], raw[4], raw[6], raw[8], raw[9])
        tokens = torch.tensor([forward["som"], *[forward[t] for t in smiles], forward["eom"]], dtype=torch.long)
        samples.append((graph, tokens, tokens, raw[5]))
    dataset = G2SDataset(samples, forward)
    return dataset.collate_fn([dataset[i] for i in range(len(dataset))])


class TestGraphFeatures:
    def test_feature_dimensions_invariant(self):
        assert ATOM_FDIM == [65, 10, 5, 5, 7, 5, 3, 3, 2]
        assert sum(ATOM_FDIM) == 105
        assert BOND_FDIM == 9

    def test_extract_and_collate_molecules(self):
        smiles_list = ["CCO", "C", "c1ccccc1O", "CC(=O)O"]
        gfs, lengths = [], []
        for smi in smiles_list:
            raw = get_graph_features_from_smi(smi)
            assert raw is not None
            gfs.append((raw[0], raw[2], raw[4], raw[6], raw[8], raw[9]))
            lengths.append(raw[5])
        fnode, fmess, agraph, bgraph, atom_scope, bond_scope = collate_graph_features(gfs, directed=True)
        distances = collate_graph_distances(gfs, lengths)
        assert fnode.shape == (1 + sum(lengths), 105)
        assert fmess.shape[1] == 2 + BOND_FDIM
        assert len(atom_scope) == len(smiles_list)
        assert len(bond_scope) == len(smiles_list)
        assert distances.shape == (len(smiles_list), max(lengths), max(lengths))
        assert torch.all(distances >= 0) and torch.all(distances <= 11)

    def test_invalid_smiles_returns_none(self):
        assert get_graph_features_from_smi("not_a_valid_smiles") is None


class TestEncoderAndDecoderComponents:
    def test_dgat_and_attn_encoder_xl(self):
        g2s_batch, _tgt, _src = _real_g2s_batch()
        feat_enc = GraphFeatEncoder(105, 9, h_size=32, depth=2, n_heads=4, dropout=0.0, attn_dropout=0.0)
        hatom, hmol = feat_enc(g2s_batch)
        assert hmol is None
        assert hatom.shape[1] == 32
        assert torch.allclose(hatom[0], torch.zeros(32))

        attn_enc = AttnEncoderXL(num_layers=2, d_model=32, heads=4, d_ff=64, dropout=0.0, attention_dropout=0.0)
        lengths = torch.tensor([3, 6])
        src = torch.randn(6, 2, 32)
        out = attn_enc(src, lengths, g2s_batch.distances)
        assert out.shape == (6, 2, 32)
        assert torch.isfinite(out).all()

    def test_relative_decoder_xl(self):
        rel = generate_relative_positions(6, max_rel_pos=4, device=torch.device("cpu"))
        assert rel.shape == (6, 6)
        assert rel.min().item() >= 0 and rel.max().item() <= 8

        dec = TransformerDecoderXL(num_layers=2, d_model=32, n_heads=4, d_ff=64, dropout=0.0, max_rel_pos=4)
        tgt = torch.randn(2, 6, 32)
        mem = torch.randn(2, 5, 32)
        out = dec(tgt, mem)
        assert out.shape == (2, 6, 32)
        assert torch.isfinite(out).all()

    def test_multihead_rel_attn_head_divisibility(self):
        with pytest.raises(AssertionError):
            MultiHeadedRelAttention(head_count=5, model_dim=32, dropout=0.0, rel_pos_buckets=11)


class TestEnviGraphModel:
    def test_aliases_and_inheritance(self):
        assert issubclass(EnviGraphModel, BaseModel)
        assert EnviGraphFormerModel is EnviGraphModel
        assert Graph2SMILESOriginal is EnviGraphModel
        assert EnviGraphModel.graph_batch_kind == "g2s"

    @pytest.mark.parametrize("buckets", [0, 4])
    def test_forward_xstep_beam_decode_and_smiles_inf(self, tmp_path, buckets):
        torch.manual_seed(17)
        cfg = _envigraph_config(buckets)
        vocab = _mock_vocab()
        model = EnviGraphModel(cfg, vocab=vocab, p_args=_args(tmp_path))
        model.eval()
        assert model.use_decoder_rel_pos is (buckets > 0)

        g2s_batch, tgt, src = _real_g2s_batch(vocab)
        logits = model(g2s_batch, tgt[:, :-1])
        assert logits.shape == (2, len(vocab[0]), tgt.size(1) - 1)
        assert torch.isfinite(logits).all()

        # x_step with 3-tuple and 2-tuple batches
        model.trainer = MagicMock()
        model.trainer.optimizers = [MagicMock(param_groups=[{"lr": 1e-3}])]
        model.log = MagicMock()
        loss = model.x_step((g2s_batch, tgt, src), "train")
        assert loss.dim() == 0 and torch.isfinite(loss)

        # beam_decode
        model.max_len = 10
        sorted_mols, sorted_lls, _ = beam_decode(model, g2s_batch, num_beams=3)
        assert sorted_mols.shape == (2, 3, 10)
        assert sorted_lls.shape == (2, 3)
        assert torch.isfinite(sorted_lls).all()

        # smiles_to_smiles_inf including invalid SMILES handling
        preds, probs = model.smiles_to_smiles_inf(["CCO", "BAD_SMILES"], num_beams=2)
        assert len(preds) == 2 and len(probs) == 2
        assert preds[1] == [""] and probs[1] == [float("-inf")]

    @pytest.mark.parametrize("buckets", [0, 4])
    def test_strict_checkpoint_load_and_parity(self, tmp_path, buckets):
        torch.manual_seed(99)
        cfg = _envigraph_config(buckets)
        vocab = _mock_vocab()
        orig = EnviGraphModel(cfg, vocab=vocab, p_args=_args(tmp_path, "Graph2SMILESOriginal"))
        orig.eval()
        ckpt = tmp_path / f"legacy_b{buckets}.ckpt"
        torch.save(
            {
                "state_dict": orig.state_dict(),
                "hyper_parameters": {"config": cfg, "p_args": _args(tmp_path, "Graph2SMILESOriginal")},
                "pytorch-lightning_version": pl.__version__,
                "epoch": 3,
                "global_step": 12,
            },
            ckpt,
        )
        before = hashlib.sha256(ckpt.read_bytes()).hexdigest()

        # Minimal Namespace matching REPRODUCIBILITY.md snippet
        local_args = Namespace(
            model_name="EnviGraphModel",
            preprocessor="rdkit",
            top_k=3,
            max_len=32,
            output_dir=str(tmp_path / "local_eval"),
        )
        loaded_ckpt = torch.load(ckpt, map_location="cpu", weights_only=False)
        reloaded = EnviGraphModel(dict(loaded_ckpt["hyper_parameters"]["config"]), vocab=vocab, p_args=local_args)
        reloaded.load_state_dict(loaded_ckpt["state_dict"], strict=True)
        reloaded.eval()

        g2s_batch, tgt, _ = _real_g2s_batch(vocab)
        with torch.inference_mode():
            torch.testing.assert_close(orig(g2s_batch, tgt[:, :-1]), reloaded(g2s_batch, tgt[:, :-1]), rtol=0, atol=0)
        assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == before

    def test_cross_loading_decoder_types_fails(self, tmp_path):
        m0 = EnviGraphModel(_envigraph_config(0), vocab=_mock_vocab(), p_args=_args(tmp_path))
        m4 = EnviGraphModel(_envigraph_config(4), vocab=_mock_vocab(), p_args=_args(tmp_path))
        with pytest.raises(RuntimeError, match="Missing key|Unexpected key"):
            m4.load_state_dict(m0.state_dict(), strict=True)

    def test_raw_tokenizers_stereo_dict_accepted(self, tmp_path):
        tok_path = default_tokenizer_path()
        raw_dict = json.loads(tok_path.read_text(encoding="utf-8"))
        assert len(raw_dict["regex"]) == 194
        local_args = Namespace(
            model_name="EnviGraphModel",
            preprocessor="rdkit",
            top_k=5,
            max_len=256,
            output_dir=str(tmp_path / "stereo_eval"),
        )
        model = EnviGraphModel(_envigraph_config(4), vocab=raw_dict, p_args=local_args)
        assert len(model.char_to_i) == 194
        assert model.i_to_char[model.pad_id] == "[nop]"


class TestEnviFormerModel:
    def test_forward_beam_decode_and_strict_reload(self, tmp_path):
        torch.manual_seed(42)
        vocab = load_registered_tokenizer("regex")
        cfg = _enviformer_config()
        args = _args(tmp_path, "EnviFormerModel")
        model = EnviFormerModel(cfg, vocab=vocab, p_args=args)
        model.eval()

        src = torch.tensor([[vocab[0]["C"], vocab[0]["C"], vocab[0]["O"]]], dtype=torch.long)
        trg = torch.tensor([[vocab[0]["som"], vocab[0]["C"], vocab[0]["O"], vocab[0]["eom"]]], dtype=torch.long)
        out = model(src, trg[:, :-1])
        assert out.shape == (1, len(vocab[0]), 3)
        assert torch.isfinite(out).all()

        model.max_len = 10
        mols, lls, _ = beam_decode(model, src, num_beams=3)
        assert mols.shape == (1, 3, 10)
        assert lls.shape == (1, 3)

        reloaded = EnviFormerModel(cfg, vocab=vocab, p_args=args)
        reloaded.load_state_dict(model.state_dict(), strict=True)
        reloaded.eval()
        with torch.inference_mode():
            torch.testing.assert_close(model(src, trg[:, :-1]), reloaded(src, trg[:, :-1]), rtol=0, atol=0)
