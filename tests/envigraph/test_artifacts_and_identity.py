"""Offline tests for model_identity, artifacts, checkpoint pins, and pretraining_eval."""
from __future__ import annotations

import argparse
from argparse import Namespace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from envigraph.scripts import pretrain_enviformer as sequence_script
from envigraph.scripts import pretrain_envigraph as graph_script
from envigraph.utils import pretraining_eval as heldout
from envigraph.utils.artifacts import (
    assert_checkpoint_replaceable,
    checkpoint_is_pinned,
    file_digest,
    fold_result_dir,
    guard_output_dir,
    is_initialization_snapshot,
    pin_checkpoint,
    resolve_bundle,
    resolve_run_dir,
    result_dir,
    validated_checkpoint_config,
    write_run_identity,
)
from envigraph.utils.format_data import get_dataset
from envigraph.utils.model_identity import (
    ENVIFORMER_MODEL,
    ENVIGRAPH_MODEL,
    canonical_model_name,
    is_enviformer_model,
    is_envigraph_model,
    model_experiment_prefixes,
    model_storage_names,
)


def _make_bundle(root: Path, name: str = "Graph2SMILESOriginal", *, fold=None, sibling: bool = False, buckets: int = 0):
    base = root / name / "soil_rdkit"
    base.mkdir(parents=True, exist_ok=True)
    config = {
        "d_model": 8,
        "n_heads": 2,
        "n_layers": 1,
        "d_feedforward": 16,
        "decoder_rel_pos_buckets": buckets,
        "lr": 4.0,
    }
    (base / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (base / "tokens.json").write_text(
        json.dumps([{"[nop]": 0, "som": 1, "eom": 2}, {"0": "[nop]", "1": "som", "2": "eom"}]),
        encoding="utf-8",
    )
    checkpoint_dir = (
        base / "checkpoints"
        if fold is None
        else (base.with_name(base.name + f"_fold_{fold}") if sibling else base / f"fold_{fold}") / "checkpoints"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / "best-epoch=010-step=000100.ckpt"
    torch.save(
        {
            "state_dict": {"embedding.weight": torch.zeros(3, 8)},
            "hyper_parameters": {
                "config": config,
                "p_args": argparse.Namespace(model_name=name, data_name="soil", preprocessor="rdkit"),
            },
        },
        checkpoint,
    )
    split = base / ("split.json" if fold is None else f"fold_{fold}_splits.json")
    split.write_text(json.dumps({"train": ["CC>>C"], "val": ["CCC>>CC"], "test": ["CN>>N"]}), encoding="utf-8")
    return base, checkpoint


class TestModelIdentity:
    @pytest.mark.parametrize(
        "alias",
        ["enviGraph", "EnviGraphModel", "enviGraphFormer", "EnviGraphFormerModel", "Graph2SMILESOriginal"],
    )
    def test_envigraph_aliases(self, alias):
        assert canonical_model_name(alias) == ENVIGRAPH_MODEL
        assert is_envigraph_model(alias)
        assert not is_enviformer_model(alias)

    @pytest.mark.parametrize("alias", ["EnviFormerModel", "enviFormer", "EnviFormer"])
    def test_enviformer_aliases(self, alias):
        assert canonical_model_name(alias) == ENVIFORMER_MODEL
        assert is_enviformer_model(alias)
        assert not is_envigraph_model(alias)

    def test_storage_names_and_prefixes(self):
        assert model_storage_names("Graph2SMILESOriginal")[0] == "Graph2SMILESOriginal"
        assert model_storage_names("enviGraphFormer")[0] == "enviGraphFormer"
        assert model_storage_names("EnviGraphModel")[0] == "enviGraph"
        assert model_experiment_prefixes("EnviFormerModel") == ("enviformer",)
        assert "moe_enviformer" not in model_experiment_prefixes("MoEEnviFormerModel")


class TestArtifactsAndGuards:
    @pytest.mark.parametrize("name", ["Graph2SMILESOriginal", "enviGraphFormer", "enviGraph"])
    @pytest.mark.parametrize("buckets", [0, 4])
    def test_resolve_bundle_across_all_historical_names(self, tmp_path, name, buckets):
        base, checkpoint = _make_bundle(tmp_path, name, buckets=buckets)
        bundle = resolve_bundle("enviGraph", "soil", "rdkit", results_root=tmp_path, require_splits=True)
        assert bundle.run_dir == base.resolve()
        assert bundle.checkpoint_path == checkpoint.resolve()
        assert bundle.config["decoder_rel_pos_buckets"] == buckets
        assert bundle.source_model_name == name

    def test_dual_namespace_requires_explicit_selection(self, tmp_path):
        old, ckpt = _make_bundle(tmp_path, "Graph2SMILESOriginal")
        _make_bundle(tmp_path, "enviGraph")
        with pytest.raises(ValueError, match="Ambiguous"):
            resolve_bundle("enviGraph", "soil", "rdkit", results_root=tmp_path)
        assert resolve_bundle("enviGraph", "soil", "rdkit", source_path=old).checkpoint_path == ckpt

    @pytest.mark.parametrize("sibling", [False, True])
    def test_nested_and_sibling_fold_layouts(self, tmp_path, sibling):
        base, ckpt = _make_bundle(tmp_path, fold=2, sibling=sibling)
        bundle = resolve_bundle("enviGraph", "soil", "rdkit", results_root=tmp_path, fold=2, require_splits=True)
        assert bundle.run_dir == base.resolve()
        assert bundle.checkpoint_path == ckpt.resolve()

    def test_architecture_conflict_and_tokenizer_mismatch_rejected(self, tmp_path):
        base, _ = _make_bundle(tmp_path, buckets=0)
        cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
        cfg["decoder_rel_pos_buckets"] = 4
        (base / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="decoder_rel_pos_buckets"):
            resolve_bundle("enviGraph", "soil", "rdkit", results_root=tmp_path)

        base2, _ = _make_bundle(tmp_path / "tok", buckets=4)
        (base2 / "tokens.json").write_text(json.dumps([{"[nop]": 0}, {"0": "[nop]"}]), encoding="utf-8")
        with pytest.raises(ValueError, match="Tokenizer size"):
            resolve_bundle("enviGraph", "soil", "rdkit", results_root=tmp_path / "tok")

    def test_output_guard_and_run_identity_digests(self, tmp_path):
        base, _ = _make_bundle(tmp_path, "enviGraph")
        source = resolve_bundle("enviGraph", "soil", "rdkit", results_root=tmp_path)
        args = Namespace(model_name="enviGraph", data_name="soil", preprocessor="rdkit", output_dir=str(base))
        with pytest.raises(ValueError, match="overwrite its source"):
            guard_output_dir(args, source, operation="finetune")
        with pytest.raises(FileExistsError, match="already contains"):
            guard_output_dir(args, operation="pretrain")
        assert guard_output_dir(args, source, operation="resume") == base
        assert fold_result_dir(args, 3).name == "soil_rdkit_fold_3"

        manifest = write_run_identity(args, operation="pretrain", config=source.config)
        assert manifest["canonical_model_name"] == "enviGraph"
        assert "tokens.json" in manifest["artifact_digests"]
        (base / "tokens.json").write_text(
            json.dumps([{"[nop]": 0, "som": 1, "N": 2}, {"0": "[nop]", "1": "som", "2": "N"}]),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="digest mismatch"):
            resolve_bundle("enviGraph", "soil", "rdkit", results_root=tmp_path)

    def test_checkpoint_pins_and_init_snapshots(self, tmp_path):
        snap = tmp_path / f"source-{'a' * 64}.ckpt"
        normal = tmp_path / "best-epoch=001.ckpt"
        normal.write_bytes(b"weights")
        assert is_initialization_snapshot(snap)
        assert not is_initialization_snapshot(normal)
        assert not checkpoint_is_pinned(normal)
        pin_checkpoint(normal, "b" * 64, "c" * 64)
        assert checkpoint_is_pinned(normal)
        with pytest.raises(ValueError, match="cannot be overwritten"):
            assert_checkpoint_replaceable(normal)

    def test_saved_tokenizer_override_without_registry(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        out = tmp_path / "hist"
        out.mkdir()
        (out / "raw_data_cache.json").write_text('["CC>>C"]', encoding="utf-8")
        saved = ({"[nop]": 0, "som": 1, "eom": 2}, {0: "[nop]", 1: "som", 2: "eom"})
        args = Namespace(
            model_name="enviGraph",
            data_name="soil",
            preprocessor="rdkit",
            output_dir=str(out),
            tokenizer="custom",
            debug=False,
        )
        data, tokens = get_dataset(args, tokenizer_override=saved)
        assert data == ["CC>>C"] and tokens is saved


class TestPretrainingEvaluation:
    @pytest.mark.parametrize("model_name", ["EnviFormerModel", "enviGraph", "Graph2SMILESOriginal"])
    def test_heldout_evaluation_without_fitting(self, tmp_path, monkeypatch, model_name):
        root = tmp_path / "src"
        root.mkdir()
        config = {
            "d_model": 8,
            "n_heads": 2,
            "n_layers": 1,
            "d_feedforward": 16,
            "lr": 2.0,
            "batch_size": 128,
            "dropout": 0.0,
            "embed_dropout": 0.0,
            "smoothing": 0.0,
        }
        tokens = [{"[nop]": 0, "C": 1}, {"0": "[nop]", "1": "C"}]
        split = {"train": ["CC>>CCC"], "val": ["CCC>>CCCC"], "test": ["C>>CC", "CC>>C"]}
        for name, val in (("config.json", config), ("tokens.json", tokens), ("split.json", split)):
            (root / name).write_text(json.dumps(val), encoding="utf-8")
        (root / "checkpoints").mkdir()
        best = root / "checkpoints" / "best-epoch=001-step=000020.ckpt"
        torch.save(
            {
                "state_dict": {"embedding.weight": torch.ones(2, 8)},
                "epoch": 1,
                "global_step": 20,
                "hyper_parameters": {
                    "config": config,
                    "p_args": Namespace(
                        model_name=model_name,
                        data_name="uspto_50k",
                        preprocessor="rdkit",
                        max_len=24,
                        min_len=0,
                        tokenizer="regex",
                    ),
                },
            },
            best,
        )
        args = Namespace(
            model_name=model_name,
            data_name="uspto_50k",
            preprocessor="rdkit",
            source_run_dir=str(root),
            output_dir=str(root),
            checkpoint="",
            resume_from="",
            test_only=True,
            train_only=False,
            resume=False,
            initialize_from="",
            max_len=256,
            min_len=0,
            tokenizer="regex",
            batch_size=4,
            top_k=5,
            debug=False,
            gpus=1,
            batch_type="samples",
            score_all=False,
            test_mapping=False,
        )

        class _MockModel:
            def __init__(self, config, vocab, p_args):
                self.config = config

            def load_state_dict(self, state, strict):
                assert strict

        def _fake_test(model, loader):
            (root / "test_output.json").write_text('{"accuracy": {"top_1": 1.0}}', encoding="utf-8")
            (root / "precision_recall_1.png").write_bytes(b"png")

        trainer = SimpleNamespace(
            test=Mock(side_effect=_fake_test),
            fit=Mock(side_effect=AssertionError("must not fit")),
            current_epoch=0,
            global_step=0,
        )
        monkeypatch.setattr(heldout, "build_heldout_loader", lambda *a, **k: (["batch"], 2))
        monkeypatch.setattr(heldout, "build_heldout_trainer", lambda a: trainer)

        if model_name == "EnviFormerModel":
            monkeypatch.setattr(sequence_script, "EnviFormerModel", _MockModel)
            record = sequence_script.main(args)
        else:
            monkeypatch.setattr(graph_script, "EnviGraphModel", _MockModel)
            record = graph_script.main(args)

        assert record["status"] == "complete"
        assert record["checkpoint_sha256"] == file_digest(best)
        assert trainer.fit.call_count == 0
        assert trainer.test.call_count == 1
