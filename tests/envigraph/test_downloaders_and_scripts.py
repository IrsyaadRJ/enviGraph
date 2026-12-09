"""Offline tests for downloaders, parse_config, canonical configs, JAR fetcher, cleanup, and summarize_results."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from envigraph.data import download_envipath as downloader
from envigraph.data.download_uspto import DEFAULT_CONFIG_PATH, load_config, normalize_reaction_smiles
from envigraph.scripts.summarize_results import (
    benjamini_hochberg,
    compute_topk_exact,
    compute_trapezoidal_pr_auc,
    paired_wilcoxon,
    summarize_results,
)
from envigraph.utils.cleanup import start_java_gateway, stop_java_gateway

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(script_name: str):
    path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def envipath_service(monkeypatch):
    calls = SimpleNamespace(hosts=[], packages=[], failure_url=None, failure=None)

    class Record:
        def __init__(self, kind):
            self.kind = kind

        def get_json(self):
            return {"kind": self.kind}

    class Rule(Record):
        pass

    class Package:
        def __init__(self, requester, id):
            calls.packages.append(id)
            self.id = id

        def get_compounds(self):
            if self.id == calls.failure_url:
                raise calls.failure
            return [Record("compound")]

        def get_reactions(self):
            return [Record("reaction")]

        def get_rules(self):
            return [Rule("simple rule"), Record("composite rule")]

        def get_pathways(self):
            return [Record("pathway")]

    def client(host):
        calls.hosts.append(host)
        return SimpleNamespace(requester=object())

    monkeypatch.setattr(downloader, "enviPath", client)
    monkeypatch.setattr(downloader, "Package", Package)
    monkeypatch.setattr(downloader, "SimpleRule", Rule)
    monkeypatch.setattr(downloader, "tqdm", lambda values, **kwargs: values)
    return calls


class TestEnviPathDownloader:
    @pytest.mark.parametrize(
        "target, expected",
        [
            ("soil", {"soil"}),
            ("bbd", {"bbd"}),
            ("sludge", {"sludge"}),
            ("soil_add_bbd", {"soil", "bbd"}),
            ("leave_soil", {"soil", "bbd", "sludge"}),
            ("all", {"soil", "bbd", "sludge"}),
            (None, {"soil", "bbd", "sludge"}),
        ],
    )
    def test_selective_package_download(self, tmp_path, monkeypatch, envipath_service, target, expected):
        monkeypatch.chdir(tmp_path)
        downloader.check_envipath_data(target)
        actual = {p.stem for p in (tmp_path / "data/envipath").glob("*.json")}
        assert actual == expected
        assert (downloader.SOIL_RULE_PACKAGE in envipath_service.packages) == ("soil" in expected)

    def test_cached_target_skips_network(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        cache_dir = tmp_path / "data/envipath"
        cache_dir.mkdir(parents=True)
        (cache_dir / "soil.json").write_text('{"cached": true}', encoding="utf-8")
        monkeypatch.setattr(downloader, "download_envipath", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
        downloader.check_envipath_data("soil")

    def test_unknown_target_rejected(self, tmp_path, monkeypatch, envipath_service):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match="Unsupported enviPath target"):
            downloader.check_envipath_data("unknown")
        assert not envipath_service.hosts

    def test_failed_download_preserves_existing_cache(self, tmp_path, envipath_service):
        existing = tmp_path / "bbd.json"
        existing.write_text('{"old": 1}', encoding="utf-8")
        envipath_service.failure_url = downloader.ENVIPATH_PACKAGES["bbd"]
        envipath_service.failure = ValueError("network error")
        with pytest.raises(RuntimeError, match="'bbd'"):
            downloader.download_envipath(tmp_path, force_download=True, packages="bbd")
        assert existing.read_text(encoding="utf-8") == '{"old": 1}'


class TestUSPTODownloaderAndConfigs:
    def test_uspto_yaml_and_separator_normalization(self):
        cfg = load_config(DEFAULT_CONFIG_PATH)
        assert set(cfg["datasets"]) == {"uspto_50k", "uspto_mit", "uspto_stereo"}
        assert normalize_reaction_smiles("CC>O>>CCO") == "CC.O>>CCO"
        assert normalize_reaction_smiles("CC>O>CCO") == "CC.O>>CCO"
        assert normalize_reaction_smiles("CC>>CCO") == "CC>>CCO"

    def test_canonical_configs_invariants(self):
        envigraph_dir = REPO_ROOT / "configs" / "envigraph"
        enviformer_dir = REPO_ROOT / "configs" / "enviformer"
        expected_files = {
            "model.json",
            "pretrain_synthetic.json",
            "pretrain_uspto_50k.json",
            "pretrain_uspto_mit.json",
            "pretrain_uspto_stereo.json",
            "finetune.json",
        }
        assert {p.name for p in envigraph_dir.glob("*.json")} == expected_files
        assert {p.name for p in enviformer_dir.glob("*.json")} == expected_files

        for path in envigraph_dir.glob("*.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            assert data["decoder_rel_pos_buckets"] == 4, path.name
            assert data["decoder_rel_pos_type"] == "emb_only", path.name

    def test_parse_config_routing_and_args(self):
        pc = _load_script_module("parse_config.py")
        g_cfg = REPO_ROOT / "configs" / "envigraph" / "pretrain_synthetic.json"
        f_cfg = REPO_ROOT / "configs" / "enviformer" / "finetune.json"
        assert pc.get_route_model_name(g_cfg) == "enviGraph"
        assert pc.get_route_model_name(f_cfg) == "EnviFormerModel"
        assert pc.get_target_module("enviGraph", "pretraining") == "envigraph.scripts.pretrain_envigraph"
        assert pc.get_target_module("Graph2SMILESOriginal", "experiment") == "envigraph.scripts.experiments_envigraph"
        assert pc.get_target_module("EnviFormerModel", "experiment") == "envigraph.scripts.experiments_enviformer"

        pretrain_argv = pc.parse_config(g_cfg, "pretraining", return_args=True)
        assert "--model_name" in pretrain_argv and "--decoder-rel-pos-buckets" in pretrain_argv
        finetune_argv = pc.parse_config(f_cfg, "experiment", return_args=True)
        assert finetune_argv[0] == "bbd"
        assert "--model-name" in finetune_argv


class TestFetchJarAndCleanup:
    def test_fetch_envirule_jar_local_and_sha_check(self, tmp_path):
        fetcher = _load_script_module("fetch_envirule_jar.py")
        src = tmp_path / "fake.jar"
        payload = b"dummy jar bytes for verification"
        src.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()

        dest = tmp_path / "out" / "envirule.jar"
        saved = fetcher.fetch_envirule_jar(dest, local_path=src, expected_sha256=digest)
        assert saved == dest and dest.read_bytes() == payload
        # Second call verifies existing file without rewriting
        assert fetcher.fetch_envirule_jar(dest, local_path=src, expected_sha256=digest) == dest

        with pytest.raises(ValueError, match="SHA-256 verification failed"):
            fetcher.fetch_envirule_jar(tmp_path / "bad.jar", local_path=src, expected_sha256="0" * 64)

    def test_cleanup_missing_jar_and_none_stop(self, tmp_path):
        stop_java_gateway(None)
        with pytest.raises(FileNotFoundError, match="enviRule JAR not found"):
            start_java_gateway(tmp_path / "missing.jar", timeout=0.5)


class TestSummarizeResults:
    def test_pr_auc_and_topk_exact(self):
        rec = {
            "recall": {"-2.0": 1.0, "-1.0": 0.5, "0.0": 0.0},
            "precision": {"-2.0": 0.5, "-1.0": 1.0, "0.0": 1.0},
            "predictions": {
                "CCO": {
                    "actual": ["CC=O.O"],
                    "predict": ["wrong", "", "O.CC=O"],
                    "scores": [-2.0, -0.1, -0.5],
                },
                "CCC": {
                    "actual": ["CCCO"],
                    "predict": ["CCCO", "CC(O)C"],
                    "scores": [-0.2, -0.9],
                },
            },
        }
        # Sorted by recall: (0.0, 1.0) -> (0.5, 1.0) -> (1.0, 0.5) => 0.5*1.0 + 0.5*0.75 = 0.875
        assert compute_trapezoidal_pr_auc(rec) == pytest.approx(0.875)
        # CCO sorted by score: ["", "O.CC=O", "wrong"] -> blank stripped -> ["O.CC=O", "wrong"] -> Top-1 hit!
        # CCC sorted by score: ["CCCO", "CC(O)C"] -> Top-1 hit!
        topk = compute_topk_exact(rec)
        assert topk == {"top_1_acc": 1.0, "top_3_acc": 1.0, "top_5_acc": 1.0}

    def test_wilcoxon_and_bh_fdr_and_end_to_end_summary(self, tmp_path):
        a = [0.20, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29]
        b = [x - 0.05 for x in a]
        stat, p_val = paired_wilcoxon(a, b)
        assert stat == 0.0
        assert p_val == pytest.approx(2.0 / (2**10))  # exact two-sided Wilcoxon on n=10: 0.001953125

        qs = benjamini_hochberg([0.001953125, 0.05, 0.5])
        assert qs[0] == pytest.approx(0.001953125 * 3)
        assert qs[0] <= qs[1] <= qs[2] <= 1.0

        # End-to-end directory scan with enviGraph vs enviFormer across 3 folds
        for model_dir, offset in (("enviGraphFormer", 0.1), ("EnviFormerModel", 0.0)):
            run_dir = (
                tmp_path
                / "results"
                / model_dir
                / "phase2"
                / "pretrain__merged_xenobiotics_v1_depth1__qc_final"
                / "finetune_eval"
                / "bbd_envipath"
            )
            run_dir.mkdir(parents=True)
            folds_payload = {}
            for fid in range(3):
                r_hi = 0.4 + 0.05 * fid + offset
                folds_payload[str(fid)] = {
                    "recall": {"-2.0": r_hi, "0.0": 0.0},
                    "precision": {"-2.0": 0.8, "0.0": 1.0},
                    "predictions": {"CCO": {"actual": ["CC=O"], "predict": ["CC=O"], "scores": [-0.1]}},
                }
            (run_dir / "test_output_single.json").write_text(json.dumps(folds_payload), encoding="utf-8")

        out_dir = tmp_path / "summary"
        res = summarize_results(tmp_path / "results", out_dir)
        assert len(res["fold_metrics"]) == 2 * 3 * 4  # 2 models x 3 folds x (pr_auc, top_1, top_3, top_5)
        assert (out_dir / "fold_metrics.csv").is_file()
        assert (out_dir / "summary.csv").is_file()
        assert (out_dir / "paired_comparisons.csv").is_file()
        assert any(c["family"] == "architecture" and c["metric"] == "pr_auc" for c in res["paired_comparisons"])
