# Reproducibility Guide

This guide documents the software environment, preprocessing setup, hyperparameters, and checkpoint loading steps to reproduce the experiments in the *Journal of Cheminformatics* paper ([arXiv:2610.19640](https://arxiv.org/abs/2610.19640)).

---

## 1. Environment Setup

### Python (3.10+)
```bash
python -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### Java 22+ & `enviRule` 2.6.0 (Required only for `--preprocessor envipath`)
The published training and evaluation runs standardized SMILES using the enviPath Java preprocessor (`--preprocessor envipath`), backed by Eawag's LGPL-3.0 `envirule-2.6.0-jar-with-dependencies.jar` (compiled with JDK 22, classfile version 66).

1. Install Java 22 or newer (`java -version`).
2. Fetch the verified JAR into `envigraph/java/`:
   ```bash
   python scripts/fetch_envirule_jar.py
   ```
   *(Expected SHA-256: `2e01707f76b6b14afb57d9e2fe027d1252814bd88cd20d90853e0159dbb2fe63`.)*

If you want to run quick smoke tests or RDKit-only experiments without Java, pass `--preprocessor rdkit`.

---

## 2. Reproducing Synthetic Corpora (`envibiosynth`)

1. Place raw public seed exports under `data/raw/` (see [DATA_SOURCES.md](DATA_SOURCES.md)).
2. Clean each source into the shared provenance schema:
   ```bash
   envibiosynth clean --dataset pubchem_json --input data/raw/PubChem_compound_Pesticides.json --output data/cleaned/pesticides.csv
   envibiosynth clean --dataset pubchem_csv  --input-dir data/raw/pubchem_csvs --keep-duplicates --output data/cleaned/pubchem_expanded.csv
   envibiosynth clean --dataset susdat       --input data/raw/susdat_2025-06-03-092022.csv --output data/cleaned/susdat.csv
   envibiosynth clean --dataset dsstox       --input-dir data/raw/dsstox_shards --output data/cleaned/dsstox.csv
   ```
3. Merge seed inventories with provenance preservation (`psd` = 1,090,572 seeds; `ps` = 103,079 seeds):
   ```bash
   envibiosynth merge --preset psd \
     --pesticides data/cleaned/pesticides.csv \
     --pubchem data/cleaned/pubchem_expanded.csv \
     --susdat data/cleaned/susdat.csv \
     --dsstox data/cleaned/dsstox.csv \
     --output data/cleaned/psd_seeds.csv

   envibiosynth merge --preset ps \
     --pubchem data/cleaned/pubchem_expanded.csv \
     --susdat data/cleaned/susdat.csv \
     --output data/cleaned/ps_seeds.csv
   ```
4. Fetch EAWAG-BBD rules using your enviPath credentials (`.env`):
   ```bash
   envibiosynth fetch-rules --output data/rules.json
   ```
5. Generate depth-1 synthetic reactions (chunked & resumable):
   ```bash
   envibiosynth generate \
     --compounds data/cleaned/psd_seeds.csv \
     --rules data/rules.json \
     --output-dir output/psd_depth1 \
     --dataset-name psd_depth1 \
     --workers 8
   ```
6. Run the deterministic Phase 1A curation pipeline (isotope normalization, heavy-atom loss `<= 45`, concrete-SMILES `~`/`*` guard, exact-pair evaluation scrub, 90th-percentile rule cap):
   ```bash
   # PSD-Curated (776,851 pairs; C = 36,526 pairs/SMIRKS; 120 SMIRKS)
   envibiosynth curate \
     --input-csv output/psd_depth1/biotransformation_psd_depth1.csv \
     --dataset-name merged_xenobiotics_v1_depth1 \
     --rules-json data/rules.json \
     --output-dir output/psd_depth1/training_variants \
     --rule-system bbd_envipath \
     --source-label merged_xenobiotics_v1 \
     --stereo-policy non_isomeric \
     --isotope-policy normalize \
     --max-heavy-atom-loss 45 \
     --rule-cap 36526 \
     --fold bbd=data/envipath/bbd.json \
     --fold soil=data/envipath/soil.json \
     --fold sludge=data/envipath/sludge.json

   # PS-Curated (97,265 pairs; corpus-adaptive p90 rule cap)
   envibiosynth curate \
     --input-csv output/ps_depth1/biotransformation_ps_depth1.csv \
     --dataset-name susdat_pubchem_expanded_depth1 \
     --rules-json data/rules.json \
     --output-dir output/ps_depth1/training_variants \
     --rule-system bbd_envipath \
     --source-label susdat_pubchem_expanded \
     --stereo-policy non_isomeric \
     --isotope-policy normalize \
     --max-heavy-atom-loss 45 \
     --rule-cap-percentile 0.90 \
     --fold bbd=data/envipath/bbd.json \
     --fold soil=data/envipath/soil.json \
     --fold sludge=data/envipath/sludge.json
   ```

---

## 3. Reproducing Model Training & Evaluation (`envigraph`)

### Download Evaluation & USPTO Baseline Datasets
```bash
python -m envigraph.data.download_envipath --output-dir data/envipath
python -m envigraph.data.download_uspto --datasets uspto_50k uspto_mit uspto_stereo
```

### Reference Hyperparameters (Paper Table 2)

| Setting | `enviGraph` | `enviFormer` |
| --- | --- | --- |
| Dimension / heads / FFN | `256` / `8` / `2048` | `256` / `8` / `2048` |
| Encoder | 4-iter D-GAT-GRU + 6-layer `AttnEncoderXL` (11 graph-distance buckets) | 4-layer Transformer encoder |
| Decoder | 6-layer `TransformerDecoderXL` (`decoder_rel_pos_buckets=4`, `emb_only`) | 4-layer PyTorch `nn.TransformerDecoder` |
| Dropout / warm-up / max length | `0.3` / `4000` / `256` | `0.1` / `4000` / `256` |
| Trainable parameters | ~18.2M | ~11.7M |
| Pretraining (PSD-Curated / USPTO) | `epochs=150` (configs allow up to 200), `patience=10–20`, `lr=2–4` | `epochs=150–250`, `patience=10`, `batch=128`, `lr=2` |
| Fine-tuning (BBD / Soil / Sludge) | `10` pathway folds (split seed `1`, train seed `2`), `epochs=100`, `batch=32`, `patience=15`, `lr=2.0` | Same |
| Single-gen / Multi-gen beam widths | **5** single-gen ($\alpha=0$) / **5** multi-gen (`max_depth=7`, `max_width=50`) | **8** single-gen ($\alpha=-0.5$) / **5** multi-gen (`max_depth=7`, `max_width=50`) |

> **Beam width note (`EVAL-003`):** The shared `predict_singlegen` evaluator relies on each model's native decoding default, so single-generation evaluation decodes `5` beams for `enviGraph` (`beam_size=5`) and `8` beams for `enviFormer` (`top_k=8`). Multi-generation legacy pathway search uses `5` beams for both models.

### Running Pretraining, Fine-Tuning, and Evaluation
```bash
# Pretrain enviGraph on PSD-Curated
./scripts/pretrain.sh configs/envigraph/pretrain_synthetic.json

# Fine-tune & evaluate enviGraph across all 10 folds of BBD, Soil, or Sludge
envigraph-eval bbd --config configs/envigraph/finetune.json --weights-dataset merged_xenobiotics_v1_depth1__qc_final --gpus 1

# Pretrain and fine-tune baseline enviFormer
./scripts/pretrain.sh configs/enviformer/pretrain_synthetic.json
enviformer-eval bbd --config configs/enviformer/finetune.json --weights-dataset merged_xenobiotics_v1_depth1__qc_final --gpus 1

# Summarize PR-AUC, exact Top-1/Top-5 accuracy, and Wilcoxon + BH-FDR tests
envigraph-summarize --results-root results/ --output-dir summary/
```

---

## 4. Loading Archived Publication Checkpoints

All published checkpoints use the fixed 194-token vocabulary tracked at `data/tokenizers_stereo.json` (SHA-256 `212562bf19a9b3e8657cc2edf9cdea02cee7c007c4ca74a3e20acb7f8621e027`).

- All maintained `enviGraph` configurations in `configs/envigraph/` use `TransformerDecoderXL` with `decoder_rel_pos_buckets=4` (`decoder_rel_pos_type="emb_only"`).
- Earlier checkpoints that recorded the model name under the internal development alias `Graph2SMILESOriginal` or `enviGraphFormer` are resolved automatically by `envigraph.utils.model_identity`.

```python
import argparse
import json
import torch
from envigraph.models.envigraph import EnviGraphModel

ckpt = torch.load("path/to/checkpoint.ckpt", map_location="cpu", weights_only=False)
vocab = json.load(open("data/tokenizers_stereo.json", encoding="utf-8"))
model_cfg = dict(ckpt["hyper_parameters"]["config"])

# Build fresh local Namespace so saved remote training paths are never reused
local_args = argparse.Namespace(
    model_name="EnviGraphModel",
    preprocessor="rdkit",
    top_k=8,
    max_len=256,
    output_dir="results/local_eval",
)
model = EnviGraphModel(model_cfg, vocab=vocab, p_args=local_args)
model.load_state_dict(ckpt["state_dict"], strict=True)
model.eval()
```

---

## 5. Offline Verification Suite

Run the offline test suite (requires no network access, enviPath credentials, or Java):
```bash
pytest -v
```
