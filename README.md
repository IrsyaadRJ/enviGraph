# enviGraph & enviBioSynth

**Synthetic reaction data from transformation rules for graph-to-sequence pretraining in biodegradation pathway prediction**

[![Project Page](https://img.shields.io/badge/Project%20Page-GitHub%20Pages-0f766e?style=flat-square)](https://irsyaadrj.github.io/enviGraph/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IrsyaadRJ/enviGraph/blob/main/notebooks/envigraph_quickstart_demo.ipynb)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPLv3-blue?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square)](pyproject.toml)
[![arXiv](https://img.shields.io/badge/arXiv-2610.19640-b31b1b?style=flat-square)](https://arxiv.org/abs/2610.19640)
[![Zenodo](https://img.shields.io/badge/Zenodo-Seeds%20%26%20Checkpoints%20(Coming%20Soon)-1682d4?style=flat-square)](DATA_SOURCES.md)

Official source code for:
- **Paper ([arXiv:2610.19640](https://arxiv.org/abs/2610.19640); *Journal of Cheminformatics*, submitted 2026):** *Synthetic reaction data from transformation rules for graph-to-sequence pretraining in biodegradation pathway prediction*, by Irsyaad Rijwan, Liam Brydon, Aidan Jared, and Jörg Simon Wicker (University of Auckland and enviPath Limited).

<p align="center">
  <img src="docs/assets/figures/enviGraph-framework.svg" alt="The integrated enviGraph framework" width="100%">
</p>

---

## Repository Structure

This repository contains both components of the framework:

| Package | Publication Scope | What It Provides |
| --- | --- | --- |
| **`envibiosynth/`** | Framework Stage (a) (`enviBioSynth`) | Public seed cleaning (PubChem, NORMAN SusDat, EPA DSSTox), provenance-preserving SQLite merging (`PS` & `PSD`), user-authenticated enviPath EAWAG-BBD rule fetching, chunked depth-1 reaction generation, deterministic Phase 1A curation (isotope normalization, heavy-atom loss $\le 45$, concrete-SMILES `~`/`*` guard, exact evaluation-pair exclusion, 90th-percentile rule cap), SHA-256 packaging, and corpus diagnostics. |
| **`envigraph/`** | Framework Stages (b)–(d) (`enviGraph` + `enviFormer`) | `enviGraph` directed graph-to-sequence predictor (4-iteration D-GAT-GRU + 6-layer `AttnEncoderXL` + 6-layer `TransformerDecoderXL` with `decoder_rel_pos_buckets=4`), `enviFormer` sequence-to-sequence baseline (Brydon et al., 2025), pretraining, 10-fold pathway-aware fine-tuning, single-/multi-generation evaluation, dataset downloaders, and result summarization. |
| **`configs/`** | Reference Configurations | Canonical architecture, synthetic pretraining, USPTO pretraining, and 10-fold fine-tuning configs. |
| **`notebooks/`** | Interactive Demo | Standalone, Drive-free Colab/Jupyter quickstart notebook ([envigraph_quickstart_demo.ipynb](notebooks/envigraph_quickstart_demo.ipynb)). |
| **`docs/`** | Project Website | Static GitHub Pages site at [irsyaadrj.github.io/enviGraph](https://irsyaadrj.github.io/enviGraph/) with interactive results tables, figures, quickstart, and BibTeX. |

---

## Headline Results (10-Fold Pathway-Aware Fine-Tuning PR-AUC)

Mean $\pm$ sample SD across 10 pathway-aware folds (bold marks column best):

| Model | Pretraining | BBD Single | BBD Multi | Soil Single | Soil Multi | Sludge Single | Sludge Multi |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **enviGraph** | **PSD-Curated** | **0.202 ± 0.050** | 0.110 ± 0.029 | 0.154 ± 0.037 | 0.119 ± 0.035 | 0.017 ± 0.017 | 0.010 ± 0.004 |
| **enviFormer** | **PSD-Curated** | 0.175 ± 0.054 | **0.112 ± 0.037** | 0.130 ± 0.028 | 0.088 ± 0.027 | 0.044 ± 0.045 | 0.018 ± 0.021 |
| enviGraph | USPTO-50K | 0.107 ± 0.027 | 0.052 ± 0.017 | 0.103 ± 0.024 | 0.098 ± 0.046 | 0.043 ± 0.033 | 0.019 ± 0.014 |
| enviFormer | USPTO-50K | 0.111 ± 0.034 | 0.051 ± 0.024 | 0.106 ± 0.019 | 0.071 ± 0.022 | 0.060 ± 0.060 | 0.014 ± 0.010 |
| enviGraph | USPTO-MIT | 0.148 ± 0.048 | 0.068 ± 0.025 | 0.149 ± 0.038 | 0.126 ± 0.057 | 0.112 ± 0.049 | 0.037 ± 0.015 |
| enviFormer | USPTO-MIT | 0.169 ± 0.043 | 0.089 ± 0.035 | 0.175 ± 0.032 | 0.116 ± 0.029 | **0.154 ± 0.061** | 0.038 ± 0.017 |
| enviGraph | USPTO-Stereo | 0.169 ± 0.065 | 0.078 ± 0.028 | 0.152 ± 0.032 | **0.148 ± 0.053** | 0.061 ± 0.037 | 0.040 ± 0.027 |
| enviFormer | USPTO-Stereo | 0.163 ± 0.052 | 0.092 ± 0.047 | **0.182 ± 0.039** | 0.130 ± 0.038 | 0.137 ± 0.070 | **0.044 ± 0.022** |

- **BBD:** `PSD-Curated` yields the highest BBD PR-AUC for both predictors (`enviGraph` reaches `0.202` single-gen PR-AUC, `0.355` exact Top-1, and `0.594` exact Top-5).
- **Soil & Sludge:** Transfer depends on the target domain. USPTO pretraining leads in 7 of 8 Soil and Sludge comparisons ($q < 0.05$), while `enviGraph` outperforms `enviFormer` on Soil multi-generation PR-AUC under all 4 primary pretraining sources (peaking at `0.148 ± 0.053` with `USPTO-Stereo`).

---

## Quickstart

```bash
git clone https://github.com/IrsyaadRJ/enviGraph.git
cd enviGraph
python -m venv .venv
source .venv/bin/activate     # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -v                      # Offline verification suite (no Java or network required)
```

For full reproduction instructions (including Java 22 + `enviRule` 2.6.0 setup, seed acquisition, curation commands, training, and archived checkpoint loading), see [REPRODUCIBILITY.md](REPRODUCIBILITY.md) and [DATA_SOURCES.md](DATA_SOURCES.md).

---

## Data & Rule Access Policy

- **Publicly released:** Source code (AGPL-3.0), seed compound inventories & provenance, trained checkpoints, and evaluation outputs.
- **Not redistributed:** Inherited EAWAG-BBD transformation rules (require enviPath access; fetched locally via `envibiosynth fetch-rules`) and generated synthetic reaction corpora (`PSD-Curated`, `PS-Curated`, `PS-Uncurated`, reproduced locally via `envibiosynth`).

---

## Citation

```bibtex
@article{rijwan2026envigraph,
  title         = {Synthetic reaction data from transformation rules for graph-to-sequence pretraining in biodegradation pathway prediction},
  author        = {Rijwan, Irsyaad and Brydon, Liam and Jared, Aidan and Wicker, J{\"o}rg Simon},
  journal       = {arXiv preprint arXiv:2610.19640},
  year          = {2026},
  eprint        = {2610.19640},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2610.19640},
  url           = {https://arxiv.org/abs/2610.19640},
  note          = {Submitted to Journal of Cheminformatics}
}
```

## License

Released under the GNU Affero General Public License v3.0 (AGPL-3.0). See [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
