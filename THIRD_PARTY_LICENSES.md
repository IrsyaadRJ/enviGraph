# Third-Party Licenses and Attributions

The `enviGraph` repository is released under the GNU Affero General Public License v3.0 (AGPL-3.0; see `LICENSE`). It uses code from the following open-source projects and libraries, whose original licenses and copyright notices are preserved below.

---

## 1. enviFormer (Brydon et al., 2025)

- **Upstream repository:** https://github.com/MyCreativityOutlet/enviFormer
- **Citation:** Brydon, L., Tam, J. Y. C., Fenner, K., & Wicker, J. S. (2025). Predictive Modeling of Biodegradation Pathways Using Transformer Architectures. *Journal of Cheminformatics*.
- **License:** GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
- **Copyright:** Copyright (C) 2024 Liam Brydon
- **Files derived from enviFormer:** `envigraph/models/base.py`, `envigraph/models/enviformer.py`, `envigraph/utils/format_data.py`, `envigraph/utils/eval_functions.py`, `envigraph/utils/torch_extensions.py`, `envigraph/data/download_envipath.py`, `envigraph/scripts/pretrain_enviformer.py`, `envigraph/scripts/experiments_enviformer.py`. Original copyright headers are retained in each file along with modification notices.

---

## 2. Graph2SMILES (Tu & Coley, 2022)

- **Upstream repository:** https://github.com/coleygroup/Graph2SMILES
- **Citation:** Tu, Z., & Coley, C. W. (2022). Permutation Invariant Graph-to-Sequence Model for Template-Free Retrosynthesis and Reaction Prediction. *Journal of Chemical Information and Modeling*, 62(15), 3503–3513.
- **License:** MIT License
- **Files derived from Graph2SMILES:** `envigraph/models/g2s_encoder.py` (directed graph attention encoder `DGATGRU`, `DGATEncoder`, `GraphFeatEncoder`, and global relative-attention encoder `AttnEncoderXL`) and `envigraph/utils/graph_features.py` (atom/bond featurization and directed graph batch construction).

```text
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
```

---

## 3. enviPath-python (Installed as an External Dependency)

- **Upstream repository:** https://github.com/enviPath/enviPath-python
- **License:** MIT License (Copyright 2023 enviPath UG & Co. KG)
- **Usage:** Installed via `pip` (`envipath-python>=0.2.4`); not vendored in this repository. Used by `envibiosynth/rule_fetcher.py` and `envigraph/data/download_envipath.py`.

---

## 4. enviRule 2.6.0 (Optional Runtime JAR for `--preprocessor envipath`)

- **Upstream package:** `uk.ac.ebi.rdt:envirule:2.6.0` (Eawag; Zhang & Fenner)
- **License:** GNU Lesser General Public License v3.0 (LGPL-3.0)
- **Runtime requirement:** Java 22+ (`Build-Jdk-Spec: 22`, classfile version 66)
- **Distribution:** Not committed to Git history. Fetched on demand via `scripts/fetch_envirule_jar.py` from the repository's GitHub Release (or built from upstream enviRule sources) with SHA-256 verification (`2e01707f76b6b14afb57d9e2fe027d1252814bd88cd20d90853e0159dbb2fe63`).
- **Bundled upstream libraries inside the upstream fat-JAR:** CDK 2.5, AMBIT2 3.2.0, JGraphT 1.4.0, Py4J 0.10.9.7, JNI-InChI 1.03_1.
