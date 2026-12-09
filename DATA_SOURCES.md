# Data Sources, Provenance, and Redistribution Boundaries

This document specifies every dataset and rule resource used in the study, where to obtain it, and what is (and is not) redistributed publicly.

## Release Boundaries (Matching Manuscript Section "Availability of Data and Materials")

| Artifact | Publicly Released? | Where / How to Obtain |
| --- | --- | --- |
| **Python source code (`envibiosynth` + `envigraph`)** | **Yes** (AGPL-3.0) | This repository (`https://github.com/IrsyaadRJ/enviGraph`) |
| **Seed compound inventories & provenance** | **Yes** | Public upstream databases listed below + archived seed tables on Zenodo *(DOI pending)* |
| **Trained model checkpoints** | **Yes** | Zenodo archive *(DOI pending)* |
| **Evaluation outputs** | **Yes** | Zenodo archive *(DOI pending; verify alignment with enviPath CC BY-NC-SA 4.0 terms for fold-derived records)* |
| **Inherited EAWAG-BBD transformation rules (`rules.json`)** | **No** | Requires enviPath access; fetch locally with `envibiosynth fetch-rules` using your own enviPath credentials |
| **Generated synthetic reaction corpora (`PSD-Curated`, `PS-Curated`, `PS-Uncurated`)** | **No** | Local research artefacts reproduced by running `envibiosynth` over the public seeds and your locally fetched EAWAG-BBD rules |

---

## 1. Public Seed Compound Inventories (`envibiosynth`)

Four cleaned seed inventories total 1,168,683 cleaned source rows, merged by Standard InChIKey (with canonical SMILES fallback) into two seed mixtures:
- **PSD** (all 4 sources): 1,090,572 unique seed structures (`78,111` cross-source duplicates collapsed).
- **PS** (Sources 2 + 3 only; excludes DSSTox and legacy PubChem pesticides): 103,079 unique seed structures (`7,038` duplicates collapsed).

| # | Source | Snapshot / Query Provenance | Cleaned Rows | Upstream Origin & License |
| --- | --- | --- | --: | --- |
| 1 | **PubChem keyword search: pesticides** | PubChem Compound JSON export (`2,321` raw entries; 809 MeSH *Pesticides*, 669 *Agrochemicals*) | 2,029 | NIH/NLM PubChem (https://pubchem.ncbi.nlm.nih.gov — public domain / open access) |
| 2 | **11 PubChem keyword searches** | PubChem Compound CSV exports for: *analgesics, anti-infective agents, antibacterial agents, antibiotics, antifungal agents, detergents, dyes, environmental pollutants, plasticizers, preservatives, surfactants* | 14,047 | NIH/NLM PubChem (public domain / open access) |
| 3 | **NORMAN SusDat** | NORMAN Substance Database (`susdat_2025-06-03-092022.csv`) | 96,070 | NORMAN Network / Zenodo (https://www.norman-network.com/nds/susdat — CC BY 4.0) |
| 4 | **EPA DSSTox** | U.S. EPA CompTox Chemicals Dashboard DSSTox CCD dump (`DSSTox_CCD_dump_12092025`, shards 1–13) | 1,056,537 | U.S. EPA CompTox (https://comptox.epa.gov — U.S. Government public domain / CC0) |

---

## 2. Inherited Transformation Rules (Not Redistributed)

- **Resource:** EAWAG-BBD package hosted on enviPath (`https://envipath.org/package/32de3cf4-e3e6-4168-956e-32fa5ddb0ce1`; Wicker et al., 2016; Gao et al., 2010).
- **Observed counts at study time:** `498` top-level rule objects → `578` extracted SMIRKS-like entries → `289` exact-string-deduplicated executable SMIRKS compiled with RDKit `ReactionFromSmarts`.
- **How to obtain locally:** Copy `.env.example` to `.env`, add your enviPath credentials (or use public fallback if permitted by enviPath), and run:
  ```bash
  envibiosynth fetch-rules --output data/rules.json
  ```

---

## 3. General-Reaction Pretraining Baselines (USPTO)

Downloaded directly from upstream public releases via `python -m envigraph.data.download_uspto`:
- **USPTO-50K** (Schneider et al., 2016)
- **USPTO-MIT** (Jin et al., 2017)
- **USPTO-Stereo** (Schwaller et al., 2018)

---

## 4. Target Environmental Biodegradation Packages (enviPath)

Downloaded from enviPath via `python -m envigraph.data.download_envipath` (enviPath data are distributed under CC BY-NC-SA 4.0; Hafner et al., 2024):
- **BBD:** `1,399` compounds, `1,480` reactions, `290` rules, `219` pathways (Wicker et al., 2016)
- **Soil:** `2,609` compounds, `2,447` reactions, `80` rules, `317` pathways (Latino et al., 2017)
- **Sludge:** `1,070` compounds, `521` reactions, `0` rules, `184` pathways (Trostel et al., 2023)
