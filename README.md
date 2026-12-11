<div align="center">

# BrainCT-CLIP

### A 3D Vision–Language Foundation Model for Non-Contrast Brain CT

[![Paper](https://img.shields.io/badge/npj%20Digital%20Medicine-10.1038%2Fs41746--026--03447--y-b31b1b)](https://doi.org/10.1038/s41746-026-03447-y)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-seungjunlee96%2FBrainCT--CLIP-ffcc4d)](https://huggingface.co/seungjunlee96/BrainCT-CLIP)
[![Lab](https://img.shields.io/badge/Lab-MI2RL%20%C2%B7%20Asan%20Medical%20Center-0b5394)](https://www.mi2rl.co/)
[![License](https://img.shields.io/badge/License-Apache%202.0-2e8540)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![CI](https://github.com/seungjunlee96/BrainCT-CLIP/actions/workflows/ci.yml/badge.svg)](https://github.com/seungjunlee96/BrainCT-CLIP/actions/workflows/ci.yml)

[Overview](#overview) · [Key Results](#key-results) · [Quick Start](#quick-start) · [Installation](#installation) · [Model Weights](#model-weights) · [Roadmap](#release-roadmap) · [Citation](#citation)

</div>

<p align="center">
  <img src="assets/fig1.png" width="96%" alt="BrainCT-CLIP volumetric architecture and anatomical grounding (Figure 1)">
</p>

<p align="center">
  <sub>
    <b>Figure 1.</b> Volumetric architecture and anatomical grounding of BrainCT-CLIP. A learnable CT-windowing
    module maps raw Hounsfield units into three learned channels (level/width: 29.8/71, 44.8/115, and 121.0/293 HU),
    encoded slice-by-slice by a ViT-B/16 backbone and aggregated across 32 axial slices by a 6-layer inter-slice
    Transformer. Reproduced unaltered from the published article (<a href="https://creativecommons.org/licenses/by-nc-nd/4.0/">CC BY-NC-ND 4.0</a>).
  </sub>
</p>

---

## Overview

Official implementation of **BrainCT-CLIP**, from *Collaborative generalist–specialist AI for safe worklist deprioritization of non-contrast brain computed tomography* (*npj Digital Medicine*, 2026), developed at **MI2RL (Medical Imaging and Intelligent Reality Lab), Asan Medical Center**.

| At a glance | |
|---|---|
| **Pre-training scale** | **135,635** non-contrast brain CT series–report pairs (133,288 examinations) |
| **Multicenter validation** | **2,805** test examinations across **3 hospitals** (Hospital A: 804 · Hospital B: 1,795 · Hospital C: 206) |
| **Zero-shot detection** | **0.86 AUROC** `[0.84–0.88]` across all remarkable findings without task-specific training |
| **Linear-probe detection** | **0.87 AUROC** `[0.85–0.89]`, **96%** sensitivity (499/520), **97%** NPV (753/774), **33%** specificity |
| **Collaborative worklist triage** | **0 / 324** remarkable examinations missed (**100%** escalated) with **18%** worklist deprioritization (368 / 2,001) |

BrainCT-CLIP adapts [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) to whole 3D head CT scans via two end-to-end trained modules:
1. **Learnable CT-windowing** — a 1×1 convolution with bounded sigmoid that learns optimal Hounsfield-unit windows directly from radiology supervision rather than relying on fixed heuristics.
2. **Inter-slice Transformer** — 6 Transformer layers (8 heads, sinusoidal positional encoding, `[CLS]` readout) that fuse 32 slice features into one examination-level representation aligned with radiology text.

> [!IMPORTANT]
> **Research use only.** BrainCT-CLIP is **not** a medical device and is **not** cleared or approved for clinical use. It must not be used to make or withhold clinical decisions, to triage real patients, or as a second reader. In the study, every scan remained in the radiologist reporting queue; deprioritization altered reporting order only. See [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) for full intended use and limitations.

---

## Key Results

When paired with regulatory-approved commercial specialist detectors (hemorrhage and acute infarction) in a logical-OR safety net — deprioritizing an examination only when **every** model calls it negative — BrainCT-CLIP recovers all 31 remarkable examinations missed by commercial AI alone (15 hemorrhages, 1 infarction, and 15 out-of-scope pathologies such as masses and hydrocephalus) while deprioritizing 18% of consecutive emergency and trauma scans.

<p align="center">
  <img src="assets/fig2.png" width="96%" alt="Collaborative worklist deprioritization workflow and recovery of remarkable findings (Figure 2)">
</p>

<p align="center">
  <sub>
    <b>Figure 2.</b> Collaborative generalist–specialist worklist deprioritization on the pooled external cohort
    (Hospitals B and C, n = 2,001; 324 remarkable). At the pre-specified 95% development threshold, the
    collaborative system escalated 100% (324/324) of remarkable examinations versus 90% (293/324) for commercial
    detectors alone (exact McNemar <i>P</i> &lt; 0.001). Reproduced unaltered from the published article
    (<a href="https://creativecommons.org/licenses/by-nc-nd/4.0/">CC BY-NC-ND 4.0</a>).
  </sub>
</p>

### Benchmark Summary (Multicenter Test Cohort, n = 2,805)

| Model | Zero-Shot AUROC [95% CI] | Linear-Probe AUROC [95% CI] | Sensitivity (%) | Specificity (%) | NPV (%) |
|---|---:|---:|---:|---:|---:|
| **BrainCT-CLIP (ours)** | **0.86 [0.84–0.88]** | **0.87 [0.85–0.89]** | **96 (499/520)** | **33 (753/2285)** | **97 (753/774)** |
| BiomedCLIP + CT-preprocessing | 0.76 [0.74–0.79] | 0.78 [0.76–0.81] | 90 (467/520) | 29 (654/2285) | 93 (654/707) |
| BiomedCLIP | 0.63 [0.60–0.65] | 0.63 [0.61–0.66] | 100 (518/520) | 1 (30/2285) | 94 (30/32) |
| PubMedCLIP | 0.59 [0.56–0.62] | 0.63 [0.61–0.66] | 100 (520/520) | 0 (4/2285) | 100 (4/4) |
| CLIP | 0.60 [0.57–0.63] | 0.60 [0.57–0.62] | 100 (519/520) | 0 (2/2285) | 67 (2/3) |
| CLIP + CT-preprocessing | 0.50 [0.47–0.53] | 0.55 [0.52–0.57] | 92 (476/520) | 12 (273/2285) | 86 (273/317) |
| PubMedCLIP + CT-preprocessing | 0.51 [0.48–0.54] | 0.53 [0.51–0.56] | 100 (520/520) | 0 (0/2285) | — |

<details>
<summary><b>View Figure 4 — Latent-space organization (UMAP) and per-site zero-shot AUROC</b></summary>
<br>
<p align="center">
  <img src="assets/fig4.png" width="96%" alt="Latent space UMAP and zero-shot detection by site (Figure 4)">
</p>
<p align="center">
  <sub>
    <b>Figure 4.</b> AlignedUMAP projection of image-encoder embeddings across all 2,805 test examinations (a)
    and zero-shot AUROC by hospital (b). Reproduced unaltered from the published article
    (<a href="https://creativecommons.org/licenses/by-nc-nd/4.0/">CC BY-NC-ND 4.0</a>).
  </sub>
</p>
</details>

---

## Quick Start

### 1. Preprocess DICOM series into 3D Hounsfield-unit tensors

Place one folder per examination under `--dicom-root`:

```bash
python -m brainct_clip.preprocess --dicom-root /path/to/dicoms --output-root /path/to/tensors
```

This filters non-axial/localizer/mixed-spacing series, converts DICOM to NIfTI via `dcm2niix`, clips HU to `[-1024, 3071]`, resamples to `0.4 × 0.4 × 5.0 mm`, center-crops, and resizes slices to `224 × 224` (`<exam>/<series_uid>/TENSOR/data.pt`).

### 2. Zero-shot inference (Hugging Face Hub or local weights)

```python
import torch
import brainct_clip

device = "cuda" if torch.cuda.is_available() else "cpu"

# Downloads weights automatically from Hugging Face Hub ("seungjunlee96/BrainCT-CLIP"),
# or pass a local directory / .safetensors / .ckpt path:
model = brainct_clip.BrainCTCLIP.from_pretrained(map_location=device)

volume = brainct_clip.load_volume("/path/to/tensors/<exam>/<series>/TENSOR/data.pt")
probs = brainct_clip.zero_shot(model, volume, age=65, sex="male")
print(probs)
# {'Normal': ..., 'Benign': ..., 'Critical': ...}  # 'Critical' = remarkable-finding score
```

### 3. Extract 512-d volume and text embeddings (or inspect learned CT windows)

```python
x = brainct_clip.prepare_volume(volume).to(device)  # (1, 32, 224, 224), HU
tokens = model.tokenizer(["Acute intracranial hemorrhage."]).to(device)

with torch.no_grad():
    image_emb, text_emb, logit_scale = model(x, tokens)  # (1, 512), (1, 512), scalar

print(brainct_clip.learned_windows(model))
# [(29.82, 71.16), (44.83, 115.22), (121.03, 293.10)]  # (level, width) in HU
```

---

## Installation

Python **3.10–3.12** is supported (the pinned lock file and Docker image target Python **3.10** + PyTorch **2.6.0 CUDA 11.8**):

```bash
git clone https://github.com/seungjunlee96/BrainCT-CLIP.git
cd BrainCT-CLIP

# Option A — standard install (dependency ranges in pyproject.toml)
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu118

# Option B — exact pinned environment
pip install -r environments/requirements-lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cu118
pip install -e . --no-deps
```

> **Note:** `dcm2niix` is bundled via the `dcm2niix` Python wheel dependency (required only for DICOM preprocessing). For CPU-only inference, install CPU PyTorch from `https://download.pytorch.org/whl/cpu` first, then `pip install -e .`.

### Docker

```bash
docker build -f environments/Dockerfile -t brainct-clip .
docker run --gpus all -it --rm brainct-clip
```

### PyTorch Hub

```python
import torch

model = torch.hub.load("seungjunlee96/BrainCT-CLIP", "brainct_clip")
# Or load local weights:
# model = torch.hub.load("seungjunlee96/BrainCT-CLIP", "brainct_clip", weights="/path/to/model.safetensors")
```

---

## Model Weights

Weights are hosted on the Hugging Face Hub at [**`seungjunlee96/BrainCT-CLIP`**](https://huggingface.co/seungjunlee96/BrainCT-CLIP) (an official **MI2RL · Asan Medical Center** lab organization mirror will be linked alongside once finalized).

| File | Format | Size | SHA-256 |
|---|---|---:|---|
| `model.safetensors` | SafeTensors (stage 2, epoch 276) | 859 MB | `3cf55dd2df6231b16b07a77f6a88b2c47cf352bac03ffe357cb603f53ea6400a` |
| `config.json` | Model architecture config | 243 B | `d5af8a58c2d46ec72b94ac75026837ce3bc497620dd6cafadaee3a55ef36d3a2` |

`BrainCTCLIP.from_pretrained(...)` accepts a Hugging Face repo ID, a local SafeTensors directory, a `.safetensors` file, or a legacy `.ckpt` checkpoint (`brainct_clip_stage2.ckpt`, SHA-256 `93226544f6d43a491745ed30b9af28da93f6b651472b376087e4eba31c660f06`), and initializes the BiomedCLIP architecture without re-downloading upstream BiomedCLIP weights.

---

## Release Roadmap

To keep each stage minimal, clean, and thoroughly verified, the public release is organized into three milestones:

- [x] **`v1.0.0` (this release)** — Minimal `brainct_clip` package, DICOM preprocessing, Hugging Face SafeTensors weights, zero-shot & embedding inference, Docker environment, and model card.
- [ ] **`v1.1.0`** — Two-stage contrastive pre-training pipeline, linear-probe cross-validation & calibration, and full statistical evaluation suite for all paper tables and supplementary analyses.
- [ ] **`v1.2.0`** — Executed Jupyter notebooks reproducing the paper's main figures and tables (aggregate outputs only) plus an end-to-end public-CT walkthrough.

---

## Repository Structure

```
BrainCT-CLIP/
├── brainct_clip/
│   ├── __init__.py       # public API: BrainCTCLIP, load_volume, prepare_volume, zero_shot
│   ├── model.py          # BrainCTCLIP nn.Module + Hugging Face / SafeTensors / ckpt loader
│   ├── windowing.py      # learnable 3-channel CT-windowing module & HU conversion helpers
│   ├── aggregator.py     # 6-layer inter-slice Transformer with sinusoidal positional encoding
│   ├── prompts.py        # verbatim clinical prompts used in zero-shot evaluation
│   └── preprocess.py     # DICOM filtering, dcm2niix conversion, resampling to 3D HU tensors
├── assets/               # unaltered paper figures (Fig. 1, Fig. 2, Fig. 4; CC BY-NC-ND 4.0)
├── docs/
│   └── MODEL_CARD.md     # intended use, training data, evaluation summary, limitations
├── environments/         # Dockerfile, requirements.txt, requirements-lock.txt
├── tests/                # unit tests for windowing, model, prompts, preprocessing, packaging
├── hubconf.py            # torch.hub entry point
├── CITATION.cff          # citation metadata
└── pyproject.toml        # package & linter configuration
```

---

## Citation

If you use BrainCT-CLIP or its weights in your research, please cite:

```bibtex
@article{lee2026brainctclip,
  title   = {Collaborative generalist--specialist AI for safe worklist
             deprioritization of non-contrast brain computed tomography},
  author  = {Lee, Seungjun and Paik, Wooyul and Kim, Gihong and
             Chung, Won Jung and Hong, Gil-Sun and Kim, Namkug},
  journal = {npj Digital Medicine},
  year    = {2026},
  doi     = {10.1038/s41746-026-03447-y}
}
```

---

## Acknowledgements & Affiliation

Developed at **MI2RL (Medical Imaging and Intelligent Reality Lab)**, Department of Convergence Medicine & Radiology, **Asan Medical Center**, University of Ulsan College of Medicine, Seoul, South Korea.

Built on [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) and [OpenCLIP](https://github.com/mlfoundations/open_clip).

## License

- **Code and model weights:** [Apache 2.0](LICENSE). The weights derive from BiomedCLIP and carry its MIT notice ([`NOTICE`](NOTICE)). As with BiomedCLIP, the authors request that the weights be used for research purposes only.
- **Paper figures** (`assets/fig1.png`, `assets/fig2.png`, `assets/fig4.png`): reproduced unaltered from the published article under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) (© The Author(s) 2026).
