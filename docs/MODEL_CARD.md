# Model card — BrainCT-CLIP

A vision–language foundation model for non-contrast brain CT (NCCT), released
with the study below. Written to accompany the weights wherever they are
deposited.

| | |
|---|---|
| Model | BrainCT-CLIP, stage 2 (`model-epoch=000276`) |
| Version | 1.0.0 |
| Paper | Collaborative generalist–specialist AI for safe worklist deprioritization of non-contrast brain computed tomography. *npj Digital Medicine*, 2026. [10.1038/s41746-026-03447-y](https://doi.org/10.1038/s41746-026-03447-y) |
| Code | https://github.com/seungjunlee96/BrainCT-CLIP |
| Weights | https://huggingface.co/seungjunlee96/BrainCT-CLIP |
| Lab | MI2RL (Medical Imaging and Intelligent Reality Lab), Asan Medical Center |
| Code licence | Apache-2.0 |
| Weights licence | Apache-2.0, and additionally the terms of BiomedCLIP (MIT), from which both encoders derive — see "Upstream" |
| Contact | <lsjj096@gmail.com> |

## Intended use

Research on vision–language modelling of volumetric CT, and reproduction of the
published results.

**Out of scope.** This is not a medical device and is not approved for clinical
use. It must not be used to make or withhold a clinical decision, to triage
real patients, or as a second reader. The study evaluated a worklist
*deprioritization* rule under radiologist oversight: every examination stayed
in the reporting queue and deprioritization altered reporting priority only.
Nothing here removes an examination from radiologist interpretation.

The upstream BiomedCLIP card states that it is "intended to be used solely for
(I) future research on visual-language processing and (II) reproducibility of
the experimental results", and that any deployed use case is out of scope. The
BrainCT-CLIP authors ask the same of these weights. That is a request, not a
licence condition: the weights are licensed Apache-2.0 with BiomedCLIP's MIT
notice, and neither licence restricts use.

## Released files

| File | Contents |
|---|---|
| `model.safetensors` + `config.json` (and legacy `brainct_clip_stage2.ckpt`) | The stage-2 model: image and text encoders, CT-windowing module and inter-slice Transformer. Bit-identical weights in SafeTensors format (no pickle). |
| `linear_probe.pt` *(scheduled for `v1.1.0`)* | The linear probe on the frozen image embeddings: five ensemble members and their calibration, fitted on the 544 development examinations (Hospital A, Feb 2019). Its inputs are the 512 image features, age/100 and a ±1 sex code, as the cohort tables store them. Its calibration and operating threshold were fixed on that one cohort; for other scanners or populations, re-fit it with the `v1.1.0` evaluation pipeline. |

## Architecture

Both encoders are initialized from BiomedCLIP: a ViT-B/16 image encoder and a
PubMedBERT text encoder, with BiomedCLIP's tokenizer and channel-normalization
statistics. Two components with no counterpart there were added and trained:

- a **learnable CT-windowing module**, a 1×1 convolution with a bounded sigmoid
  whose three channels are parameterized as window level and width, initialized
  at 30/50, 40/80 and 120/200 and trained end to end;
- **inter-slice Transformer blocks** (6 layers, 8 heads, d_model 512,
  feed-forward 2048, sinusoidal positional encoding) that turn 32 slice-level
  features into one volume representation, read out through a `[CLS]` token.

Input: 32 axial slices, 224 × 224, voxels resampled to 0.4 × 0.4 × 5 mm, HU
clipped to [−1024, 3071] in preprocessing and to [−1000, 3072] by the loader.
Text: 256 PubMedBERT tokens.

## Training data

Cohort-level only; no patient-level data accompanies these weights.

| | Examinations | Age, median (IQR) | Female |
|---|---|---|---|
| Pre-training (Hospital A, Jan 2000 – Aug 2018) | 135,635 series–report pairs from 133,288 examinations | 52 (36–64) | 68,772 (51%) |
| Development (Hospital A, Feb 2019) | 544 | 61 (47–72) | 280 (51%) |

The pre-training row is counted per series, as Table 1 counts it: 67,525 (51%)
of the 133,288 examinations were of women.

Pre-training spanned inpatient, outpatient, emergency and health-screening
examinations. Reports were predominantly English with interspersed Korean;
Korean passages were machine-translated with X-ALMA 13B, sentence by sentence,
five-beam.

## Ethics and data protection

As stated in the article's Methods: the retrospective study followed the
Declaration of Helsinki and was approved by the Institutional Review Board of
each participating institution — Asan Medical Center (AMC 2024-1279), Gangneung
Asan Hospital (GNAH 2020-01-006) and Jeju Halla General Hospital
(2019-L03-01) — each of which waived informed consent because of the
retrospective design and minimal risk. The article describes the clinical
datasets as de-identified. They are not distributed; they may be obtained from
the corresponding authors with IRB approval and a data use agreement (README,
"Data"). No patient-level data accompanies these weights.

## Training procedure

Two stages with a contrastive language–image objective, both run with the same
configuration: every parameter trained, and stage 2 continued from the stage-1
checkpoint with the lowest validation loss (epoch 26). The Methods describe
stage 1 as leaving the initialized encoders unchanged; the published stage-1
run did not hold them fixed, and every encoder tensor in its checkpoint differs
from BiomedCLIP (full reproducibility notes will accompany `v1.1.0`). The released
model is stage 2's lowest-validation-loss epoch, 276 of 310; neither stage used
early stopping.

Hyperparameters **as recorded with the published runs** (the released
checkpoint and the stage-1 run configuration):

| | |
|---|---|
| Optimizer | Adam, betas 0.9 / 0.98, eps 1×10⁻⁶ |
| Learning rate | 1×10⁻³ windowing module; **1×10⁻⁶** everything else |
| Weight decay | **1×10⁻⁴** |
| Batch | 4,096 examinations per optimizer step: 16 per GPU on 4 × NVIDIA A6000, accumulated over 64 steps. Each contrastive loss is computed within one 16-pair micro-batch. |
| Precision | bf16 mixed |
| Checkpoint selection | lowest validation loss on a 5% held-out subset of series; no early stopping |
| Seed | 10 |

> The Methods text of the accepted article states 5×10⁻⁵ and 1×10⁻⁵ for the
> base learning rate and weight decay. The published runs record 1×10⁻⁶ and
> 1×10⁻⁴, in stage 1 and stage 2 alike. The values above are what
> the weights were actually trained with; a correction to the article has been
> raised. The pre-training configs are scheduled for release `v1.1.0`.

Learned windowing, read back out of the released checkpoint: level 30 / width
71, level 45 / width 115, level 121 / width 293. All three widened from their
initialization.

## Evaluation

Multicenter test cohort of 2,805 consecutive examinations from three
non-overlapping sites; 520 (19%) remarkable. The reference standard is expert
image review, not the report alone.

| | Value |
|---|---|
| Linear-probe AUROC, pooled | 0.87 (95% CI 0.85–0.89) |
| Sensitivity | 96% (499/520; 94–97) |
| NPV | 97% (753/774; 96–98) |
| Zero-shot AUROC, pooled | 0.86 (0.84–0.88) |

These are the published values. The linear probe takes the examination's age
and sex alongside the 512 image features, and the zero-shot prompts include
them too; in the published analysis both were passed as the cohort tables store
them, which miscoded sex for the men at two sites (effect at most 0.009 AUROC;
full audit notes will accompany `v1.1.0`).

In a pooled external cohort of 2,001 examinations, a collaborative rule
combining this model with two regulatory-approved detectors by logical OR
escalated all 324 remarkable examinations while deprioritizing 18% (368/2,001;
17–20) of the worklist, at a threshold fixed on the development cohort.

**Subgroups.** Discrimination did not differ by sex (P = 0.67). It was lower in
patients aged 65 and over (P = 0.001 pooled), which the article lists as a
limitation. The unremarkable class is 69% benign in the older group against 29%
in the younger, and against normal examinations alone the two age groups are
indistinguishable (0.92 and 0.93, P = 0.62).

## Limitations

- Retrospective, three sites, one country; two of the three share a healthcare
  foundation.
- Commercial detector outputs were available only for the external cohort, so
  the collaborative rule was never evaluated at Hospital A.
- The operating point is prespecified on 544 development examinations; a cohort
  with a different case mix may need it re-derived.
- Discrimination is lower in patients aged 65 and over (P = 0.001 pooled), as
  the article states among its limitations; benign findings, which make up most
  of the older patients' unremarkable examinations, are harder to separate from
  remarkable ones than normal examinations are.
- **Where it was evaluated.** The test cohorts are emergency and trauma
  non-contrast brain CT from three hospitals in one country. The collaborative
  system was not assessed in pediatric patients, and the article cautions
  against generalizing the findings to routine inpatient or outpatient work
  without further validation, although pre-training included such scans.
- **Reference standard.** Labels come from image review, without pathological
  confirmation, and inter-reader reliability is not reported.
- **What the rule does not do.** It only separates examinations that may be
  deprioritized; it does not rank the retained examinations by urgency, so it
  does not bring the most time-critical ones forward.
- Hydrocephalus and mass are small categories in the external cohort (18 and
  31 examinations); their per-category intervals are wide.
- The model consumes **32 axial slices of a volume resampled to 5 mm slice
  spacing** (step 01 resamples every series to 0.4 x 0.4 x 5 mm before the
  slices are taken), so it sees about 160 mm craniocaudally whatever thickness
  the scanner reconstructed. Measured on the stored test tensors: 3 mm series
  have about 56 native slices but 28-37 slices after resampling, the same range
  as 5 mm series.

  The test cohort was not reconstructed uniformly. Reading `SliceThickness`
  from the DICOM headers of 2,804 of the 2,805 test examinations gives three
  values: **5.0 mm (1,614 examinations), 4.8 mm (1,069) and 3.0 mm (121)**.
  Thickness is very nearly a proxy for site: 119 of the 121 3 mm examinations
  are from Hospital A, all 1,069 of the 4.8 mm ones are from Hospital B, and no
  site mixes 3 mm with 4.8 mm. BrainCT-CLIP's test AUROC on the 3 mm
  examinations is **0.93 (0.88-0.97)** against **0.87 (0.85-0.88)** on the
  thicker ones; because thickness tracks site so closely, this cannot separate
  reconstruction from site and case mix. These measurements, like the slice
  counts above, were made while preparing this release: they are not in the
  article, and no command in this release recomputes them.

  New data should go through the same preprocessing (`python -m brainct_clip.preprocess`), which does
  the resampling. A tensor that was not resampled to 5 mm spacing would cover a
  different extent of anatomy in its 32 slices than any study in this cohort.
- The reports are the supervision signal, and 16.5% of the pre-training reports
  contained Korean passages that were machine-translated into English before
  training, because the text encoder is English-only. The translation was not
  evaluated at the time. A later audit, which is not in the article and which
  no command in this release recomputes, found that the share needing translation
  rises with triage urgency (8.9% at the most urgent level against 32.4% at the
  third), so any systematic translation error is correlated with the label
  rather than spread evenly. Measured defect rates on the affected reports:
  91.1% of numerals survived, and 96.3% of negated reports kept a negation
  marker. Correcting this would require re-training, so it is stated as a
  limitation rather than fixed.

## Upstream

| Component | Source | Licence |
|---|---|---|
| Image and text encoders, tokenizer, channel-norm statistics | microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224, commit `9f341de24bfb00180f1b847274256e9b65a3a32e` | MIT, with the research-only intent stated on its model card |

open_clip resolves the backbone tag against the upstream default branch and
offers no way to pin a revision, so the commit is recorded in
`brainct_clip/model.py` and `NOTICE`.

## Citation

See `CITATION.cff`.
