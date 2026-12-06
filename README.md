# Does Test-Time Adaptation Help Ultrasound Foundation Models?
### A case study on thyroid nodule segmentation (TN3K → DDTI)

[Kaggle](https://www.kaggle.com/code/atenazare/tta-ultrasound)

A segmentation model trained on images from one hospital often gets worse on images from another hospital.
**Test-time adaptation (TTA)** tries to reduce this drop during testing, using only the new, unlabeled images.
This project tests several TTA methods on a small ultrasound foundation model (**TinyUSFM**) and an unseen
dataset, and looks at possible reasons for the results.

**Summary:** in this setting, TTA gave little or no benefit. No method improved Dice by more than +0.006 in the
final run. Half of the methods changed it by less than ±0.005, which is about as much as the baseline itself
varied between training runs (0.611–0.616). Entropy minimization and feature alignment lowered Dice (down to −0.038).
The only gain that remained significant after correcting for multiple tests came from TENT with a nodule-size prior
(+0.006 Dice). These results come from one model and one pair of datasets, so they may not generalize.

---

## Research questions
1. Can TTA methods improve the segmentation of an ultrasound foundation model on an unseen dataset?
2. What could explain why they help or do not help?

## Setup
| | |
|---|---|
| Model | [TinyUSFM](https://github.com/MacDunno/TinyUSFM): ViT encoder (~5.5M parameters) + FPN decoder |
| Source data (training) | [TN3K](https://github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation): thyroid nodule ultrasound, 85% train / 15% validation split |
| Target data (testing only) | DDTI: thyroid nodule ultrasound from a different source, 466 images with masks |
| Fine-tuning | full fine-tuning or LoRA (rank 8), BCE + Dice loss, 224×224 |
| TTA protocol | online: adapt on a batch of 16 DDTI images, predict it, move on. DDTI masks are used **only** for scoring |
| TTA settings | original methods: lr 1e-4, 1 step. Modified methods: lr and steps chosen on a synthetic shift of TN3K validation images (no DDTI labels) |

**Domain gap (full fine-tuning, no adaptation):** Dice is **0.80** on TN3K test and **0.62** on DDTI.

## Methods
- **Baselines:** no adaptation, Flip TTA (average of the image and its horizontal flip)
- **Original methods, two versions each**
  - BN-Adapt: v1 replaces the decoder BatchNorm statistics with the DDTI ones; v2 mixes 25% DDTI + 75% TN3K
  - TENT: entropy minimization on LayerNorm/BatchNorm weights; v1 uses test-batch BN statistics, v2 keeps the TN3K ones
  - Mean-Teacher (simplified CoTTA): v1 adapts all weights, v2 only the LayerNorm weights
- **Modified methods**, designed after looking at the results of the original ones
  - TENT + size prior: entropy + a penalty when the predicted nodule area moves away from a reference
    (**self**: the model's first prediction, **source**: the TN3K average)
  - Mean-Teacher v3: confident pseudo-labels only, stronger ultrasound augmentation, faster teacher
  - ActMAD: align the activation statistics on DDTI with the ones saved from TN3K (per **location** or per **channel**)
- **Analysis:** per-image errors, activation statistics per layer, and an *oracle* upper bound
  (fine-tuning with DDTI labels, used only as a reference, not as a TTA method)

## Results (Dice on DDTI)

**Table 1. All methods in one run (full fine-tuning, baseline Dice 0.616)**

"Better / worse" = images whose Dice changed by more than 0.02. "Area / GT" = predicted area / true area
(below 1: masks smaller than the ground truth, above 1: larger).

| Method | lr, steps | Dice gain | HD95 (px) | Better / worse | Area / GT | Wilcoxon p |
|---|---|---|---|---|---|---|
| No adaptation | – | – | 32.3 | – | 0.91 | – |
| Flip TTA | – | −0.001 | 33.2 | 125 / 128 | 0.88 | 0.92 |
| BN-Adapt v1 | – | −0.001 | 31.5 | 135 / 183 | 1.15 | 0.075 |
| BN-Adapt v2 | – | +0.003 | 31.9 | 42 / 8 | 0.96 | 0.010 |
| TENT v1 | 1e-4, 1 | −0.002 | 31.3 | 124 / 174 | 1.13 | 0.022 |
| TENT v2 | 1e-4, 1 | −0.015 | 34.9 | 57 / 119 | 0.81 | <0.001 |
| Mean-Teacher v1 | 1e-4, 1 | +0.003 | 32.6 | 127 / 122 | 0.88 | 0.58 |
| Mean-Teacher v2 | 1e-4, 1 | −0.001 | 33.2 | 126 / 127 | 0.89 | 0.95 |
| TENT + self-prior | 1e-3, 1 | −0.006 | 34.3 | 135 / 157 | 0.78 | 0.083 |
| TENT + source-prior | 1e-4, 1 | +0.006 | 31.9 | 47 / 9 | 0.94 | <0.001 |
| Mean-Teacher v3 | 3e-3, 3 | −0.010 | 32.0 | 133 / 155 | 0.77 | 0.080 |
| ActMAD (location) | 1e-3, 1 | −0.026 | 35.0 | 138 / 216 | 1.48 | <0.001 |
| ActMAD (channel) | 1e-3, 1 | −0.038 | 34.6 | 101 / 222 | 1.39 | <0.001 |

With 12 methods tested, the Bonferroni threshold is p < 0.0042. In this run, TENT + source-prior is the only
method with a gain below this threshold. The p-values come from one order of the test images.

**Table 2. LoRA fine-tuning (batch size 16), TTA version 1, baseline Dice 0.606**

| Method | Dice gain | Empty masks |
|---|---|---|
| Flip TTA | −0.002 | 6 |
| BN-Adapt | +0.003 | 2 |
| TENT (norm layers) | +0.001 | 1 |
| TENT (LoRA weights) | −0.163 | 29 |
| Mean-Teacher | +0.000 | 6 |

## Observations and possible explanations
These are observations from a small number of runs. The explanations are hypotheses that were not tested directly.

1. **The original methods changed the predictions very little.** One likely reason is the small number of
   updates: one pass over DDTI is about 30 updates, and at lr 1e-4 the weights move very little.
   Mean-Teacher v2 behaved almost the same as Flip TTA (126 / 127 vs. 125 / 128 images better / worse).
2. **TENT v2 made the masks smaller.** The predicted area went from 0.91 to 0.81 of the true area, and Dice dropped
   by about 0.015 in all three runs where it was tested. This matches a known weakness of entropy minimization.
   With the LoRA weights, TENT produced 29 empty masks.
3. **ActMAD made the masks larger and lowered Dice** with both types of statistics (predicted area 1.4–1.5× the true area).
   A possible reason: TN3K nodules are larger than DDTI nodules on average (0.142 vs. 0.089 of the image), and
   matching TN3K activation statistics may push the predictions toward TN3K-like sizes.
4. **With labels, the model could be adapted.** Fine-tuning only the norm layers *with* DDTI labels raised Dice by
   0.085–0.10 on a held-out half of DDTI (all weights: +0.12). This upper bound is optimistic (the split is by image,
   and the best epoch was chosen on the test half). Still, it suggests that the unsupervised losses tested here
   did not find a useful direction, rather than the model being unable to change.
5. **Errors were concentrated in a minority of images.** 133 of 466 images (29%) had Dice < 0.5, and 45 had
   Dice < 0.1. Changing the threshold changed Dice by at most +0.004, so calibration does not seem to be the main issue.
6. **Small positive effects.** TENT + source-prior gave gains in both runs where it was tested (+0.018 and +0.006).
   In the final run it changed only 0.25% of the pixels, and more images got better than worse (47 vs. 9).
   BN-Adapt v2 gave very small gains (+0.001 to +0.003) in all three runs. These effects are small, and the
   image-order test is still needed to confirm them.
7. **The synthetic shift was a weak guide for choosing settings.** All settings scored within 0.71–0.75 on it,
   and for Mean-Teacher v3 the chosen setting gave −0.010 on DDTI. An earlier run with the default setting gave
   −0.003, but that was a different training run, so this comparison is only indicative.

Numbers can change slightly between runs (GPU randomness, retraining).

## Limitations
- One model, one source and one target dataset; the results may not hold for other models, datasets or organs.
- The effects are small, the final table comes from a single run, and the p-values from a single image order.
- The oracle splits DDTI by image, not by patient, so its upper bound is optimistic.
- The synthetic shift used to choose settings only imitates appearance changes, not content changes such as nodule size.
- The explanations in this README are hypotheses based on the observations; they were not tested with dedicated experiments.

## References
- C. Ma et al., *TinyUSFM: Towards Compact and Efficient Ultrasound Foundation Models*, arXiv:2510.19239, 2025.
- H. Gong et al., *Thyroid region prior guided attention for ultrasound segmentation of thyroid nodules*, Computers in Biology and Medicine, 2023 (TN3K).
- L. Pedraza et al., *An open access thyroid ultrasound image database*, Proc. SPIE 9287, 2015 (DDTI).
- S. Schneider et al., *Improving robustness against common corruptions by covariate shift adaptation*, NeurIPS 2020 (BN-Adapt).
- D. Wang et al., *Tent: Fully Test-Time Adaptation by Entropy Minimization*, ICLR 2021.
- Q. Wang et al., *Continual Test-Time Domain Adaptation*, CVPR 2022 (CoTTA).
- M. Bateson et al., *Source-free domain adaptation for image segmentation*, Medical Image Analysis, 2022 (size prior).
- M. J. Mirza et al., *ActMAD: Activation Matching to Align Distributions for Test-Time-Training*, CVPR 2023.
- E. J. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
