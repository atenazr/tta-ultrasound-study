# Does Test-Time Adaptation Help Ultrasound Foundation Models?
### A case study on thyroid nodule segmentation (TN3K → DDTI)

[Kaggle](https://www.kaggle.com/code/atenazare/tta-ultrasound)

A segmentation model trained on images from one hospital often gets worse on images from another hospital.
**Test-time adaptation (TTA)** tries to fix this during testing, using only the new, unlabeled images.
This project tests whether TTA methods can improve a small ultrasound foundation model (**TinyUSFM**) on an unseen
dataset, and analyses **why** they succeed or fail.

**Short answer:** mostly no. Most TTA methods changed Dice by less than ±0.005. That is about as much as the
baseline itself changes between training runs (0.611–0.616). Entropy minimization and feature alignment made the
results worse. Only TENT with a nodule-size prior gave a small but consistent and statistically clear gain
(+0.006 Dice: 47 images better, 9 worse).

---

## Research questions
1. Can TTA methods improve the segmentation of an ultrasound foundation model on an unseen dataset?
2. Why do they succeed or fail?

## Setup
| | |
|---|---|
| Model | [TinyUSFM](https://github.com/MacDunno/TinyUSFM): ViT encoder (~5.5M parameters) + FPN decoder |
| Source data (training) | [TN3K](https://github.com/haifangong/TRFE-Net-for-thyroid-nodule-segmentation): thyroid nodule ultrasound, 85% train / 15% validation split |
| Target data (testing only) | DDTI: thyroid nodules from another hospital and device, 466 images with masks |
| Fine-tuning | full fine-tuning or LoRA (rank 8), BCE + Dice loss, 224×224 |
| TTA protocol | online: adapt on a batch of 16 DDTI images, predict it, move on. DDTI masks are used **only** for scoring |
| TTA settings | original methods: lr 1e-4, 1 step. Improved methods: lr and steps chosen on a synthetic shift of TN3K validation images (no DDTI labels) |

**Domain gap (full fine-tuning, no adaptation):** Dice is **0.80** on TN3K test and **0.62** on DDTI.

## Methods
- **Baselines:** no adaptation, Flip TTA (average of the image and its horizontal flip)
- **My original methods, two versions each**
  - BN-Adapt: v1 replaces the decoder BatchNorm statistics with the DDTI ones; v2 mixes 25% DDTI + 75% TN3K
  - TENT: entropy minimization on LayerNorm/BatchNorm weights; v1 uses test-batch BN statistics, v2 keeps the TN3K ones
  - Mean-Teacher (simplified CoTTA): v1 adapts all weights, v2 only the LayerNorm weights
- **Improved methods**, written after analysing the failures
  - TENT + size prior: entropy + a penalty when the predicted nodule area moves away from a reference
    (**self**: the model's first prediction, **source**: the TN3K average)
  - Mean-Teacher v3: confident pseudo-labels only, strong ultrasound augmentation, faster teacher
  - ActMAD: align the activation statistics on DDTI with the ones saved from TN3K (per **location** or per **channel**)
- **Analysis:** per-image errors, where the shift appears inside the network, and an *oracle* upper bound
  (fine-tuning with DDTI labels, used only to measure what is possible)

## Results (Dice on DDTI)

**Table 1. All methods in one run (full fine-tuning, baseline Dice 0.616)**

"Better / worse" = images whose Dice changed by more than 0.02. "Area / GT" = predicted area / true area
(below 1: masks too small, above 1: too big).

| Method | lr, steps | Dice gain | HD95 (px) | Better / worse | Area / GT | Wilcoxon p |
|---|---|---|---|---|---|---|
| No adaptation | – | – | 32.3 | – | 0.91 | – |
| Flip TTA | – | −0.001 | 33.2 | 125 / 128 | 0.88 | 0.92 |
| BN-Adapt v1 | – | −0.001 | 31.5 | 135 / 183 | 1.15 | 0.075 |
| BN-Adapt v2 | – | +0.003 | 31.9 | 42 / 8 | 0.96 | 0.010 |
| TENT v1 | 1e-4, 1 | −0.002 | 31.3 | 124 / 174 | 1.13 | 0.022 |
| TENT v2 | 1e-4, 1 | **−0.015** | 34.9 | 57 / 119 | 0.81 | <0.001 |
| Mean-Teacher v1 | 1e-4, 1 | +0.003 | 32.6 | 127 / 122 | 0.88 | 0.58 |
| Mean-Teacher v2 | 1e-4, 1 | −0.001 | 33.2 | 126 / 127 | 0.89 | 0.95 |
| TENT + self-prior | 1e-3, 1 | −0.006 | 34.3 | 135 / 157 | 0.78 | 0.083 |
| **TENT + source-prior** | 1e-4, 1 | **+0.006** | 31.9 | **47 / 9** | 0.94 | **<0.001** |
| Mean-Teacher v3 | 3e-3, 3 | −0.010 | 32.0 | 133 / 155 | 0.77 | 0.080 |
| ActMAD (location) | 1e-3, 1 | **−0.026** | 35.0 | 138 / 216 | 1.48 | <0.001 |
| ActMAD (channel) | 1e-3, 1 | **−0.038** | 34.6 | 101 / 222 | 1.39 | <0.001 |

With 12 methods tested, the Bonferroni threshold is p < 0.0042. Only one method passes it *with a gain*:
TENT + source-prior.

**Table 3. LoRA fine-tuning (batch size 16), TTA version 1, baseline Dice 0.606**

| Method | Dice gain | Empty masks |
|---|---|---|
| Flip TTA | −0.002 | 6 |
| BN-Adapt | +0.003 | 2 |
| TENT (norm layers) | +0.001 | 1 |
| **TENT (LoRA weights)** | **−0.163** | **29** |
| Mean-Teacher | +0.000 | 6 |

## Why? Main findings
1. **The original methods barely changed the model.** One pass over DDTI is only ~30 updates, and at lr 1e-4 the
   weights hardly move. Mean-Teacher v2 is almost the same as Flip TTA (126 / 127 vs. 125 / 128 images better / worse).
2. **Entropy minimization shrinks the masks.** TENT v2 made masks smaller (area 0.91 → 0.81) and lost about
   0.015 Dice in all three runs where it was tested. Adapting the LoRA weights with entropy collapsed: 29 empty predictions.
3. **Feature alignment makes the masks too big.** ActMAD hurt with both per-location and per-channel statistics,
   and the predicted area grew to 1.4–1.5× the true area. TN3K nodules are larger than DDTI nodules
   (0.142 of the image in TN3K train vs. 0.089 in DDTI). Forcing DDTI features to look like TN3K features also
   brings in TN3K's nodule size. The shift is not only about how the images look.
4. **The gap can be adapted, but not without labels.** In the oracle experiment, fine-tuning only the norm layers
   *with* DDTI labels gains +0.085 to +0.10 Dice (all weights: +0.12). So the model has room to improve,
   but the unsupervised TTA losses do not find the right direction.
5. **The errors are concentrated in a minority of images.** 133 of 466 images (29%) have Dice < 0.5, and 45 have
   Dice < 0.1 (missed nodule or wrong structure). Calibration is fine: the best threshold adds only +0.004.
6. **A size prior is the only signal that helped consistently.** TENT + source-prior improved Dice in both runs
   (+0.018 and +0.006), and in the final run it changed only 0.25% of pixels, mostly for the better (47 vs. 9 images).
   BN-Adapt v2 gives a smaller (+0.001 to +0.003) but also consistent gain.
7. **Settings chosen on a synthetic shift do not always transfer.** The synthetic shift only changes appearance.
   The setting it chose for Mean-Teacher v3 (lr 3e-3, 3 steps) was worse on DDTI than the default (−0.010 vs. −0.003).

## How to run
Numbers can change slightly between runs (GPU randomness, retraining).

## Limitations
- One model, one source and one target dataset.
- The oracle splits DDTI by image, not by patient, so its upper bound is optimistic.
- The synthetic shift used to choose the settings only imitates appearance changes, not content changes.
- Online TTA results can depend on the order of the test images. The notebook includes a test for this.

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

## Author
**Fatemeh Zare** · ORCID [0009-0008-0709-3090](https://orcid.org/0009-0008-0709-3090)
