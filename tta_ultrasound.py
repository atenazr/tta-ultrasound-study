# %% [markdown]
# # Can test-time adaptation help an ultrasound foundation model on a new dataset?
# ### TinyUSFM fine-tuned on TN3K, tested on DDTI (thyroid nodule segmentation)
#
# A segmentation model trained on images from one hospital often gets worse on images from another hospital
# (different scanner, settings and patients). **Test-time adaptation (TTA)** tries to fix this *during testing*,
# using only the new, unlabeled images.
#
# **Research questions**
# 1. Can TTA methods improve the segmentation of an ultrasound foundation model on an unseen dataset?
# 2. Why do they succeed or fail?
#
# **Setup**
# - Model: **TinyUSFM**, a small ultrasound foundation model (ViT encoder with ~5.5M parameters + FPN decoder)
# - Training data (source): **TN3K**, thyroid nodules
# - Test data (target, never used for training): **DDTI**, thyroid nodules from another hospital and device (466 images)
#
# **Plan**
# 1. Fine-tune TinyUSFM on TN3K.
# 2. Measure the domain gap: Dice on TN3K test vs. Dice on DDTI.
# 3. Choose the settings of the improved TTA methods on a *synthetic* shift of TN3K (so no DDTI labels are used for tuning).
# 4. Run several TTA methods on DDTI and compare them in one table: my original methods (version 1 and 2)
#    and improved methods written after analysing why the original ones did not help.
# 5. Analyse why: did the methods change the predictions, which errors remain, where the shift appears
#    inside the network, and how much adaptation could help in the best case.
#
# **Golden rule of TTA:** during adaptation the model only sees the DDTI *images*. The DDTI *masks* are used
# only to compute the scores, and in one clearly marked "oracle" experiment (Section 12.3).
#
# **Kaggle settings:** GPU T4 (one is enough) · Internet ON (to download TinyUSFM) · *Add Input*: TN3K and DDTI (with masks)

# %% [markdown]
# ## 1. Setup

# %% [code]
import os, sys, copy, time, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.stats import wilcoxon

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader, TensorDataset

device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"      # mixed precision (float16) makes training faster on a T4
print("Device:", device)

# %% [markdown]
# ## 2. Settings
#
# If you don't know the exact folder names, run the next cell first: it prints what is inside `/kaggle/input`.

# %% [code]
# ---------------- Paths (change these to match your Kaggle inputs) ----------------
TN3K_TRAIN_IMG  = "/kaggle/input/datasets/atenazare/dataset/datasets/tn3k/trainval-image"
TN3K_TRAIN_MASK = "/kaggle/input/datasets/atenazare/dataset/datasets/tn3k/trainval-mask"
TN3K_TEST_IMG   = "/kaggle/input/datasets/atenazare/dataset/datasets/tn3k/test-image"
TN3K_TEST_MASK  = "/kaggle/input/datasets/atenazare/dataset/datasets/tn3k/test-mask"
TARGET_IMG      = "/kaggle/input/datasets/atenazare/ddti-segmentation/images"    # DDTI: only for testing / TTA
TARGET_MASK     = "/kaggle/input/datasets/atenazare/ddti-segmentation/masks"

REPO_DIR        = "/kaggle/working/TinyUSFM"
PRETRAINED_CKPT = "/kaggle/working/TinyUSFM/checkpoints/TinyUSFM.pth"
OUT_DIR         = "/kaggle/working"

# ---------------- Fine-tuning ----------------
TRAIN_MODE  = "full"     # "full", "lora" (frozen encoder + LoRA) or "decoder_only" (frozen encoder)
LORA_RANK   = 8
LORA_ALPHA  = 16
IMG_SIZE    = 224        # TinyUSFM was built for 224x224 (fixed position embeddings)
BATCH_SIZE  = 64         # same as the TinyUSFM paper
EPOCHS      = 30
LR          = 1e-4 if TRAIN_MODE == "full" else 1e-3
NUM_WORKERS = 2
SEED        = 42

FINETUNED_CKPT = ""      # if you already trained once, put the .pth path here to skip training
SAVE_PATH = f"{OUT_DIR}/tinyusfm_tn3k_{TRAIN_MODE}.pth"

# ---------------- Test-time adaptation ----------------
TTA_BATCH = 16           # 466 / 16 = about 30 updates in one pass over DDTI
TTA_LR    = 1e-4         # my original methods (v1 and v2), same as in my first experiments
TTA_STEPS = 1            # gradient steps per test batch
EPISODIC  = False        # original TENT: True = reset the model before every batch, False = keep adapting (online)
NEW_TTA_LR = 1e-3        # improved methods: default only, Section 10 picks the lr and steps for each of them
RUN_SETTING_SEARCH = True    # Section 10 (about 5-10 min on a T4). False = use NEW_TTA_LR / TTA_STEPS
N_ORDERS  = 3            # Section 11.3: how many different orders of the DDTI images to test
ORACLE_EPOCHS = 15       # Section 12.3

# %% [code]
# Helper: print the folder structure of /kaggle/input (3 levels deep)
for root, dirs, files in os.walk("/kaggle/input"):
    depth = root.count(os.sep) - 2
    if depth <= 3:
        print("    " * depth + os.path.basename(root) + f"/   ({len(files)} files)")

# %% [markdown]
# ## 3. TinyUSFM code and pretrained weights

# %% [code]
!git clone -q https://github.com/MacDunno/TinyUSFM.git /kaggle/working/TinyUSFM
!pip install -q gdown
!mkdir -p /kaggle/working/TinyUSFM/checkpoints
!gdown "https://drive.google.com/uc?id=1P_wDuU-StALLJEBaymioaYu52CScW-l-" -O /kaggle/working/TinyUSFM/checkpoints/TinyUSFM.pth

# %% [code]
# Newer timm versions moved some layers, so we patch one import line of the official code.
path = f"{REPO_DIR}/model/tinyusfm_seg.py"
code = open(path).read()
old = "from timm.models.vision_transformer import DropPath, Mlp, Attention as BaseAttn"
new = ("try:\n"
       "    from timm.models.vision_transformer import DropPath, Mlp, Attention as BaseAttn\n"
       "except ImportError:\n"
       "    from timm.layers import DropPath, Mlp, Attention as BaseAttn")
if "except ImportError" not in code:
    open(path, "w").write(code.replace(old, new))
    print("Import line patched.")

sys.path.insert(0, REPO_DIR)
from model.tinyusfm_seg import SegmentationModel


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything(SEED)

# %% [markdown]
# ## 4. Data
#
# Images and masks are matched by file name. TN3K masks are saved as JPG, so we threshold them at 127 to get a clean 0/1 mask.
# Normalization is the same ImageNet mean/std as the official TinyUSFM code.
#
# The validation and test sets are small, so we load them **once into memory**. This makes every TTA method much faster.

# %% [code]
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def find_pairs(img_dir, mask_dir):
    """Match each image with the mask that has the same name (ignoring the extension and a '_mask' suffix)."""
    masks = {}
    for f in os.listdir(mask_dir):
        if f.lower().endswith(IMG_EXT):
            masks[os.path.splitext(f)[0].replace("_mask", "")] = os.path.join(mask_dir, f)
    pairs = []
    for f in sorted(os.listdir(img_dir)):
        stem = os.path.splitext(f)[0]
        if f.lower().endswith(IMG_EXT) and stem in masks:
            pairs.append((os.path.join(img_dir, f), masks[stem]))
    print(f"{len(pairs):5d} image/mask pairs  <-  {img_dir}")
    return pairs


class SegDataset(Dataset):
    def __init__(self, pairs, augment=False):
        self.pairs = pairs
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        img_path, mask_path = self.pairs[i]
        img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        mask = Image.open(mask_path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)

        if self.augment:
            if random.random() < 0.5:
                img, mask = TF.hflip(img), TF.hflip(mask)
            if random.random() < 0.5:
                angle = random.uniform(-15, 15)
                img = TF.rotate(img, angle, interpolation=T.InterpolationMode.BILINEAR)
                mask = TF.rotate(mask, angle)          # nearest by default, keeps the mask binary
            if random.random() < 0.5:
                img = TF.adjust_contrast(img, random.uniform(0.7, 1.3))
            if random.random() < 0.5:
                img = TF.adjust_brightness(img, random.uniform(0.8, 1.2))

        x = TF.normalize(TF.to_tensor(img), MEAN, STD)                          # [3, H, W]
        y = torch.from_numpy((np.array(mask) > 127).astype(np.float32))[None]   # [1, H, W]
        return x, y


def load_to_memory(pairs):
    """Read all images once (no augmentation) and keep them as tensors."""
    xs, ys = [], []
    for x, y in DataLoader(SegDataset(pairs), batch_size=64, num_workers=NUM_WORKERS):
        xs.append(x)
        ys.append(y)
    return TensorDataset(torch.cat(xs), torch.cat(ys))


def masks_of(data):
    return data.tensors[1][:, 0] > 0.5           # boolean masks [N, H, W]

# %% [code]
# TN3K: split the official train set into train (85%) / validation (15%). The official test set stays untouched.
all_train = find_pairs(TN3K_TRAIN_IMG, TN3K_TRAIN_MASK)
random.Random(SEED).shuffle(all_train)
n_val = int(0.15 * len(all_train))
val_pairs, train_pairs = all_train[:n_val], all_train[n_val:]
test_pairs = find_pairs(TN3K_TEST_IMG, TN3K_TEST_MASK)

# DDTI: shuffle once with a fixed seed -> every TTA method sees the images in the SAME order
target_pairs = find_pairs(TARGET_IMG, TARGET_MASK)
random.Random(SEED).shuffle(target_pairs)

val_data, test_data, target_data = load_to_memory(val_pairs), load_to_memory(test_pairs), load_to_memory(target_pairs)
val_masks, test_masks, target_masks = masks_of(val_data), masks_of(test_data), masks_of(target_data)

train_loader  = DataLoader(SegDataset(train_pairs, augment=True), batch_size=BATCH_SIZE, shuffle=True,
                           num_workers=NUM_WORKERS, drop_last=True, pin_memory=True)
val_loader    = DataLoader(val_data, batch_size=BATCH_SIZE)
test_loader   = DataLoader(test_data, batch_size=BATCH_SIZE)
target_loader = DataLoader(target_data, batch_size=TTA_BATCH)

print(f"\ntrain {len(train_pairs)} | val {len(val_pairs)} | TN3K test {len(test_pairs)} | DDTI {len(target_pairs)}")

# %% [code]
def to_image(x):
    """Undo the normalization so we can show the image."""
    img = x.permute(1, 2, 0).numpy() * np.array(STD) + np.array(MEAN)
    return img.clip(0, 1)

# A few examples from both datasets. Notice how different they look: this is the domain shift.
fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for row, (name, data) in enumerate([("TN3K", test_data), ("DDTI", target_data)]):
    for col in range(4):
        x, y = data[col]
        axes[row, col].imshow(to_image(x))
        axes[row, col].contour(y[0].numpy(), levels=[0.5], colors="lime", linewidths=1)
        axes[row, col].set_title(name)
        axes[row, col].axis("off")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Model + LoRA
#
# **LoRA in a few lines:** a frozen linear layer computes `W x`. LoRA adds a small trainable path `B(A(x)) * alpha / r`,
# where `A` maps 192 → r and `B` maps r → output size. `B` starts at zero, so at the beginning the model is exactly the pretrained one.
# We add LoRA to the attention layers (`qkv` and `proj`) of all 12 encoder blocks.

# %% [code]
class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base                                      # the original (frozen) layer
        self.lora_A = nn.Linear(base.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, base.out_features, bias=False)
        nn.init.zeros_(self.lora_B.weight)                    # start as "no change"
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(x)) * self.scale


def build_model(mode, load_pretrained=True):
    model = SegmentationModel(num_classes=2)     # binary -> 1 output channel (logits for "nodule")

    if load_pretrained:
        ckpt = torch.load(PRETRAINED_CKPT, map_location="cpu")
        if "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        # same renaming as the official loader: "model.xxx" -> "backbone.xxx"
        weights = {k.replace("model.", "backbone.", 1): v for k, v in ckpt.items() if k.startswith("model.")}
        result = model.load_state_dict(weights, strict=False)
        missing = [k for k in result.missing_keys if k.startswith("backbone.")]
        if missing:
            print("WARNING: some encoder weights were not loaded:", missing[:5])

    # 1) freeze everything
    for p in model.parameters():
        p.requires_grad = False

    # 2) add LoRA (new layers are trainable by default)
    if mode == "lora":
        for blk in model.backbone.blocks:
            blk.attn.qkv = LoRALinear(blk.attn.qkv, LORA_RANK, LORA_ALPHA)
            blk.attn.proj = LoRALinear(blk.attn.proj, LORA_RANK, LORA_ALPHA)

    # 3) unfreeze what we want to train
    if mode == "full":
        for p in model.parameters():
            p.requires_grad = True
    else:
        # the decoder is NOT pretrained, so it is always trained
        for p in list(model.neck.parameters()) + list(model.decode_head.parameters()):
            p.requires_grad = True

    return model.to(device)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {trainable:,} / {total:,}  ({100 * trainable / total:.1f}%)")


model = build_model(TRAIN_MODE)
count_params(model)
with torch.no_grad():
    print("Output shape:", tuple(model(torch.randn(2, 3, IMG_SIZE, IMG_SIZE, device=device)).shape),
          "(expected: (2, 1, 224, 224))")

# %% [markdown]
# ## 6. Loss and metrics
#
# - **Loss** = BCE + Dice loss (Dice loss helps when the nodule is small compared to the background).
# - **Metrics** (per image, then averaged): Dice, IoU, HD95 (in pixels, at 224×224).
# - **Empty preds** = number of images where the model predicted *nothing*. Watch this during TTA: entropy
#   minimization can "cheat" by predicting all background with high confidence.

# %% [code]
bce = nn.BCEWithLogitsLoss()

def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    total = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1 - (2 * inter + eps) / (total + eps)).mean()

def seg_loss(logits, target):
    return bce(logits, target) + dice_loss(logits, target)


def hd95(pred, gt):
    """95% Hausdorff distance between two boolean masks (in pixels)."""
    if pred.sum() == 0 and gt.sum() == 0:
        return 0.0
    if pred.sum() == 0 or gt.sum() == 0:
        return float(IMG_SIZE)         # same penalty as the official TinyUSFM code
    pred_edge = pred ^ binary_erosion(pred)
    gt_edge = gt ^ binary_erosion(gt)
    distances = np.concatenate([distance_transform_edt(~gt_edge)[pred_edge],
                                distance_transform_edt(~pred_edge)[gt_edge]])
    return np.percentile(distances, 95)


def compute_metrics(preds, masks, with_hd=True):
    """preds, masks: boolean tensors of shape [N, H, W]."""
    dices, ious, hds, empty = [], [], [], 0
    for p, g in zip(preds.numpy(), masks.numpy()):
        inter, total, union = (p & g).sum(), p.sum() + g.sum(), (p | g).sum()
        dices.append(1.0 if total == 0 else 2 * inter / total)
        ious.append(1.0 if union == 0 else inter / union)
        empty += int(p.sum() == 0)
        if with_hd:
            hds.append(hd95(p, g))
    res = {"Dice": np.mean(dices), "Dice std": np.std(dices), "IoU": np.mean(ious)}
    if with_hd:
        res["HD95"] = np.mean(hds)
    res["Empty preds"] = empty
    return res


def dice_per_image(preds, masks):
    """One Dice value per image (numpy array). Needed for the paired statistical test."""
    p, g = preds.flatten(1).float(), masks.flatten(1).float()
    inter, total = (p * g).sum(1), p.sum(1) + g.sum(1)
    return torch.where(total > 0, 2 * inter / total.clamp(min=1), torch.ones_like(total)).numpy()


@torch.no_grad()
def predict(model, x, flip=False):
    """Probabilities for a batch. flip=True averages with the horizontally flipped image."""
    p = torch.sigmoid(model(x))
    if flip:
        p_flip = torch.sigmoid(model(torch.flip(x, dims=[3])))
        p = (p + torch.flip(p_flip, dims=[3])) / 2
    return p


def predict_loader(model, loader, flip=False):
    model.eval()
    return torch.cat([(predict(model, x.to(device), flip) > 0.5).squeeze(1).cpu() for x, _ in loader])

# %% [markdown]
# ## 7. Fine-tuning on TN3K
#
# We keep the checkpoint with the best **validation** Dice (TN3K val split). The TN3K test set and DDTI are not used here.

# %% [code]
def train_model():
    seed_everything(SEED)
    model = build_model(TRAIN_MODE)
    count_params(model)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler(enabled=use_amp)

    best_dice, history = 0.0, []
    for epoch in range(EPOCHS):
        start = time.time()
        model.train()
        losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = seg_loss(logits.float(), y)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        scheduler.step()

        val_dice = compute_metrics(predict_loader(model, val_loader), val_masks, with_hd=False)["Dice"]
        history.append({"epoch": epoch + 1, "loss": np.mean(losses), "val_dice": val_dice})
        msg = f"Epoch {epoch+1:02d}/{EPOCHS} | loss {np.mean(losses):.4f} | val Dice {val_dice:.4f} | {time.time()-start:.0f}s"
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), SAVE_PATH)
            msg += "  <- saved"
        print(msg)

    print(f"\nBest val Dice: {best_dice:.4f}  (saved to {SAVE_PATH})")
    return pd.DataFrame(history)


if FINETUNED_CKPT == "":
    history = train_model()
    FINETUNED_CKPT = SAVE_PATH
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(history["epoch"], history["loss"]);     ax[0].set_title("Train loss")
    ax[1].plot(history["epoch"], history["val_dice"]); ax[1].set_title("Validation Dice (TN3K)")
    for a in ax:
        a.set_xlabel("epoch")
    plt.show()
else:
    print("Skipping training, using:", FINETUNED_CKPT)

# %% [code]
finetuned_state = torch.load(FINETUNED_CKPT, map_location=device)

def load_finetuned():
    """A fresh copy of the fine-tuned model. Every TTA method starts from this."""
    model = build_model(TRAIN_MODE, load_pretrained=False)
    model.load_state_dict(finetuned_state)
    return model

# %% [markdown]
# ## 8. The domain gap (no adaptation yet)
#
# Same model, two test sets. The drop from TN3K test to DDTI is the problem TTA tries to reduce.

# %% [code]
model = load_finetuned()
gap = pd.DataFrame(
    [compute_metrics(predict_loader(model, test_loader), test_masks),
     compute_metrics(predict_loader(model, target_loader), target_masks)],
    index=["TN3K test (seen domain)", "DDTI (unseen domain)"],
)
gap.round(4)

# %% [markdown]
# ## 9. Test-time adaptation methods
#
# All methods start from the same fine-tuned model and see the DDTI images in the same order, one batch at a time
# (**online TTA**: adapt on a batch, predict that batch, move on).
#
# The methods come in two groups:
# - **My original methods (version 1 and version 2)**, exactly as in my first experiments, with
#   `TTA_LR = 1e-4` and `TTA_STEPS = 1` (Section 9.1).
# - **Improved methods**, written after analysing why the original ones did not help (Sections 9.2–9.4).
#   Their learning rate and number of steps are chosen in Section 10, without DDTI labels.
#
# | Method | What it changes | Idea |
# |---|---|---|
# | **No adaptation** | nothing | baseline |
# | **Flip TTA** | nothing (only the input) | average the prediction of the image and its horizontal flip. This is test-time *augmentation*, a cheap baseline |
# | **BN-Adapt v1** | BatchNorm statistics | replace the BN mean/variance with the ones of the DDTI images. The encoder uses LayerNorm (no statistics), so only the 8 BN layers of the decoder change. Note: it looks at all DDTI images before predicting |
# | **BN-Adapt v2** | BatchNorm statistics | same, but mix 25% DDTI + 75% TN3K statistics |
# | **TENT v1** | LayerNorm + BatchNorm scale/shift | minimize the entropy of the predictions (make the model more confident). BN uses the statistics of the current test batch |
# | **TENT v2** | LayerNorm + BatchNorm scale/shift | same, but BN keeps the TN3K statistics |
# | **Mean-Teacher v1** (simplified CoTTA) | all weights | a "teacher" (slow moving average of the student) makes flip-averaged pseudo-labels; the "student" learns them from a slightly augmented image. 1% of the weights is reset to the original values each step to avoid drifting away |
# | **Mean-Teacher v2** | LayerNorm scale/shift | same as v1, but only the LayerNorm weights are adapted |
# | **TENT v2 (LoRA)** | only the LoRA weights | TENT v2, but adapting the LoRA adapters we trained (only when `TRAIN_MODE = "lora"`) |
# | **TENT + size prior** (improved) | LayerNorm + BatchNorm scale/shift | entropy + a penalty when the predicted nodule area moves away from a reference: the model's own first prediction (**self**) or the TN3K average (**source**). Without it, entropy can be lowered by simply shrinking the masks |
# | **Mean-Teacher v3** (improved) | LayerNorm + BatchNorm scale/shift | the teacher averages 4 views of the image, only confident pixels become labels, the student sees a *strongly* augmented image, and the teacher follows faster (ema 0.95 instead of 0.99) |
# | **ActMAD** (improved) | LayerNorm + BatchNorm scale/shift | make the mean/variance of the activations on DDTI match the ones saved from TN3K, in all 12 encoder blocks and 8 decoder blocks. **location** = one value per position and channel (as in the paper), **channel** = one value per channel |
#
# ### 9.1 My original methods (version 1 and version 2)

# %% [code]
def bn_adapt(model, loader, version=2, alpha=0.25):
    """Recompute the BatchNorm statistics on the DDTI images (no labels used).
    version 1: use only the DDTI statistics
    version 2: mix them with the TN3K statistics: alpha * DDTI + (1 - alpha) * TN3K"""
    if version == 1:
        alpha = 1.0
    model.eval()
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    source_stats = {m: (m.running_mean.clone(), m.running_var.clone()) for m in bn_layers}

    for m in bn_layers:
        m.reset_running_stats()
        m.momentum = None        # None = simple average over all batches
        m.train()
    with torch.no_grad():
        for x, _ in loader:
            model(x.to(device))

    for m in bn_layers:
        source_mean, source_var = source_stats[m]
        m.running_mean.copy_((1 - alpha) * source_mean + alpha * m.running_mean)
        m.running_var.copy_((1 - alpha) * source_var + alpha * m.running_var)
        m.eval()
    return predict_loader(model, loader)


def entropy_loss(logits):
    p = torch.sigmoid(logits)
    ent = -(p * torch.log(p + 1e-6) + (1 - p) * torch.log(1 - p + 1e-6))
    return ent.mean()


def tent(model, loader, which="norm", version=2, lr=1e-4, steps=1):
    """TENT: minimize the entropy of the predictions.
    version 1: BN layers use the statistics of the current test batch (BN in train mode)
    version 2: BN layers keep the TN3K statistics (BN in eval mode)"""
    model.eval()                          # dropout / drop-path OFF
    for p in model.parameters():
        p.requires_grad = False

    if which == "norm":                   # classic TENT: only the normalization layers
        for m in model.modules():
            if isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
                m.weight.requires_grad = True
                m.bias.requires_grad = True
            if version == 1 and isinstance(m, nn.BatchNorm2d):
                m.train()                 # BN uses the statistics of the current test batch
    elif which == "lora":                 # only the LoRA adapters
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.requires_grad = True

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)
    start_state = copy.deepcopy(model.state_dict())

    preds = []
    for x, _ in loader:                   # the masks are NOT used
        x = x.to(device)
        if EPISODIC:
            model.load_state_dict(start_state)
            optimizer = torch.optim.Adam(params, lr=lr)

        for _ in range(steps):
            loss = entropy_loss(model(x))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            p = torch.sigmoid(model(x))
        preds.append((p > 0.5).squeeze(1).cpu())
    return torch.cat(preds)


def weak_augment(x):
    """Random contrast change + a bit of noise, applied to the normalized image."""
    contrast = torch.empty(x.size(0), 1, 1, 1, device=x.device).uniform_(0.8, 1.2)
    return x * contrast + 0.05 * torch.randn_like(x)


def mean_teacher(model, loader, version=2, lr=1e-4, steps=1, ema=0.99, restore_p=0.01):
    """Simplified CoTTA.
    version 1: adapt all weights
    version 2: adapt only the LayerNorm weights"""
    student = model
    student.eval()                        # BN uses the source statistics, dropout OFF
    for p in student.parameters():
        p.requires_grad = (version == 1)
    if version == 2:
        for m in student.modules():
            if isinstance(m, nn.LayerNorm):
                m.weight.requires_grad = True
                m.bias.requires_grad = True

    teacher = copy.deepcopy(student)
    for p in teacher.parameters():
        p.requires_grad = False
    source = copy.deepcopy(student.state_dict())     # original weights, for the "restore" step
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)

    preds = []
    for x, _ in loader:                   # the masks are NOT used
        x = x.to(device)
        pseudo = predict(teacher, x, flip=True)       # soft pseudo-label from the teacher

        for _ in range(steps):
            loss = F.binary_cross_entropy_with_logits(student(weak_augment(x)), pseudo)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            # teacher = slow moving average of the student
            for pt, ps in zip(teacher.parameters(), student.parameters()):
                pt.mul_(ema).add_(ps, alpha=1 - ema)
            # stochastic restore: put back a random 1% of the original weights
            for name, p in student.named_parameters():
                mask = (torch.rand_like(p) < restore_p).float()
                p.copy_(source[name] * mask + p * (1 - mask))

        preds.append((predict(teacher, x, flip=True) > 0.5).squeeze(1).cpu())
    return torch.cat(preds)

# %% [markdown]
# ### 9.2 Helpers for the improved methods

# %% [code]
def select_params(model, which):
    """Freeze all weights, then unfreeze one group and return it.
    "norm": LayerNorm + BatchNorm scale/shift | "lora": LoRA adapters | "decoder": neck + head | "all": everything"""
    for p in model.parameters():
        p.requires_grad = False
    if which == "norm":
        for m in model.modules():
            if isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
                m.weight.requires_grad = True
                m.bias.requires_grad = True
    for name, p in model.named_parameters():
        if which == "all" or (which == "lora" and "lora_" in name) \
                or (which == "decoder" and name.startswith(("neck.", "decode_head."))):
            p.requires_grad = True
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(params) > 0, f"nothing to adapt for '{which}' (LoRA needs TRAIN_MODE = 'lora')"
    return params


def run_tta(loader, adapt_step, predict_batch):
    """The online TTA loop of the improved methods: adapt on a batch, then predict that batch."""
    preds = []
    for x, _ in loader:                     # the masks are NOT used
        x = x.to(device)
        if len(x) >= TTA_BATCH // 2:        # skip the update on a tiny last batch (466 % 16 = 2 images)
            adapt_step(x)
        preds.append((predict_batch(x) > 0.5).squeeze(1).cpu())
    return torch.cat(preds)


MEAN_T = torch.tensor(MEAN).view(1, 3, 1, 1)
STD_T = torch.tensor(STD).view(1, 3, 1, 1)

def denorm(x):                              # normalized tensor -> image in [0, 1]
    return (x * STD_T.to(x.device) + MEAN_T.to(x.device)).clamp(0, 1)

def renorm(img):                            # image in [0, 1] -> normalized tensor
    return (img.clamp(0, 1) - MEAN_T.to(img.device)) / STD_T.to(img.device)


def strong_augment(x):
    """Random changes that a different scanner could cause: gain curve (gamma), contrast, brightness,
    speckle noise and blur. No flips or rotations, so the pseudo-labels stay aligned with the image."""
    n = x.size(0)
    def rand(lo, hi):
        return torch.empty(n, 1, 1, 1, device=x.device).uniform_(lo, hi)
    img = denorm(x).clamp_min(1e-6) ** rand(0.6, 1.6)                      # gamma
    mean = img.mean(dim=(1, 2, 3), keepdim=True)
    img = (img - mean) * rand(0.7, 1.3) + mean + rand(-0.1, 0.1)           # contrast + brightness
    img = img * (1 + 0.15 * torch.randn_like(img[:, :1]))                  # speckle (same on the 3 channels)
    if random.random() < 0.5:
        img = TF.gaussian_blur(img, kernel_size=5, sigma=random.uniform(0.3, 1.3))
    return renorm(img)

# %% [markdown]
# ### 9.3 TENT + size prior, and Mean-Teacher v3

# %% [code]
def kl_area(t, q, eps=1e-6):
    """How different two nodule areas are (KL divergence between two 'foreground fractions')."""
    t, q = t.clamp(eps, 1 - eps), q.clamp(eps, 1 - eps)
    return t * torch.log(t / q) + (1 - t) * torch.log((1 - t) / (1 - q))


def tent_size_prior(model, loader, prior="source", lam=1.0, lr=1e-3, steps=1):
    """TENT v2 + a size prior, so the masks cannot simply shrink.
    prior="self":   keep each image's predicted nodule area close to what the original model predicted
    prior="source": keep the batch's nodule area close to the TN3K average (SOURCE_RATIO, Section 9.4)"""
    frozen = copy.deepcopy(model).eval() if prior == "self" else None
    params = select_params(model, "norm")
    model.eval()                          # dropout / drop-path OFF, BN keeps the TN3K statistics
    optimizer = torch.optim.Adam(params, lr=lr)

    def adapt_step(x):
        if prior == "self":
            with torch.no_grad():
                start_area = torch.sigmoid(frozen(x)).mean(dim=(1, 2, 3))
        for _ in range(steps):
            logits = model(x)
            area = torch.sigmoid(logits).mean(dim=(1, 2, 3))   # predicted nodule area per image
            loss = entropy_loss(logits)
            if prior == "self":
                loss = loss + lam * kl_area(start_area, area).mean()
            else:
                loss = loss + lam * kl_area(torch.tensor(SOURCE_RATIO, device=x.device), area.mean())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return run_tta(loader, adapt_step, lambda x: predict(model, x))


@torch.no_grad()
def teacher_predict(teacher, x):
    """Average of 4 views: original, horizontal flip (flipped back), darker and brighter (gamma)."""
    img = denorm(x).clamp_min(1e-6)
    views = [x, torch.flip(x, dims=[3]), renorm(img ** 1.25), renorm(img ** 0.8)]
    probs = [torch.sigmoid(teacher(v)) for v in views]
    probs[1] = torch.flip(probs[1], dims=[3])
    return torch.stack(probs).mean(0)


def mean_teacher_v3(model, loader, lr=1e-3, steps=1, ema=0.95, conf=0.8):
    student = model
    params = select_params(student, "norm")
    student.eval()                        # dropout OFF, BN keeps the TN3K statistics
    teacher = copy.deepcopy(student)
    for p in teacher.parameters():
        p.requires_grad = False
    optimizer = torch.optim.Adam(params, lr=lr)

    def adapt_step(x):
        p_teacher = teacher_predict(teacher, x)
        label = (p_teacher > 0.5).float()
        sure = ((p_teacher > conf) | (p_teacher < 1 - conf)).float()     # only confident pixels count
        for _ in range(steps):
            logits = student(strong_augment(x))
            bce_loss = (F.binary_cross_entropy_with_logits(logits, label, reduction="none") * sure).sum() / sure.sum().clamp(min=1)
            p, t = torch.sigmoid(logits) * sure, label * sure
            dice = 1 - (2 * (p * t).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + t.sum((1, 2, 3)) + 1)
            loss = bce_loss + dice.mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():             # teacher = slow moving average of the student
            for pt, ps in zip(teacher.parameters(), student.parameters()):
                pt.mul_(ema).add_(ps, alpha=1 - ema)

    return run_tta(loader, adapt_step, lambda x: predict(teacher, x, flip=True))

# %% [markdown]
# ### 9.4 ActMAD (feature alignment) and the TN3K summary
#
# Two improved methods need a small summary of the training data, computed **once before deployment**:
# the average nodule area (TENT + source prior) and the mean/variance of the activations (ActMAD).
# No TN3K images are needed at test time. (This is the usual assumption of ActMAD, and slightly
# stronger than "only the model".)

# %% [code]
def get_layers(model):
    """The 12 encoder blocks (their outputs feed the decoder) + the 8 conv blocks of the decoder."""
    head = model.decode_head
    return list(model.backbone.blocks) + list(head.lateral_convs) + list(head.fpn_convs)

LAYER_NAMES = [f"enc {i}" for i in range(12)] + [f"dec lat {i}" for i in range(4)] + [f"dec fpn {i}" for i in range(4)]


def add_hooks(layers):
    """Save the output of each layer in a list during every forward pass."""
    outputs = [None] * len(layers)
    def make_hook(i):
        def hook(module, inp, out):
            outputs[i] = out
        return hook
    handles = [layer.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]
    return outputs, handles


def stat_dims(x, mode):
    if mode == "location":
        return (0,)                                   # one mean/var per position and channel
    return (0, 1) if x.dim() == 3 else (0, 2, 3)      # one mean/var per channel


@torch.no_grad()
def activation_stats(model, loader, mode="location"):
    """Mean and variance of every layer's output over a whole dataset."""
    model.eval()
    outputs, handles = add_hooks(get_layers(model))
    sums = None
    for x, _ in loader:
        model(x.to(device))
        if sums is None:
            sums = [[0, 0, 0] for _ in outputs]
        for s, out in zip(sums, outputs):
            out = out.double()
            s1 = out.sum(dim=stat_dims(out, mode))
            s[0] += out.numel() // s1.numel()        # how many values were summed
            s[1] = s[1] + s1
            s[2] = s[2] + (out ** 2).sum(dim=stat_dims(out, mode))
    for h in handles:
        h.remove()
    stats = []
    for n, s1, s2 in sums:
        mean = s1 / n
        stats.append((mean.float(), (s2 / n - mean ** 2).clamp(min=0).float()))
    return stats


def actmad_loss(outputs, source_stats, mode):
    """Distance between the batch statistics and the TN3K statistics, averaged over layers.
    Each layer is divided by its own scale, so the big late layers don't dominate."""
    loss = 0
    for out, (mean_s, var_s) in zip(outputs, source_stats):
        dims = stat_dims(out, mode)
        mean_t, var_t = out.mean(dim=dims), out.var(dim=dims, unbiased=False)
        scale = var_s.mean()
        loss = loss + (mean_t - mean_s).abs().mean() / scale.sqrt() + (var_t - var_s).abs().mean() / scale
    return loss / len(outputs)


def actmad(model, loader, mode="location", lr=1e-3, steps=1):
    params = select_params(model, "norm")
    model.eval()
    optimizer = torch.optim.Adam(params, lr=lr)
    outputs, handles = add_hooks(get_layers(model))

    def adapt_step(x):
        for _ in range(steps):
            model(x)                                  # the hooks fill `outputs`
            loss = actmad_loss(outputs, SOURCE_STATS[mode], mode)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    preds = run_tta(loader, adapt_step, lambda x: predict(model, x))
    for h in handles:
        h.remove()
    return preds

# %% [code]
# The TN3K summary: computed from TN3K *training* images, without augmentation
source_loader = DataLoader(SegDataset(train_pairs), batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
model = load_finetuned()
SOURCE_STATS = {"location": activation_stats(model, source_loader, "location"),
                "channel": activation_stats(model, source_loader, "channel")}
SOURCE_RATIO = float(np.mean([(np.array(Image.open(m).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)) > 127).mean()
                              for _, m in train_pairs]))       # only the masks are read
print(f"Saved statistics of {len(SOURCE_STATS['location'])} layers | average nodule area in TN3K train: {SOURCE_RATIO:.3f}")

# %% [markdown]
# ### 9.5 All methods in one place
#
# Every method is a function `(model, loader) -> predictions`.
# My original methods use `TTA_LR` and `TTA_STEPS` from the settings. The improved methods read their
# learning rate and steps from `SETTINGS`, which Section 10 fills in.

# %% [code]
methods = {
    # baselines
    "No adaptation":       lambda m, loader: predict_loader(m, loader),
    "Flip TTA":            lambda m, loader: predict_loader(m, loader, flip=True),
    # my original methods (version 1 and version 2)
    "BN-Adapt v1":         lambda m, loader: bn_adapt(m, loader, version=1),
    "BN-Adapt v2":         lambda m, loader: bn_adapt(m, loader, version=2),
    "TENT v1":             lambda m, loader: tent(m, loader, version=1, lr=TTA_LR, steps=TTA_STEPS),
    "TENT v2":             lambda m, loader: tent(m, loader, version=2, lr=TTA_LR, steps=TTA_STEPS),
    "Mean-Teacher v1":     lambda m, loader: mean_teacher(m, loader, version=1, lr=TTA_LR, steps=TTA_STEPS),
    "Mean-Teacher v2":     lambda m, loader: mean_teacher(m, loader, version=2, lr=TTA_LR, steps=TTA_STEPS),
    # improved methods
    "TENT + self-prior":   lambda m, loader: tent_size_prior(m, loader, prior="self", **SETTINGS["TENT + self-prior"]),
    "TENT + source-prior": lambda m, loader: tent_size_prior(m, loader, prior="source", **SETTINGS["TENT + source-prior"]),
    "Mean-Teacher v3":     lambda m, loader: mean_teacher_v3(m, loader, **SETTINGS["Mean-Teacher v3"]),
    "ActMAD (location)":   lambda m, loader: actmad(m, loader, mode="location", **SETTINGS["ActMAD (location)"]),
    "ActMAD (channel)":    lambda m, loader: actmad(m, loader, mode="channel", **SETTINGS["ActMAD (channel)"]),
}
if TRAIN_MODE == "lora":
    methods["TENT v2 (LoRA)"] = lambda m, loader: tent(m, loader, which="lora", version=2, lr=TTA_LR, steps=TTA_STEPS)

improved = ["TENT + self-prior", "TENT + source-prior", "Mean-Teacher v3", "ActMAD (location)", "ActMAD (channel)"]
SETTINGS = {name: {"lr": NEW_TTA_LR, "steps": TTA_STEPS} for name in improved}

# methods whose result can depend on the order of the test images (Section 11.3)
order_dependent = [name for name in methods if name.startswith(("TENT", "Mean-Teacher", "ActMAD"))]

# %% [markdown]
# ## 10. Choosing the TTA settings without DDTI labels
#
# TTA methods are sensitive to the learning rate and the number of steps. If we picked them by looking at the
# DDTI Dice, we would be using the DDTI labels for tuning, which is not allowed in real TTA.
# (My original methods keep their original settings, `TTA_LR` and `TTA_STEPS`, so their results stay comparable
# with my first experiments.)
#
# For the improved methods we make a **synthetic new domain** from the TN3K validation images: the same "other scanner" look
# for every image (different gain curve, lower contrast, more speckle, blur). We know its labels, so we can try
# settings on it, keep the best one for each method, and then run each method on DDTI **once**.
#
# Limitation: the synthetic shift only changes how the images *look*. It cannot copy content differences
# (for example, smaller nodules), so it is only an approximation of the real shift.

# %% [code]
def fixed_shift(x, gamma=1.4, contrast=0.75, speckle=0.2, blur=1.0, seed=0):
    """The same 'scanner change' for every image (plus random speckle with a fixed seed)."""
    g = torch.Generator().manual_seed(seed)
    img = denorm(x).clamp_min(1e-6) ** gamma
    mean = img.mean(dim=(1, 2, 3), keepdim=True)
    img = (img - mean) * contrast + mean
    img = img * (1 + speckle * torch.randn(img[:, :1].shape, generator=g))
    img = TF.gaussian_blur(img, kernel_size=5, sigma=blur)
    return renorm(img)


shift_data = TensorDataset(fixed_shift(val_data.tensors[0]), val_data.tensors[1])
shift_loader = DataLoader(shift_data, batch_size=TTA_BATCH)
shift_masks = masks_of(shift_data)

model = load_finetuned()
print("No adaptation | TN3K val:", round(dice_per_image(predict_loader(model, val_loader), val_masks).mean(), 4),
      "| shifted TN3K val:", round(dice_per_image(predict_loader(model, shift_loader), shift_masks).mean(), 4))
# If the shifted Dice is not clearly lower, make the shift stronger (e.g. gamma=1.8, contrast=0.6, speckle=0.3).

# %% [code]
if RUN_SETTING_SEARCH:
    rows = []
    for name in improved:
        for lr in [1e-4, 1e-3, 3e-3]:
            for steps in [1, 3]:
                SETTINGS[name] = {"lr": lr, "steps": steps}
                seed_everything(SEED)
                preds = methods[name](load_finetuned(), shift_loader)
                rows.append({"Method": name, "lr": lr, "steps": steps,
                             "Dice (shifted val)": dice_per_image(preds, shift_masks).mean(),
                             "Empty preds": int((preds.flatten(1).sum(1) == 0).sum())})
        print(f"{name:20s} done")

    search = pd.DataFrame(rows)
    for name, group in search.groupby("Method"):
        best = group.loc[group["Dice (shifted val)"].idxmax()]
        SETTINGS[name] = {"lr": float(best["lr"]), "steps": int(best["steps"])}
    search.to_csv(f"{OUT_DIR}/setting_search_{TRAIN_MODE}.csv", index=False)

pd.DataFrame(SETTINGS).T

# %% [markdown]
# ## 11. Results on DDTI
#
# ### 11.1 Main table
#
# Besides Dice, IoU and HD95, the table shows *how much* each method changed the predictions:
# - **Changed pixels (%)**: pixels whose label differs from "No adaptation". Close to 0 → the method did almost nothing.
# - **Better / Worse images**: images whose Dice went up / down by more than 0.02.
# - **Area / GT area**: total predicted area divided by total true area. Below 1 → masks too small overall.
# - **Wilcoxon p**: paired test of the per-image Dice against "No adaptation". We test more than 10 methods,
#   so treat p values between 0.01 and 0.05 with care.

# %% [code]
results, all_preds = [], {}
for name, run in methods.items():          # "No adaptation" is first, so the others can be compared with it
    seed_everything(SEED)
    model = load_finetuned()
    start = time.time()
    preds = run(model, target_loader)
    res = compute_metrics(preds, target_masks)
    res["Time (s)"] = round(time.time() - start, 1)

    d = dice_per_image(preds, target_masks)
    if name == "No adaptation":
        base_preds, base_dice = preds, d
    res["Changed pixels (%)"] = 100 * (preds ^ base_preds).float().mean().item()
    res["Better images"] = int((d > base_dice + 0.02).sum())
    res["Worse images"] = int((d < base_dice - 0.02).sum())
    res["Area / GT area"] = preds.sum().item() / target_masks.sum().item()
    res["Wilcoxon p"] = 1.0 if np.allclose(d, base_dice) else wilcoxon(d, base_dice).pvalue

    results.append({"Method": name, **res})
    all_preds[name] = preds
    print(f"{name:20s} Dice {res['Dice']:.4f} | HD95 {res['HD95']:6.2f} | empty {res['Empty preds']:3d} | "
          f"changed {res['Changed pixels (%)']:5.2f}% | p {res['Wilcoxon p']:.3g} | {res['Time (s)']}s")

df = pd.DataFrame(results).set_index("Method")
df.insert(1, "Dice gain", df["Dice"] - df.loc["No adaptation", "Dice"])
df.to_csv(f"{OUT_DIR}/tta_results_{TRAIN_MODE}.csv")
df.round(4)

# %% [code]
# My original Mean-Teacher (v1, v2) predicts with a flip-averaged teacher that changes very slowly.
# Is it more than Flip TTA? Close to 0% -> it is basically Flip TTA.
for name in ["Mean-Teacher v1", "Mean-Teacher v2"]:
    diff = 100 * (all_preds[name] ^ all_preds["Flip TTA"]).float().mean().item()
    print(f"{name} vs Flip TTA: {diff:.3f}% of pixels differ")

# %% [markdown]
# ### 11.2 Figures

# %% [code]
# gray = baselines, orange = my original methods (v1, v2), blue = improved methods
colors = ["gray" if name in ("No adaptation", "Flip TTA") else "tab:blue" if name in improved else "tab:orange"
          for name in df.index]
plt.figure(figsize=(8, 5.5))
plt.barh(df.index[::-1], df["Dice"][::-1], color=colors[::-1])
plt.axvline(df.loc["No adaptation", "Dice"], color="gray", linestyle="--", linewidth=1, label="No adaptation")
plt.axvline(gap.iloc[0]["Dice"], color="green", linestyle=":", linewidth=1, label="TN3K test (seen domain)")
plt.xlabel("Dice on DDTI")
plt.title(f"TTA on DDTI  (fine-tuning: {TRAIN_MODE})")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# %% [code]
# Per image: which images does the best method help, and which does it hurt?
best = df.drop("No adaptation")["Dice"].idxmax()
best_dice = dice_per_image(all_preds[best], target_masks)
plt.figure(figsize=(4.5, 4.5))
plt.scatter(base_dice, best_dice, s=8, alpha=0.6)
plt.plot([0, 1], [0, 1], color="gray", linewidth=1)
plt.xlabel("Dice, no adaptation"); plt.ylabel(f"Dice, {best}")
plt.title("Each dot is one DDTI image\n(above the line = improved)")
plt.tight_layout()
plt.show()

# %% [code]
# Some predictions: ground truth vs. no adaptation vs. the best TTA method
fig, axes = plt.subplots(4, 3, figsize=(10, 13))
for row in range(4):
    x, y = target_data[row]
    for col, (title, mask) in enumerate([("Ground truth", y[0].numpy() > 0.5),
                                         ("No adaptation", all_preds["No adaptation"][row].numpy()),
                                         (best, all_preds[best][row].numpy())]):
        axes[row, col].imshow(to_image(x))
        if mask.any():
            axes[row, col].contour(mask.astype(float), levels=[0.5], colors="red" if col else "lime", linewidths=1)
        axes[row, col].set_title(title)
        axes[row, col].axis("off")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 11.3 Does the order of the test images matter?
#
# Online TTA changes the model batch after batch, so the result can depend on the order of the images.
# We repeat these methods with `N_ORDERS` different orders and report the mean ± std of the Dice gain.
# (No adaptation, Flip TTA and BN-Adapt do not depend on the order.)

# %% [code]
X, Y = target_data.tensors
order_rows = []
for k in range(N_ORDERS):
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(k))
    loader_k = DataLoader(TensorDataset(X[perm], Y[perm]), batch_size=TTA_BATCH)
    masks_k = Y[perm][:, 0] > 0.5
    for name in order_dependent:
        seed_everything(SEED)
        preds = methods[name](load_finetuned(), loader_k)
        gain = dice_per_image(preds, masks_k).mean() - df.loc["No adaptation", "Dice"]
        order_rows.append({"Method": name, "order": k, "Dice gain": gain})

orders = pd.DataFrame(order_rows).groupby("Method")["Dice gain"].agg(["mean", "std", "min", "max"])
orders.round(4)

# %% [markdown]
# ## 12. Why does TTA succeed or fail?
#
# ### 12.1 What kind of errors does the model make on DDTI?
#
# If most errors are *missed nodules* (Dice close to 0), boundary-refining methods like TENT cannot fix them.
# If masks are systematically too small or too big, a size prior or another threshold could help.

# %% [code]
bins = [0, 0.1, 0.5, 0.8, 1.01]
labels = ["< 0.1 (missed / wrong structure)", "0.1 - 0.5", "0.5 - 0.8", ">= 0.8 (good)"]
print("Per-image Dice on DDTI, no adaptation:")
print(pd.cut(base_dice, bins, right=False, labels=labels).value_counts().reindex(labels).to_string(), "\n")

pred_area = base_preds.flatten(1).sum(1).float()
true_area = target_masks.flatten(1).sum(1).float()
ratio = (pred_area / true_area.clamp(min=1)).numpy()
print(f"Predicted / true area per image: median {np.median(ratio):.2f} | "
      f"too small (<0.8): {(ratio < 0.8).mean():.0%} | too big (>1.25): {(ratio > 1.25).mean():.0%}")
print(f"Average nodule area (fraction of the image): TN3K train {SOURCE_RATIO:.3f} | "
      f"TN3K test {test_masks.float().mean():.3f} | DDTI {target_masks.float().mean():.3f}\n")

# Threshold check. This uses the DDTI masks, so it is only to understand the model (is it badly calibrated?),
# never to choose the threshold.
model = load_finetuned()
probs = torch.cat([predict(model, x.to(device)).squeeze(1).cpu() for x, _ in target_loader])
for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
    print(f"threshold {t:.1f}: Dice {dice_per_image(probs > t, target_masks).mean():.4f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].hist(base_dice, bins=30)
ax[0].set_title("Per-image Dice on DDTI (no adaptation)"); ax[0].set_xlabel("Dice")
ax[1].scatter(true_area.numpy() / IMG_SIZE**2, base_dice, s=6)
ax[1].set_xlabel("True nodule area (fraction of the image)"); ax[1].set_ylabel("Dice")
ax[1].set_title("Dice vs nodule size")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 12.2 Where does the shift appear inside the network?
#
# **First, the decoder BatchNorm layers** (the only layers BN-Adapt can change): how far are the DDTI batch statistics
# from the stored TN3K running statistics? "mean shift" is in units of the TN3K standard deviation, "var ratio" = DDTI / TN3K.
# TN3K test shows the normal level.

# %% [code]
@torch.no_grad()
def bn_input_shift(model, loader):
    model.eval()
    bn_layers = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)]
    sums = {name: [0, 0, 0] for name, _ in bn_layers}

    def make_hook(name):
        def hook(module, inp, out):
            x = inp[0].double()
            s = sums[name]
            s[0] += x.numel() // x.shape[1]
            s[1] = s[1] + x.sum(dim=(0, 2, 3))
            s[2] = s[2] + (x ** 2).sum(dim=(0, 2, 3))
        return hook

    handles = [m.register_forward_hook(make_hook(name)) for name, m in bn_layers]
    for x, _ in loader:
        model(x.to(device))
    for h in handles:
        h.remove()

    rows = []
    for name, m in bn_layers:
        n, s1, s2 = sums[name]
        mean = s1 / n
        var = (s2 / n - mean ** 2).clamp(min=0)
        source_std = (m.running_var.double() + m.eps).sqrt()
        rows.append({"layer": name,
                     "mean shift": ((mean - m.running_mean.double()).abs() / source_std).mean().item(),
                     "var ratio": (var / m.running_var.double().clamp(min=1e-8)).mean().item()})
    return pd.DataFrame(rows).set_index("layer")


model = load_finetuned()
pd.concat({"TN3K test": bn_input_shift(model, test_loader), "DDTI": bn_input_shift(model, target_loader)}, axis=1).round(3)

# %% [markdown]
# **Then all layers.** For every layer we compare the activation statistics of a dataset with the ones saved from TN3K train.
# TN3K test shows the "normal" difference inside the same domain; DDTI shows the domain shift.
# A big difference already in the first encoder block means the images *look* different (appearance shift).

# %% [code]
@torch.no_grad()
def layer_shift(model, loader):
    stats = activation_stats(model, loader, "location")
    rows = []
    for name, (mean_t, var_t), (mean_s, var_s) in zip(LAYER_NAMES, stats, SOURCE_STATS["location"]):
        rows.append({"layer": name,
                     "mean shift": ((mean_t - mean_s).abs().mean() / var_s.mean().sqrt()).item(),
                     "var shift": ((var_t - var_s).abs().mean() / var_s.mean()).item()})
    return pd.DataFrame(rows).set_index("layer")


model = load_finetuned()
shift = pd.concat({"TN3K test": layer_shift(model, test_loader), "DDTI": layer_shift(model, target_loader)}, axis=1)

fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
for i, stat in enumerate(["mean shift", "var shift"]):
    ax[i].plot(shift[("TN3K test", stat)].values, marker="o", label="TN3K test")
    ax[i].plot(shift[("DDTI", stat)].values, marker="o", label="DDTI")
    ax[i].set_xticks(range(len(LAYER_NAMES)))
    ax[i].set_xticklabels(LAYER_NAMES, rotation=90)
    ax[i].set_title(f"{stat} vs. TN3K train")
    ax[i].legend()
plt.tight_layout()
plt.show()
shift.round(3)

# %% [markdown]
# ### 12.3 Oracle: how much could adaptation help in the best case?
#
# **This experiment uses the DDTI labels. It is NOT a TTA method; it only gives an upper bound.**
# We fine-tune one group of weights *with labels* on the first half of DDTI and test on the second half.
# If even this does not help, no TTA method that changes the same weights can help either.
# If it helps a lot, the weights *can* be adapted, and the problem is the unsupervised loss of the TTA methods.
#
# Two reasons why this bound is optimistic: the halves are split by image (the same patient can be in both halves),
# and we keep the best epoch on the second half.

# %% [code]
def oracle(which, lr, epochs=ORACLE_EPOCHS):
    seed_everything(SEED)
    half = len(target_pairs) // 2
    loader_a = DataLoader(SegDataset(target_pairs[:half], augment=True), batch_size=TTA_BATCH, shuffle=True,
                          num_workers=NUM_WORKERS, drop_last=True)
    data_b = TensorDataset(*[t[half:] for t in target_data.tensors])
    loader_b, masks_b = DataLoader(data_b, batch_size=TTA_BATCH), masks_of(data_b)

    model = load_finetuned()
    before = dice_per_image(predict_loader(model, loader_b), masks_b).mean()
    optimizer = torch.optim.AdamW(select_params(model, which), lr=lr, weight_decay=1e-4)
    best = before
    for _ in range(epochs):
        model.eval()                       # same conditions as TTA: no dropout, BN statistics frozen
        for x, y in loader_a:
            x, y = x.to(device), y.to(device)
            loss = seg_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        best = max(best, dice_per_image(predict_loader(model, loader_b), masks_b).mean())
    return before, best


oracle_rows = []
groups = [("norm", 1e-3), ("norm", 1e-2), ("decoder", 3e-4), ("all", 1e-4)]
if TRAIN_MODE == "lora":
    groups.append(("lora", 1e-3))
for which, lr in groups:
    before, best = oracle(which, lr)
    oracle_rows.append({"Adapted weights": f"{which} (lr {lr:g})", "Dice before": before,
                        "Best Dice with labels": best, "Max gain": best - before})
    print(oracle_rows[-1])
pd.DataFrame(oracle_rows).set_index("Adapted weights").round(4)

# %% [markdown]
# ## 13. Findings
#
# *(Write these in your own words after running the notebook.)*
#
# **RQ1: Can TTA improve TinyUSFM on DDTI?**
# - My original methods (v1 vs. v2): ...
# - Improved methods: ...
#
# **RQ2: Why do the methods succeed or fail?**
# - Did the methods change the predictions at all? (Section 11.1: changed pixels, better/worse images)
# - Which errors remain? (Section 12.1)
# - Where does the shift appear, and does aligning it help? (Section 12.2 vs. ActMAD in 11.1)
# - Could adaptation help in principle? (Section 12.3)
# - Are the gains stable across image orders? (Section 11.3)
#
# ## 14. Limitations and ideas
#
# **Limitations**
# - One source and one target dataset, one model.
# - DDTI is split by image, not by patient (oracle only).
# - The TTA settings are chosen on a synthetic shift, which only imitates appearance changes.
#
# **Ideas for experiments**
# 1. **LoRA vs. full fine-tuning.** Change `TRAIN_MODE` and compare the DDTI Dice *before* TTA and the gain *from* TTA.
# 2. **Batch size.** Try `TTA_BATCH = 4` and `TTA_BATCH = 32`. More updates vs. more stable statistics.
# 3. **Offline adaptation.** Adapt for several passes over all DDTI images first, then predict (source-free domain adaptation).
# 4. **A few labels.** How many labelled DDTI images (5, 10, 20) are needed to beat the best TTA method?
# 5. **More methods.** MEMO (entropy of the averaged prediction over augmentations) and SAR (TENT that ignores
#    high-entropy samples) are small changes to the `tent` function.
#
# ## 15. References
#
# - C. Ma et al., "TinyUSFM: Towards Compact and Efficient Ultrasound Foundation Models," arXiv:2510.19239, 2025.
# - H. Gong et al., "Thyroid region prior guided attention for ultrasound segmentation of thyroid nodules," Computers in Biology and Medicine, 2023 (TN3K).
# - L. Pedraza et al., "An open access thyroid ultrasound image database," Proc. SPIE 9287 (SIPAIM 2014), 2015 (DDTI).
# - E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," ICLR 2022.
# - S. Schneider et al., "Improving robustness against common corruptions by covariate shift adaptation," NeurIPS 2020 (BN-Adapt).
# - D. Wang et al., "Tent: Fully Test-Time Adaptation by Entropy Minimization," ICLR 2021.
# - M. Bateson et al., "Source-free domain adaptation for image segmentation," Medical Image Analysis, 2022 (size prior).
# - Q. Wang et al., "Continual Test-Time Domain Adaptation," CVPR 2022 (CoTTA).
# - M. J. Mirza et al., "ActMAD: Activation Matching to Align Distributions for Test-Time-Training," CVPR 2023.
# - W. Yu et al., "A Large Scale Benchmark for Test Time Adaptation Methods in Medical Image Segmentation," arXiv:2512.02497, 2025.
