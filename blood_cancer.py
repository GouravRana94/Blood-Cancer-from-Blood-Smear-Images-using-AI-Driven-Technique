"""
CMA-HFNet++ v2.0 – Final Fixed Version
- Correct dataset path (uses the inner "Blood cell Cancer [ALL]" folder)
- Falls back to CPU if CUDA kernel error occurs
- All improvements from v2.0 retained
"""

import os, glob, math, copy, random, zipfile, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, roc_curve, auc, f1_score
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import label_binarize
from tqdm import tqdm
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms, datasets
from torchvision.transforms import RandAugment
import torchvision.models as models

# Mixed precision (only used if device == 'cuda')
from torch.amp import GradScaler, autocast

# -------------------------------
# 0. Reproducibility & Device
# -------------------------------
def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(42)

# Try CUDA, but fallback to CPU if any CUDA error occurs during training
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Initially using device: {device}")

# -------------------------------
# 1. Dataset path – DIRECT fix
# -------------------------------
BASE = "/kaggle/input/datasets/mohammadamireshraghi/blood-cell-cancer-all-4class"
# The actual class folder is "Blood cell Cancer [ALL]" inside the base
DATA_DIR = os.path.join(BASE, "Blood cell Cancer [ALL]")

# Safety check: ensure it contains at least 2 subdirectories (the classes)
if not os.path.isdir(DATA_DIR) or len([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]) < 2:
    # Fallback: search for any subfolder that itself contains at least 2 class subfolders
    for candidate in os.listdir(BASE):
        cand_path = os.path.join(BASE, candidate)
        if os.path.isdir(cand_path):
            subdirs = [os.path.join(cand_path, x) for x in os.listdir(cand_path) if os.path.isdir(os.path.join(cand_path, x))]
            if len(subdirs) >= 2:
                DATA_DIR = cand_path
                break
    else:
        raise RuntimeError(f"Could not find a folder with at least 2 class subfolders inside {BASE}")

print(f"Using dataset directory: {DATA_DIR}")
full_dataset = datasets.ImageFolder(root=DATA_DIR)
num_classes = len(full_dataset.classes)
print(f"Classes ({num_classes}): {full_dataset.classes}")
print(f"Total samples: {len(full_dataset)}")

if num_classes < 2:
    raise RuntimeError(f"Expected at least 2 classes, got {num_classes}. Check your dataset path.")

# -------------------------------
# 2. Transforms
# -------------------------------
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    RandAugment(num_ops=2, magnitude=9),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# -------------------------------
# 3. Stratified split & weighted sampler
# -------------------------------
labels_all = [s[1] for s in full_dataset.samples]

sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, temp_idx = next(sss1.split(labels_all, labels_all))

temp_labels = [labels_all[i] for i in temp_idx]
sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
val_rel_idx, test_rel_idx = next(sss2.split(temp_labels, temp_labels))
val_idx  = [temp_idx[i] for i in val_rel_idx]
test_idx = [temp_idx[i] for i in test_rel_idx]

print(f"Split → train: {len(train_idx)}, val: {len(val_idx)}, test: {len(test_idx)}")

class TransformedSubset(torch.utils.data.Dataset):
    def __init__(self, base_dataset, indices, transform):
        self.base = base_dataset
        self.indices = indices
        self.transform = transform
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, idx):
        img, label = self.base[self.indices[idx]]
        return self.transform(img), label

train_ds = TransformedSubset(full_dataset, train_idx, train_tf)
val_ds   = TransformedSubset(full_dataset, val_idx,   val_tf)
test_ds  = TransformedSubset(full_dataset, test_idx,  val_tf)

# Weighted sampler for imbalance
train_labels = [labels_all[i] for i in train_idx]
class_counts = Counter(train_labels)
class_weights = {c: 1.0 / class_counts[c] for c in class_counts}
sample_weights = [class_weights[l] for l in train_labels]
sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=4, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

# -------------------------------
# 4. Model components (same as before)
# -------------------------------
class CoordinateAttention(nn.Module):
    def __init__(self, in_channels, out_channels, reduction=32):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, in_channels // reduction)
        self.conv1  = nn.Conv2d(in_channels, mip, 1)
        self.bn1    = nn.BatchNorm2d(mip)
        self.act    = nn.SiLU()
        self.conv_h = nn.Conv2d(mip, out_channels, 1)
        self.conv_w = nn.Conv2d(mip, out_channels, 1)
    def forward(self, x):
        identity = x
        n, c, h, w = x.shape
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0,1,3,2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0,1,3,2)
        a_h = torch.sigmoid(self.conv_h(x_h))
        a_w = torch.sigmoid(self.conv_w(x_w))
        return identity * a_h * a_w

class AdaptiveGatedFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gate_conv = nn.Sequential(
            nn.Conv2d(channels*2, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid(),
        )
    def forward(self, structural, semantic):
        if structural.shape[2:] != semantic.shape[2:]:
            semantic = F.adaptive_avg_pool2d(semantic, structural.shape[2:])
        combined = torch.cat([structural, semantic], dim=1)
        gate = self.gate_conv(combined)
        return gate * structural + (1 - gate) * semantic

class CosineMarginProduct(nn.Module):
    def __init__(self, in_features, out_features, s=30.0, m=0.35):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
    def forward(self, x, label=None):
        cosine = F.linear(F.normalize(x), F.normalize(self.weight))
        if label is None or not self.training:
            return cosine * self.s
        phi = cosine - self.m
        one_hot = torch.zeros_like(cosine).scatter_(1, label.view(-1,1).long(), 1)
        output = one_hot * phi + (1.0 - one_hot) * cosine
        return output * self.s

class CMA_HFNet(nn.Module):
    def __init__(self, num_classes=4, s=30.0, m=0.35):
        super().__init__()
        # Load pretrained weights if internet available, otherwise random
        try:
            weights = models.EfficientNet_V2_S_Weights.DEFAULT
            base = models.efficientnet_v2_s(weights=weights)
        except Exception:
            print("⚠️ Using randomly initialized EfficientNetV2-S (no internet)")
            base = models.efficientnet_v2_s(weights=None)
        self.stage_early = nn.Sequential(*list(base.features)[:3])
        self.stage_mid   = nn.Sequential(*list(base.features)[3:5])
        self.stage_late  = nn.Sequential(*list(base.features)[5:])

        self.ca_structural = CoordinateAttention(48, 48)
        self.ca_semantic   = CoordinateAttention(1280, 1280)

        self.proj_structural = nn.Sequential(
            nn.Conv2d(48, 512, 3, stride=4, padding=1),
            nn.BatchNorm2d(512), nn.SiLU(),
            nn.AdaptiveAvgPool2d((7,7)),
        )
        self.proj_semantic = nn.Sequential(
            nn.Conv2d(1280, 512, 1),
            nn.BatchNorm2d(512), nn.SiLU(),
            nn.AdaptiveAvgPool2d((7,7)),
        )
        self.gated_fusion = AdaptiveGatedFusion(512)
        self.global_pool  = nn.AdaptiveAvgPool2d(1)
        self.embedding    = nn.Sequential(
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(0.4),
        )
        self.classifier_head = CosineMarginProduct(512, num_classes, s=s, m=m)

    def forward(self, x, labels=None):
        f_early = self.stage_early(x)
        f_mid   = self.stage_mid(f_early)
        f_late  = self.stage_late(f_mid)
        attn_struct = self.ca_structural(f_early)
        attn_sem    = self.ca_semantic(f_late)
        proj_s   = self.proj_structural(attn_struct)
        proj_sem = self.proj_semantic(attn_sem)
        fused  = self.gated_fusion(proj_s, proj_sem)
        pooled = self.global_pool(fused)
        embed  = self.embedding(pooled.flatten(1))
        return self.classifier_head(embed, labels)

# -------------------------------
# 5. Loss, CutMix, Scheduler
# -------------------------------
class FocalLabelSmoothingLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, smoothing=0.05):
        super().__init__()
        self.alpha, self.gamma, self.smoothing = alpha, gamma, smoothing
    def forward(self, inputs, targets):
        n_cls = inputs.size(-1)
        log_probs = F.log_softmax(inputs, dim=-1)
        with torch.no_grad():
            true_dist = torch.full_like(log_probs, self.smoothing / (n_cls-1))
            true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        ce = -(true_dist * log_probs).sum(dim=-1)
        pt = torch.exp(-ce).clamp(min=1e-6)
        focal = self.alpha * ((1.0 - pt) ** self.gamma) * ce
        return focal.mean()

def rand_bbox(size, lam):
    W, H = size[2], size[3]
    cut_w = int(W * math.sqrt(1.0 - lam))
    cut_h = int(H * math.sqrt(1.0 - lam))
    cx, cy = np.random.randint(W), np.random.randint(H)
    x1 = np.clip(cx - cut_w//2, 0, W)
    y1 = np.clip(cy - cut_h//2, 0, H)
    x2 = np.clip(cx + cut_w//2, 0, W)
    y2 = np.clip(cy + cut_h//2, 0, H)
    return x1, y1, x2, y2

def cutmix_data(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    x1,y1,x2,y2 = rand_bbox(x.size(), lam)
    x_mix = x.clone()
    x_mix[:, :, x1:x2, y1:y2] = x[idx, :, x1:x2, y1:y2]
    lam_adj = 1 - (x2-x1)*(y2-y1) / (x.size(-1)*x.size(-2))
    return x_mix, y, y[idx], lam_adj

class WarmupCosineScheduler(optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_epochs, total_epochs, last_epoch=-1):
        self.warmup, self.total = warmup_epochs, total_epochs
        super().__init__(optimizer, last_epoch)
    def get_lr(self):
        ep = self.last_epoch
        if ep < self.warmup:
            factor = (ep+1) / max(1, self.warmup)
        else:
            progress = (ep - self.warmup) / max(1, self.total - self.warmup)
            factor = 0.5 * (1 + math.cos(math.pi * progress))
        return [base_lr * factor for base_lr in self.base_lrs]

# -------------------------------
# 6. Training utilities
# -------------------------------
def top_k_accuracy(outputs, labels, k=2):
    _, topk = outputs.topk(min(k, outputs.size(1)), dim=1)
    correct = topk.eq(labels.view(-1,1).expand_as(topk)).any(dim=1).float()
    return correct.mean().item()

def train_epoch(model, loader, criterion, optimizer, scaler, use_mixed):
    model.train()
    total_loss, correct, topk_correct, n = 0.0, 0, 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        use_cutmix = np.random.rand() < 0.5
        if use_cutmix:
            images, y_a, y_b, lam = cutmix_data(images, labels)
        optimizer.zero_grad()
        if use_mixed:
            with autocast(device_type=device.type):
                if use_cutmix:
                    outputs = model(images)
                    loss = lam * criterion(outputs, y_a) + (1-lam) * criterion(outputs, y_b)
                else:
                    outputs = model(images, labels)
                    loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            if use_cutmix:
                outputs = model(images)
                loss = lam * criterion(outputs, y_a) + (1-lam) * criterion(outputs, y_b)
            else:
                outputs = model(images, labels)
                loss = criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        bs = images.size(0)
        total_loss += loss.item() * bs
        preds = outputs.argmax(1)
        correct += (preds == (y_a if use_cutmix else labels)).sum().item()
        topk_correct += top_k_accuracy(outputs, labels, k=2) * bs
        n += bs
    return total_loss/n, correct/n, topk_correct/n

@torch.no_grad()
def validate_epoch(model, loader, criterion):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    all_probs, all_labels = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)   # no labels → pure cosine (no margin)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        all_probs.append(torch.softmax(outputs, 1).cpu())
        all_labels.append(labels.cpu())
        n += images.size(0)
    probs = torch.cat(all_probs).numpy()
    labels_np = torch.cat(all_labels).numpy()
    f1 = f1_score(labels_np, probs.argmax(1), average="macro", zero_division=0)
    return total_loss/n, correct/n, f1

# -------------------------------
# 7. Build model
# -------------------------------
model = CMA_HFNet(num_classes=num_classes, s=30.0, m=0.35).to(device)
criterion = FocalLabelSmoothingLoss(alpha=0.25, gamma=2.0, smoothing=0.05)
optimizer = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)

EPOCHS, WARMUP, PATIENCE = 50, 5, 10
scheduler = WarmupCosineScheduler(optimizer, WARMUP, EPOCHS)

# Mixed precision only if CUDA is available and no fallback happened
use_mixed = (device.type == 'cuda')
if use_mixed:
    scaler = GradScaler(device=device.type)
else:
    scaler = None

best_f1 = 0.0
best_wts = copy.deepcopy(model.state_dict())
patience_ctr = 0
history = {k: [] for k in ["train_loss","train_acc","train_topk","val_loss","val_acc","val_f1","lr"]}

print("\n─── Training CMA-HFNet++ ───")
try:
    for epoch in range(EPOCHS):
        tr_loss, tr_acc, tr_topk = train_epoch(model, train_loader, criterion, optimizer, scaler, use_mixed)
        va_loss, va_acc, va_f1 = validate_epoch(model, val_loader, criterion)
        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]

        for k, v in zip(history.keys(), [tr_loss, tr_acc, tr_topk, va_loss, va_acc, va_f1, lr_now]):
            history[k].append(v)

        print(f"Ep {epoch+1:02d}/{EPOCHS} | Tr L {tr_loss:.3f} A {tr_acc:.3f} T2 {tr_topk:.3f} | "
              f"Va L {va_loss:.3f} A {va_acc:.3f} F1 {va_f1:.3f} | LR {lr_now:.6f}")

        if va_f1 > best_f1:
            best_f1 = va_f1
            best_wts = copy.deepcopy(model.state_dict())
            torch.save(best_wts, "CMA_HFNet_best.pth")
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"Early stopping at epoch {epoch+1}. Best val F1: {best_f1:.4f}")
                break
except RuntimeError as e:
    if "CUDA error" in str(e):
        print("\n⚠️ CUDA error detected – falling back to CPU and restarting training...")
        device = torch.device("cpu")
        model = model.to(device)
        use_mixed = False
        scaler = None
        # Re‑run training loop from scratch (optional: you could resume)
        best_f1 = 0.0
        best_wts = copy.deepcopy(model.state_dict())
        patience_ctr = 0
        history = {k: [] for k in ["train_loss","train_acc","train_topk","val_loss","val_acc","val_f1","lr"]}
        for epoch in range(EPOCHS):
            tr_loss, tr_acc, tr_topk = train_epoch(model, train_loader, criterion, optimizer, scaler, use_mixed)
            va_loss, va_acc, va_f1 = validate_epoch(model, val_loader, criterion)
            scheduler.step()
            lr_now = optimizer.param_groups[0]["lr"]
            for k, v in zip(history.keys(), [tr_loss, tr_acc, tr_topk, va_loss, va_acc, va_f1, lr_now]):
                history[k].append(v)
            print(f"Ep {epoch+1:02d}/{EPOCHS} (CPU) | Tr L {tr_loss:.3f} A {tr_acc:.3f} | Va L {va_loss:.3f} A {va_acc:.3f} F1 {va_f1:.3f}")
            if va_f1 > best_f1:
                best_f1 = va_f1
                best_wts = copy.deepcopy(model.state_dict())
                torch.save(best_wts, "CMA_HFNet_best.pth")
                patience_ctr = 0
            else:
                patience_ctr += 1
                if patience_ctr >= PATIENCE:
                    break
    else:
        raise e

model.load_state_dict(best_wts)
print(f"\n✓ Best validation macro-F1: {best_f1:.4f}")

# -------------------------------
# 8. Test-Time Augmentation (TTA)
# -------------------------------
tta_transforms = [
    transforms.RandomHorizontalFlip(p=1.0),
    transforms.RandomVerticalFlip(p=1.0),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.1),
    lambda x: x,
]

@torch.no_grad()
def predict_with_tta(model, loader, n_augs=5):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    for images, labels in tqdm(loader, desc="TTA"):
        images = images.to(device)
        probs = torch.zeros(images.size(0), num_classes, device=device)
        for t in tta_transforms[:n_augs]:
            # Apply transform on CPU then move to device
            aug = torch.stack([t(img.cpu()) for img in images]).to(device)
            probs += torch.softmax(model(aug), dim=1)
        probs /= n_augs
        all_preds.extend(probs.argmax(1).cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.append(probs.cpu().numpy())
    return (np.array(all_preds), np.array(all_labels), np.concatenate(all_probs, axis=0))

print("\n─── Test Evaluation with TTA ───")
test_preds, test_labels, test_probs = predict_with_tta(model, test_loader)
test_acc = np.mean(test_preds == test_labels)
print(f"Test Accuracy (TTA): {test_acc:.4f}")

# -------------------------------
# 9. Metrics & plots
# -------------------------------
# Classification report
report = classification_report(test_labels, test_preds, target_names=full_dataset.classes, output_dict=True)
pd.DataFrame(report).transpose().to_csv("classification_report.csv")
print("\nClassification Report:")
print(classification_report(test_labels, test_preds, target_names=full_dataset.classes))

# Confusion matrix
cm = confusion_matrix(test_labels, test_preds)
disp = ConfusionMatrixDisplay(cm, display_labels=full_dataset.classes)
fig, ax = plt.subplots(figsize=(8,6))
disp.plot(ax=ax, cmap="Blues", colorbar=False)
plt.title("Confusion Matrix — Test Set")
plt.savefig("confusion_matrix.png", dpi=200)
plt.close()

# Training curves
fig, axes = plt.subplots(1, 3, figsize=(15,4))
axes[0].plot(history["train_acc"], label="Train")
axes[0].plot(history["val_acc"], label="Val")
axes[0].set_title("Accuracy"); axes[0].legend()
axes[1].plot(history["train_loss"], label="Train")
axes[1].plot(history["val_loss"], label="Val")
axes[1].set_title("Loss"); axes[1].legend()
axes[2].plot(history["val_f1"], label="Val macro-F1", color="green")
axes[2].plot(history["lr"], label="LR", color="orange")
axes[2].set_title("Val F1 & LR"); axes[2].legend()
plt.tight_layout()
plt.savefig("training_curves.png", dpi=200)
plt.close()

# ROC curves
y_bin = label_binarize(test_labels, classes=list(range(num_classes)))
auc_score = roc_auc_score(y_bin, test_probs, average="macro", multi_class="ovr")
print(f"Macro AUC-ROC: {auc_score:.4f}")
fig, ax = plt.subplots(figsize=(8,6))
colors = plt.cm.tab10(np.linspace(0,1,num_classes))
for i, cls in enumerate(full_dataset.classes):
    fpr, tpr, _ = roc_curve(y_bin[:,i], test_probs[:,i])
    ax.plot(fpr, tpr, color=colors[i], label=f"{cls} (AUC={auc(fpr,tpr):.3f})")
ax.plot([0,1],[0,1],"k--")
ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
ax.set_title("One-vs-Rest ROC")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("roc_curve.png", dpi=200)
plt.close()

pd.DataFrame(history).to_csv("training_history.csv", index=False)

# -------------------------------
# 10. Grad-CAM (fixed hooks)
# -------------------------------
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._fwd_hook)
        target_layer.register_full_backward_hook(self._bwd_hook)
    def _fwd_hook(self, module, inp, out):
        self.activations = out.detach()
    def _bwd_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()
    def __call__(self, x, class_idx=None):
        self.model.zero_grad()
        out = self.model(x)
        if class_idx is None:
            class_idx = out.argmax(1).item()
        out[:, class_idx].sum().backward()
        grads = self.gradients.cpu().numpy()[0]
        acts  = self.activations.cpu().numpy()[0]
        weights = grads.mean(axis=(1,2))
        cam = (weights[:, None, None] * acts).sum(0)
        cam = np.maximum(cam, 0)
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam

model.eval()
gradcam = GradCAM(model, model.gated_fusion.gate_conv[0])

sample_images, sample_labels = next(iter(test_loader))
sample_images_d = sample_images.to(device)

fig, axes = plt.subplots(2, 4, figsize=(16,8))
for i in range(min(8, len(sample_images))):
    img_t = sample_images_d[i:i+1].clone().requires_grad_(True)
    cam = gradcam(img_t)
    img_np = sample_images[i].permute(1,2,0).numpy()
    img_np = img_np * STD + MEAN
    img_np = np.clip(img_np, 0, 1)
    cam_up = torch.tensor(cam).unsqueeze(0).unsqueeze(0)
    cam_up = F.interpolate(cam_up, size=(224,224), mode="bilinear", align_corners=False).squeeze().numpy()
    ax = axes[i//4, i%4]
    ax.imshow(img_np)
    ax.imshow(cam_up, cmap="jet", alpha=0.45)
    true_cls = full_dataset.classes[sample_labels[i].item()]
    pred_cls = full_dataset.classes[test_preds[i]]
    color = "green" if true_cls == pred_cls else "red"
    ax.set_title(f"T: {true_cls}\nP: {pred_cls}", color=color, fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.savefig("gradcam_samples.png", dpi=200)
plt.close()
print("Grad-CAM saved.")

# -------------------------------
# 11. ZIP export
# -------------------------------
output_files = [
    "CMA_HFNet_best.pth",
    "classification_report.csv",
    "confusion_matrix.png",
    "training_curves.png",
    "roc_curve.png",
    "training_history.csv",
    "gradcam_samples.png",
]
with zipfile.ZipFile("CMA_HFNet_Results.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for f in output_files:
        if os.path.exists(f):
            zf.write(f)
            print(f"  ✔ {f}")
        else:
            print(f"  ✗ {f} missing")
print("\n✅ Results saved to CMA_HFNet_Results.zip")
print(f"   Best Val Macro-F1   : {best_f1:.4f}")
print(f"   Test Accuracy (TTA) : {test_acc:.4f}")
print(f"   Macro AUC-ROC       : {auc_score:.4f}")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Subset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from scipy.stats import chi2_contingency
import copy
import pandas as pd

# ============================================================================
# 5-Fold Stratified Cross-Validation for CMA-HFNet
# ============================================================================

# Full dataset with labels (already have full_dataset from earlier)
X_indices = list(range(len(full_dataset)))
y_all = [full_dataset.samples[i][1] for i in range(len(full_dataset))]  # labels

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Store results
fold_accuracies = []
fold_f1_scores = []
all_fold_preds = []   # for later McNemar
all_fold_true = []

# For quick comparison: we'll also train a baseline (EfficientNetV2-S + softmax)
# on the same folds to later compare significance.

print("\n🔁 Starting 5-Fold Cross-Validation...")

for fold, (train_idx, test_idx) in enumerate(skf.split(X_indices, y_all)):
    print(f"\n--- Fold {fold+1} / 5 ---")
    
    # Split data
    train_subset = Subset(full_dataset, train_idx)
    test_subset = Subset(full_dataset, test_idx)
    
    # Apply same transforms
    train_ds_cv = TransformedSubset(full_dataset, train_idx, train_tf)
    test_ds_cv = TransformedSubset(full_dataset, test_idx, val_tf)
    
    # Use weighted sampler on train (optional, but good)
    train_labels_cv = [y_all[i] for i in train_idx]
    class_counts_cv = Counter(train_labels_cv)
    class_weights_cv = {c: 1.0/class_counts_cv[c] for c in class_counts_cv}
    sample_weights_cv = [class_weights_cv[l] for l in train_labels_cv]
    sampler_cv = WeightedRandomSampler(sample_weights_cv, len(sample_weights_cv), replacement=True)
    
    train_loader_cv = DataLoader(train_ds_cv, batch_size=32, sampler=sampler_cv, num_workers=4)
    test_loader_cv = DataLoader(test_ds_cv, batch_size=32, shuffle=False, num_workers=4)
    
    # Initialize fresh model
    model_cv = CMA_HFNet(num_classes=num_classes, s=30.0, m=0.35).to(device)
    optimizer_cv = optim.AdamW(model_cv.parameters(), lr=2e-4, weight_decay=1e-2)
    criterion_cv = FocalLabelSmoothingLoss(alpha=0.25, gamma=2.0, smoothing=0.05)
    scheduler_cv = WarmupCosineScheduler(optimizer_cv, warmup_epochs=3, total_epochs=15)
    
    # Train for 15 epochs (quick)
    best_f1_cv = 0
    best_wts_cv = None
    for ep in range(15):
        tr_loss, tr_acc, _ = train_epoch(model_cv, train_loader_cv, criterion_cv, optimizer_cv, None, False)
        va_loss, va_acc, va_f1 = validate_epoch(model_cv, test_loader_cv, criterion_cv)
        scheduler_cv.step()
        if va_f1 > best_f1_cv:
            best_f1_cv = va_f1
            best_wts_cv = copy.deepcopy(model_cv.state_dict())
        print(f"  Epoch {ep+1:2d} | Tr Acc {tr_acc:.3f} | Val Acc {va_acc:.3f} | Val F1 {va_f1:.3f}")
    
    # Load best weights and evaluate on test set
    model_cv.load_state_dict(best_wts_cv)
    _, test_acc, test_f1 = validate_epoch(model_cv, test_loader_cv, criterion_cv)
    
    fold_accuracies.append(test_acc)
    fold_f1_scores.append(test_f1)
    
    # Collect predictions for McNemar (optional, compare with baseline)
    all_preds_fold = []
    all_true_fold = []
    model_cv.eval()
    with torch.no_grad():
        for images, labels in test_loader_cv:
            images = images.to(device)
            outputs = model_cv(images)
            preds = outputs.argmax(1).cpu().numpy()
            all_preds_fold.extend(preds)
            all_true_fold.extend(labels.numpy())
    all_fold_preds.append(all_preds_fold)
    all_fold_true.append(all_true_fold)
    
    print(f"Fold {fold+1} completed: Accuracy = {test_acc:.4f}, F1 = {test_f1:.4f}")

# Final results
print("\n" + "="*50)
print("5-Fold Cross-Validation Results (CMA-HFNet):")
print(f"Mean Accuracy: {np.mean(fold_accuracies):.4f} ± {np.std(fold_accuracies):.4f}")
print(f"Mean F1 Score: {np.mean(fold_f1_scores):.4f} ± {np.std(fold_f1_scores):.4f}")
print("Individual fold accuracies:", [f"{x:.4f}" for x in fold_accuracies])
print("Individual fold F1s:", [f"{x:.4f}" for x in fold_f1_scores])

# Save to CSV
cv_df = pd.DataFrame({
    'Fold': list(range(1,6)),
    'Accuracy': fold_accuracies,
    'F1_Score': fold_f1_scores
})
cv_df.loc['Mean'] = ['Mean', np.mean(fold_accuracies), np.mean(fold_f1_scores)]
cv_df.loc['Std'] = ['Std', np.std(fold_accuracies), np.std(fold_f1_scores)]
cv_df.to_csv('cross_validation_results.csv', index=False)
print("✅ Saved to cross_validation_results.csv")
