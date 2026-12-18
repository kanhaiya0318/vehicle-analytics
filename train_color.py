"""Fine-tune ResNet18 to classify vehicle color (11 classes).

Data: VCoR dataset in data/train/<color>/ and data/val/<color>/
      (download steps are in the README).
Output: models/color/best.pt (best weights). Run export_color.py afterwards
        to create the ONNX model that DeepStream loads.

Usage:  python3 train_color.py
"""
import os
import random

import torch
import torch.nn as nn
from PIL import ImageFilter
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms as T

# Several of the 15 VCoR colors are visually close or rare on highways, so merge them.
MERGE = {"beige": "brown", "tan": "brown", "gold": "brown",
         "pink": "other", "purple": "other"}
CLASSES = ["black", "white", "silver", "grey", "red", "blue",
           "green", "yellow", "orange", "brown", "other"]
SIZE, BATCH, EPOCHS = 224, 64, 10
DEVICE = "cuda"


class Degrade:
    """Mimic small, blurry highway crops: shrink, optionally blur, re-enlarge later."""

    def __call__(self, img):
        if random.random() < 0.7:
            size = random.randint(24, 80)
            img = img.resize((size, size))
            if random.random() < 0.5:
                img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.2)))
        return img


def load(split, transform):
    """Load data/<split> and remap folder names onto the merged CLASSES list."""
    ds = datasets.ImageFolder(f"data/{split}", transform=transform)
    remap = {i: CLASSES.index(MERGE.get(name, name)) for i, name in enumerate(ds.classes)}
    ds.samples = [(path, remap[target]) for path, target in ds.samples]
    ds.targets = [target for _, target in ds.samples]
    return ds


# Inputs are scaled to 0-1 only (no mean/std), so DeepStream just uses net-scale-factor=1/255.
# Hue is never shifted, because that would change the label.
train_tf = T.Compose([Degrade(),
                      T.RandomResizedCrop(SIZE, scale=(0.7, 1.0)),
                      T.RandomHorizontalFlip(),
                      T.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.3),
                      T.ToTensor()])
eval_tf = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor()])
# Second validation set made of tiny 40 px crops, like distant vehicles in the video.
small_tf = T.Compose([T.Resize((40, 40)), T.Resize((SIZE, SIZE)), T.ToTensor()])

train_dl = DataLoader(load("train", train_tf), BATCH, shuffle=True, num_workers=4, pin_memory=True)
val_dl = DataLoader(load("val", eval_tf), BATCH, num_workers=4)
val_small_dl = DataLoader(load("val", small_tf), BATCH, num_workers=4)

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(512, len(CLASSES))
model.to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
scaler = torch.amp.GradScaler()
loss_fn = nn.CrossEntropyLoss()


def evaluate(loader):
    """Return (accuracy, per-class [correct, total] pairs)."""
    model.eval()
    correct = total = 0
    per_class = [[0, 0] for _ in CLASSES]
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(DEVICE)).argmax(1).cpu()
            for p, t in zip(pred, y):
                per_class[t][1] += 1
                per_class[t][0] += int(p == t)
            correct += (pred == y).sum().item()
            total += len(y)
    return correct / total, per_class


os.makedirs("models/color", exist_ok=True)
best = 0
for epoch in range(EPOCHS):
    model.train()
    for x, y in train_dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        with torch.autocast("cuda"):
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    scheduler.step()

    acc, _ = evaluate(val_dl)
    acc_small, _ = evaluate(val_small_dl)
    print(f"epoch {epoch+1}/{EPOCHS} loss={loss.item():.3f} "
          f"val_acc={acc:.3f} val_small={acc_small:.3f}", flush=True)
    score = (acc + acc_small) / 2            # keep the model that handles both normal and tiny crops
    if score > best:
        best = score
        torch.save(model.state_dict(), "models/color/best.pt")

# Per-class report for the best weights.
model.load_state_dict(torch.load("models/color/best.pt"))
acc, per_class = evaluate(val_dl)
print("best val_acc", round(acc, 3))
for name, (ok, n) in zip(CLASSES, per_class):
    print(f"  {name:8s} {ok}/{n}")
print("Next: python3 export_color.py")