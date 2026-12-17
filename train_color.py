import random
from PIL import ImageFilter

import os, torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms as T

MERGE = {"beige": "brown", "tan": "brown", "gold": "brown",
         "pink": "other", "purple": "other"}
CLASSES = ["black", "white", "silver", "grey", "red", "blue",
           "green", "yellow", "orange", "brown", "other"]
SIZE, BATCH, EPOCHS = 224, 64, 10
dev = "cuda"

class Degrade:
    """Mimic small, blurry highway crops: shrink, blur, re-enlarge."""
    def __call__(self, img):
        if random.random() < 0.7:
            s = random.randint(24, 80)
            img = img.resize((s, s))
            if random.random() < 0.5:
                img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.2)))
        return img

def load(split, tf):
    ds = datasets.ImageFolder(f"data/{split}", transform=tf)
    remap = {i: CLASSES.index(MERGE.get(n, n)) for i, n in enumerate(ds.classes)}
    ds.samples = [(p, remap[t]) for p, t in ds.samples]
    ds.targets = [t for _, t in ds.samples]
    return ds

train_tf = T.Compose([Degrade(),
                      T.RandomResizedCrop(SIZE, scale=(0.7, 1.0)),
                      T.RandomHorizontalFlip(),
                      T.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.3),
                      T.ToTensor()])                      # 0-1 range, no mean/std
eval_tf = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor()])

train_dl = DataLoader(load("train", train_tf), BATCH, shuffle=True, num_workers=4, pin_memory=True)
val_dl = DataLoader(load("val", eval_tf), BATCH, num_workers=4)
small_tf = T.Compose([T.Resize((40, 40)), T.Resize((SIZE, SIZE)), T.ToTensor()])
val_small_dl = DataLoader(load("val", small_tf), BATCH, num_workers=4)

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(512, len(CLASSES))
model.to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
scaler = torch.amp.GradScaler()
loss_fn = nn.CrossEntropyLoss()

def evaluate(dl):
    model.eval(); ok = tot = 0
    per = [[0, 0] for _ in CLASSES]
    with torch.no_grad():
        for x, y in dl:
            pred = model(x.to(dev)).argmax(1).cpu()
            for p, t in zip(pred, y):
                per[t][1] += 1; per[t][0] += int(p == t)
            ok += (pred == y).sum().item(); tot += len(y)
    return ok / tot, per

os.makedirs("models/color", exist_ok=True)
best = 0
for ep in range(EPOCHS):
    model.train()
    for x, y in train_dl:
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad()
        with torch.autocast("cuda"):
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    sched.step()
    
    acc, per = evaluate(val_dl)
    acc_s, _ = evaluate(val_small_dl)
    print(f"epoch {ep+1}/{EPOCHS} loss={loss.item():.3f} val_acc={acc:.3f} val_small={acc_s:.3f}", flush=True)
    score = (acc + acc_s) / 2
    if score > best:
        best = score; torch.save(model.state_dict(), "models/color/best.pt")

# per-class report + ONNX export of the best weights
model.load_state_dict(torch.load("models/color/best.pt")); model.eval()
acc, per = evaluate(val_dl)
print("best val_acc", round(acc, 3))
for n, (o, t) in zip(CLASSES, per):
    print(f"  {n:8s} {o}/{t}")

class Wrapped(nn.Module):                       # softmax inside, so nvinfer gets probabilities
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return torch.softmax(self.m(x), dim=1)

dummy = torch.zeros(1, 3, SIZE, SIZE, device=dev)
torch.onnx.export(Wrapped(model).to(dev), dummy, "models/color/color.onnx",
                  input_names=["input"], output_names=["probs"],
                  dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}}, opset_version=17)
open("models/color/labels.txt", "w").write(";".join(CLASSES) + "\n")
print("saved models/color/color.onnx and labels.txt")