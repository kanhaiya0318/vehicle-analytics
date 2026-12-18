"""Export models/color/best.pt to ONNX for DeepStream (nvinfer).

Softmax is baked into the model, so nvinfer receives class probabilities.
Writes models/color/color.onnx and models/color/labels.txt.
CLASSES must match the list in train_color.py.

Usage:  python3 export_color.py
"""
import torch, torch.nn as nn
from torchvision import models

CLASSES = ["black", "white", "silver", "grey", "red", "blue",
           "green", "yellow", "orange", "brown", "other"]

m = models.resnet18()
m.fc = nn.Linear(512, len(CLASSES))
m.load_state_dict(torch.load("models/color/best.pt", map_location="cpu"))
m.eval()

class Wrapped(nn.Module):          # softmax inside, so nvinfer receives probabilities
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return torch.softmax(self.m(x), dim=1)

torch.onnx.export(Wrapped(m).eval(), torch.zeros(1, 3, 224, 224), "models/color/color.onnx",
                  input_names=["input"], output_names=["probs"],
                  dynamic_axes={"input": {0: "batch"}, "probs": {0: "batch"}},
                  opset_version=17, dynamo=False)
open("models/color/labels.txt", "w").write(";".join(CLASSES) + "\n")
print("saved models/color/color.onnx and labels.txt")