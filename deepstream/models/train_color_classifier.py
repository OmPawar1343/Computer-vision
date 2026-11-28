"""
Train + export a small vehicle-color classifier for the secondary nvinfer.

Pipeline:
    crops of vehicles -> MobileNetV3-small -> color logits (9 classes)
    -> ONNX -> TensorRT engine (built inside the DeepStream container:
       trtexec --onnx=color_classifier.onnx --saveEngine=...)

This script is OPTIONAL — the secondary nvinfer will run with any ONNX
classifier matching labels_color.txt ordering. For a quick demo you can
substitute a pretrained torchvision model wrapped to output 9 logits.

Usage (on any machine with torch + torchvision):
    python train_color_classifier.py --data /path/to/cropped_vehicles \
        --out ../models/color_classifier.onnx
"""

import argparse
import os

import torch
import torch.nn as nn
import torchvision

NUM_COLORS = 9  # must match labels_color.txt order


class ColorNet(nn.Module):
    def __init__(self):
        super().__init__()
        # MobileNetV3-small features -> 9-way color head
        m = torchvision.models.mobilenet_v3_small(weights="DEFAULT")
        self.features = m.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(m.classifier[0].in_features, NUM_COLORS)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset dir of vehicle crops")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__),
                                                "color_classifier.onnx"))
    args = ap.parse_args()

    ds = torchvision.datasets.ImageFolder(args.data)
    assert len(ds.classes) == NUM_COLORS, (
        f"expected {NUM_COLORS} color folders, found {ds.classes}"
    )
    with open(os.path.join(os.path.dirname(args.out), "labels_color.txt"),
              "w") as f:
        f.write("\n".join(ds.classes) + "\n")

    dl = torch.utils.data.DataLoader(
        ds, batch_size=64, shuffle=True,
        transform=torchvision.transforms.Compose([
            torchvision.transforms.Resize((96, 96)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(
                [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ColorNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item()
        print(f"epoch {ep+1}/{args.epochs} loss={tot/len(dl):.4f}")

    model.eval().cpu()
    dummy = torch.randn(1, 3, 96, 96)
    torch.onnx.export(
        model, dummy, args.out,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17,
    )
    print(f"exported {args.out}")
    print("Next: inside the DeepStream container run")
    print("  trtexec --onnx=color_classifier.onnx "
          "--saveEngine=color_classifier.onnx_b1_gpu0_fp16.engine "
          "--fp16")


if __name__ == "__main__":
    main()
