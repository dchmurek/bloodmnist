"""Eksport best_<model>.pt -> ONNX + preproc.json oraz kontrola zgodnosci PyTorch vs ONNX Runtime.
Uzycie (z katalogu projektu): python src/export_onnx.py [model] [katalog_outputs]"""
import sys, json, numpy as np, torch, onnxruntime as ort
sys.path.insert(0, "src")
from model import build
from data import CLASSES

name = sys.argv[1] if len(sys.argv) > 1 else "resnet18"
out = sys.argv[2] if len(sys.argv) > 2 else "outputs"
ck = torch.load(f"{out}/best_{name}.pt", map_location="cpu", weights_only=False)
m = build(name)
m.load_state_dict(ck["state"])
m.eval()
json.dump(dict(mean=ck["mean"], std=ck["std"], classes=CLASSES, model=name), open(f"{out}/preproc.json", "w"))
x = torch.randn(2, 3, 224, 224)
torch.onnx.export(m, x, f"{out}/{name}.onnx", input_names=["image"], output_names=["logits"],
                  dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
s = ort.InferenceSession(f"{out}/{name}.onnx", providers=["CPUExecutionProvider"])
d = np.abs(s.run(None, {"image": x.numpy()})[0] - m(x).detach().numpy()).max()
print(f"max |torch - onnx| = {d:.2e}")
