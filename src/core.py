"""Wspolna logika aplikacji: preprocessing, predykcja (ONNX Runtime), Grad-CAM, etykiety z nazw plikow."""
import json, os, sys
import numpy as np
import onnxruntime as ort
from PIL import Image

SRC = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SRC, "..", "outputs")
pp = json.load(open(os.path.join(OUT, "preproc.json")))
CLASSES = pp["classes"]
sess = ort.InferenceSession(os.path.join(OUT, f"{pp['model']}.onnx"), providers=["CPUExecutionProvider"])
MEAN, STD = np.array(pp["mean"], np.float32), np.array(pp["std"], np.float32)
UNSURE = 0.70  # ponizej tej pewnosci wynik jest oznaczany jako niepewny
EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def preprocess(img):
    x = np.asarray(img.convert("RGB").resize((224, 224)), np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def predict(img):
    """PIL.Image -> wektor prawdopodobienstw (8 klas)."""
    lg = sess.run(None, {"image": preprocess(img)})[0][0]
    p = np.exp(lg - lg.max())
    return p / p.sum()


_torch = {}


def gradcam(img, cls):
    """Grad-CAM (ostatnia warstwa konwolucyjna) -> mapa [224,224] w 0..1. Wymaga torch + checkpointu .pt."""
    import torch
    if "m" not in _torch:
        sys.path.insert(0, SRC)
        from model import build
        ck = torch.load(os.path.join(OUT, f"best_{pp['model']}.pt"), map_location="cpu", weights_only=False)
        m = build(pp["model"])
        m.load_state_dict(ck["state"])
        m.eval()
        _torch["m"] = m
    m = _torch["m"]
    layer = m.layer4 if hasattr(m, "layer4") else m.features[-1]
    store = {}
    h = layer.register_forward_hook(lambda mod, i, o: store.update(a=o))
    try:
        out = m(torch.from_numpy(preprocess(img)))
        g = torch.autograd.grad(out[0, cls], store["a"])[0]
    finally:
        h.remove()
    cam = torch.relu((g.mean((2, 3), keepdim=True) * store["a"]).sum(1))[0].detach().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR), np.float32) / 255.0


def overlay(img, cam):
    v = cam
    heat = np.stack([np.clip(1.5 - abs(4 * v - 3), 0, 1), np.clip(1.5 - abs(4 * v - 2), 0, 1),
                     np.clip(1.5 - abs(4 * v - 1), 0, 1)], -1)
    base = np.asarray(img.convert("RGB").resize((224, 224)), np.float32) / 255.0
    return Image.fromarray((np.clip(0.55 * base + 0.45 * heat, 0, 1) * 255).astype(np.uint8))


def true_label(path):
    """Etykieta z nazwy pliku lub folderu (np. neutrophil_03.png, .../monocyte/x.png); None gdy nieznana."""
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    parts = [stem.split("__")[-1]] if "__" in stem else []  # np. mix_007__monocyte.png
    for part in parts + [stem, os.path.basename(os.path.dirname(path)).lower()]:
        part = part.replace(" ", "_")
        for c in CLASSES:
            if part.startswith(c.replace(" ", "_")):
                return c
    return None


