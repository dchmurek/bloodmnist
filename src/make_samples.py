"""Cuts test samples into sample_images/: 25 per class, _mixed (random order) and _hard (all model errors on the test set).
Usage (from the project root; needs bloodmnist_224.npz):
  python src/make_samples.py              # _mixed = 300 random images (default, keeps the repo small)
  python src/make_samples.py --mixed 0    # _mixed = the WHOLE test set (3421 images, ~190 MB)"""
import argparse, json, os, shutil, numpy as np, onnxruntime as ort
from PIL import Image

pp = json.load(open("outputs/preproc.json"))
C = pp["classes"]
mean, std = np.array(pp["mean"], np.float32), np.array(pp["std"], np.float32)
d = np.load("bloodmnist_224.npz")
X, Y = d["test_images"], d["test_labels"].ravel()
sess = ort.InferenceSession(f"outputs/{pp['model']}.onnx", providers=["CPUExecutionProvider"])

pred = []
for i in range(0, len(X), 64):
    x = ((X[i:i + 64].astype(np.float32) / 255.0 - mean) / std).transpose(0, 3, 1, 2).astype(np.float32)
    pred += sess.run(None, {"image": x})[0].argmax(1).tolist()
pred = np.array(pred)
print("test accuracy (ONNX):", (pred == Y).mean())

shutil.rmtree("sample_images", ignore_errors=True)
rng = np.random.default_rng(0)
for k, c in enumerate(C):
    os.makedirs(f"sample_images/{c.replace(' ', '_')}", exist_ok=True)
    for j, i in enumerate(rng.choice(np.where(Y == k)[0], 25, replace=False)):
        Image.fromarray(X[i]).save(f"sample_images/{c.replace(' ', '_')}/{c.replace(' ', '_')}_{j:02d}.png")
os.makedirs("sample_images/_mixed", exist_ok=True)
ap = argparse.ArgumentParser()
ap.add_argument("--mixed", type=int, default=300, help="number of images in _mixed (0 = all)")
n_mixed = ap.parse_args().mixed or len(X)
for n, i in enumerate(rng.permutation(len(X))[:n_mixed]):  # random order; the label after "__" is used for accuracy
    Image.fromarray(X[i]).save(f"sample_images/_mixed/mix_{n:04d}__{C[Y[i]].replace(' ', '_')}.png")
os.makedirs("sample_images/_hard", exist_ok=True)
for i in np.where(pred != Y)[0]:
    t = C[Y[i]].replace(" ", "_")
    Image.fromarray(X[i]).save(f"sample_images/_hard/{t}_test{i}_model-{C[pred[i]].replace(' ', '_')}.png")
print("errors saved:", int((pred != Y).sum()))
