"""Test: metryki, macierz pomylek, ROC/PR, bootstrap CI, bledne predykcje, krzywe uczenia, eksport ONNX."""
import sys, json, numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score,
                             roc_curve, precision_recall_curve, f1_score, accuracy_score)
from data import loaders, CLASSES
from model import build

name = sys.argv[1] if len(sys.argv) > 1 else "resnet18"
data = sys.argv[2] if len(sys.argv) > 2 else "bloodmnist_224.npz"
out = "outputs"
dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(f"{out}/best_{name}.pt", map_location=dev, weights_only=False)
model = build(name).to(dev)
model.load_state_dict(ck["state"])
model.eval()
dl, _, _ = loaders(data, 64, 0)
probs, ys = [], []
with torch.no_grad():
    for x, y in dl["test"]:
        probs.append(torch.softmax(model(x.to(dev)), 1).cpu().numpy())
        ys += y.tolist()
P, y = np.concatenate(probs), np.array(ys)
pred = P.argmax(1)
rep = classification_report(y, pred, target_names=CLASSES, output_dict=True)
rng = np.random.default_rng(0)
boot = []
for _ in range(1000):
    i = rng.integers(0, len(y), len(y))
    boot.append(f1_score(y[i], pred[i], average="macro"))
res = dict(acc=accuracy_score(y, pred), macro_f1=rep["macro avg"]["f1-score"],
           auc=roc_auc_score(y, P, multi_class="ovr", average="macro"),
           f1_ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], report=rep)
json.dump(res, open(f"{out}/test_{name}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "report"}, indent=1))

fig, ax = plt.subplots(figsize=(8, 8))
ConfusionMatrixDisplay(confusion_matrix(y, pred), display_labels=CLASSES).plot(ax=ax, xticks_rotation=45, colorbar=False)
plt.tight_layout(); plt.savefig(f"{out}/confusion_{name}.png", dpi=150); plt.close()

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5))
for k, c in enumerate(CLASSES):
    t = (y == k).astype(int)
    f, tp, _ = roc_curve(t, P[:, k])
    a1.plot(f, tp, label=c)
    pr, rc, _ = precision_recall_curve(t, P[:, k])
    a2.plot(rc, pr, label=c)
a1.set(title="ROC (OvR)", xlabel="FPR", ylabel="TPR")
a2.set(title="PR", xlabel="Recall", ylabel="Precision")
a1.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{out}/roc_pr_{name}.png", dpi=150); plt.close()

h = json.load(open(f"{out}/history_{name}.json"))["history"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
a1.plot([e["train_loss"] for e in h], label="train"); a1.plot([e["val_loss"] for e in h], label="val"); a1.set_title("Loss"); a1.legend()
a2.plot([e["train_f1"] for e in h], label="train"); a2.plot([e["val_f1"] for e in h], label="val"); a2.set_title("Macro-F1"); a2.legend()
plt.tight_layout(); plt.savefig(f"{out}/curves_{name}.png", dpi=150); plt.close()

wrong = np.where(pred != y)[0]
worst = wrong[np.argsort(-P[wrong, pred[wrong]])][:10]  # najpewniejsze bledy
imgs = dl["test"].dataset.x
fig, axs = plt.subplots(2, 5, figsize=(15, 6.5))
for ax, i in zip(axs.ravel(), worst):
    ax.imshow(imgs[i]); ax.axis("off")
    ax.set_title(f"true: {CLASSES[y[i]]}\npred: {CLASSES[pred[i]]} ({P[i, pred[i]]:.2f})", fontsize=8)
plt.tight_layout(); plt.savefig(f"{out}/errors_{name}.png", dpi=150); plt.close()

model.cpu()
torch.onnx.export(model, torch.randn(1, 3, 224, 224), f"{out}/{name}.onnx", input_names=["image"],
                  output_names=["logits"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
json.dump(dict(mean=ck["mean"], std=ck["std"], classes=CLASSES, model=name), open(f"{out}/preproc.json", "w"))
