"""EDA: rozklad klas, jakosc (duplikaty, wyciek miedzy zbiorami, outliery), probki, PCA/t-SNE na pikselach."""
import sys, os, hashlib, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from data import load_npz, CLASSES, train_stats

data = load_npz(sys.argv[1] if len(sys.argv) > 1 else "bloodmnist_224.npz")
out = "outputs"
os.makedirs(out, exist_ok=True)
rep = {"counts": {s: np.bincount(y, minlength=8).tolist() for s, (_, y) in data.items()}}

fig, ax = plt.subplots(figsize=(9, 4))
w = 0.27
for k, (s, (_, y)) in enumerate(data.items()):
    ax.bar(np.arange(8) + k * w, np.bincount(y, minlength=8), w, label=s)
ax.set_xticks(np.arange(8) + w); ax.set_xticklabels(CLASSES, rotation=35, ha="right"); ax.legend()
plt.tight_layout(); plt.savefig(f"{out}/eda_class_dist.png", dpi=150); plt.close()

h = {s: [hashlib.md5(im.tobytes()).hexdigest() for im in x] for s, (x, _) in data.items()}
rep["dups_within"] = {s: len(v) - len(set(v)) for s, v in h.items()}
rep["leak_train_val"] = len(set(h["train"]) & set(h["val"]))
rep["leak_train_test"] = len(set(h["train"]) & set(h["test"]))
rep["shape"] = list(data["train"][0].shape[1:])
rep["mean_std_train"] = train_stats(data["train"][0])
bright = np.array([im.mean() for im in data["train"][0]])
z = (bright - bright.mean()) / bright.std()
rep["brightness_outliers_abs_z_gt_4"] = np.where(abs(z) > 4)[0].tolist()

rng = np.random.default_rng(0)
fig, axs = plt.subplots(8, 8, figsize=(12, 12))
for c in range(8):
    idx = rng.choice(np.where(data["train"][1] == c)[0], 8, replace=False)
    for j, i in enumerate(idx):
        axs[c, j].imshow(data["train"][0][i]); axs[c, j].axis("off")
    axs[c, 0].set_title(CLASSES[c], fontsize=7, loc="left")
plt.tight_layout(); plt.savefig(f"{out}/eda_samples.png", dpi=120); plt.close()

sub = rng.choice(len(data["train"][1]), 3000, replace=False)
X = np.stack([np.asarray(Image.fromarray(data["train"][0][i]).resize((32, 32))) for i in sub]).reshape(len(sub), -1) / 255.0
ys = data["train"][1][sub]
Xp = PCA(50, random_state=0).fit_transform(X)
for nm, E in [("pca", Xp[:, :2]), ("tsne", TSNE(2, random_state=0, init="pca").fit_transform(Xp))]:
    plt.figure(figsize=(7, 6))
    sc = plt.scatter(E[:, 0], E[:, 1], c=ys, cmap="tab10", s=5)
    plt.legend(sc.legend_elements()[0], CLASSES, fontsize=7); plt.title(nm)
    plt.savefig(f"{out}/eda_{nm}.png", dpi=150); plt.close()
json.dump(rep, open(f"{out}/eda_report.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
