"""XAI: Grad-CAM + Integrated Gradients (Captum), deletion test vs random order, weight randomization sanity check."""
import sys, numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from captum.attr import LayerGradCam, IntegratedGradients, LayerAttribution
from data import load_npz, CLASSES, make_tf
from model import build

name = sys.argv[1] if len(sys.argv) > 1 else "resnet18"
data = sys.argv[2] if len(sys.argv) > 2 else "bloodmnist_224.npz"
ck = torch.load(f"outputs/best_{name}.pt", map_location="cpu", weights_only=False)
m = build(name); m.load_state_dict(ck["state"]); m.eval()
rnd = build(name).eval()  # random weights = sanity check
tf = make_tf(ck["mean"], ck["std"], False)
X, Y = load_npz(data)["test"]
layer = m.layer4 if name == "resnet18" else m.features[-1]
rlayer = rnd.layer4 if name == "resnet18" else rnd.features[-1]


def prep(i):
    return tf(torch.from_numpy(X[i]).permute(2, 0, 1)).unsqueeze(0)


with torch.no_grad():
    pred = np.array([m(prep(i)).argmax().item() for i in range(300)])
wrong = list(map(int, np.where(pred != Y[:300])[0][:1]))
idx = [int(np.where(Y[:300] == c)[0][0]) for c in range(0, 8, 2)] + wrong  # 4 correct + 1 misclassified (if any)


def cam(model, lay, x, t):
    a = LayerGradCam(model, lay).attribute(x, target=t)
    return LayerAttribution.interpolate(a, (224, 224)).detach()[0, 0].clamp(min=0).numpy()


fig, axs = plt.subplots(len(idx), 4, figsize=(12, 3 * len(idx)))
for r, i in enumerate(idx):
    x = prep(i).requires_grad_(True)
    t = int(m(x).argmax())
    g = cam(m, layer, x, t)
    gr = cam(rnd, rlayer, x.detach().clone().requires_grad_(True), t)
    ig = IntegratedGradients(m).attribute(x, target=t, n_steps=32).abs().sum(1)[0].detach().numpy()
    for c, (im, ttl) in enumerate([(X[i], f"true {CLASSES[Y[i]]} / pred {CLASSES[t]}"), (g, "Grad-CAM"),
                                   (ig, "Integrated Gradients"), (gr, "Grad-CAM (random weights)")]):
        axs[r, c].imshow(im, cmap=None if c == 0 else "jet"); axs[r, c].set_title(ttl, fontsize=8); axs[r, c].axis("off")
plt.tight_layout(); plt.savefig("outputs/xai.png", dpi=130); plt.close()


def deletion(i, order_fn):
    """Zeroes 28x28 blocks by Grad-CAM importance (or randomly); returns p(class) after each step."""
    x = prep(i)
    t = int(m(x).argmax())
    g = cam(m, layer, x.clone().requires_grad_(True), t)
    order = order_fn(g.reshape(8, 28, 8, 28).mean((1, 3)).ravel())
    xm, s = x.clone(), []
    for b in [None] + list(order):
        if b is not None:
            r, c = divmod(int(b), 8)
            xm[..., r * 28:(r + 1) * 28, c * 28:(c + 1) * 28] = 0
        with torch.no_grad():
            s.append(torch.softmax(m(xm), 1)[0, t].item())
    return s


rng = np.random.default_rng(0)
plt.plot(np.mean([deletion(i, lambda b: np.argsort(-b)) for i in idx], 0), marker="o", label="by Grad-CAM")
plt.plot(np.mean([deletion(i, lambda b: rng.permutation(len(b))) for i in idx], 0), marker="x", label="random order")
plt.legend(); plt.xlabel("removed blocks"); plt.ylabel("p(class)"); plt.title("Deletion test")
plt.savefig("outputs/xai_deletion.png", dpi=150)
