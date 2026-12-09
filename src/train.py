"""Trening: AdamW + warmup + CosineAnnealing, AMP, early stopping, best checkpoint wg val macro-F1."""
import argparse, json, os, time
import torch, torch.nn as nn
from sklearn.metrics import f1_score
from data import loaders
from model import build

p = argparse.ArgumentParser()
p.add_argument("--data", default="bloodmnist_224.npz")
p.add_argument("--model", default="resnet18")
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--wd", type=float, default=1e-4)
p.add_argument("--warmup", type=int, default=3)
p.add_argument("--patience", type=int, default=8)
p.add_argument("--out", default="outputs")
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()

os.makedirs(a.out, exist_ok=True)
torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
dl, mean, std = loaders(a.data, a.batch)
model = build(a.model).to(dev)
n_params = sum(x.numel() for x in model.parameters())
crit = nn.CrossEntropyLoss(label_smoothing=0.05)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
warm = torch.optim.lr_scheduler.LinearLR(opt, 0.1, 1.0, total_iters=a.warmup)
cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs - a.warmup)
sched = torch.optim.lr_scheduler.SequentialLR(opt, [warm, cos], milestones=[a.warmup])
scaler = torch.amp.GradScaler(enabled=dev == "cuda")


def run(split, train):
    model.train(train)
    loss_sum, n, P, Y = 0.0, 0, [], []
    with torch.enable_grad() if train else torch.no_grad():
        for x, y in dl[split]:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            if train:
                opt.zero_grad(set_to_none=True)
            with torch.autocast(dev, enabled=dev == "cuda"):
                out = model(x)
                loss = crit(out, y)
            if train:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            loss_sum += loss.item() * len(y)
            n += len(y)
            P += out.argmax(1).cpu().tolist()
            Y += y.cpu().tolist()
    acc = sum(p == t for p, t in zip(P, Y)) / n
    return loss_sum / n, acc, f1_score(Y, P, average="macro")


hist, best, bad = [], -1, 0
print(f"device={dev} params={n_params:,}")
for ep in range(a.epochs):
    t0 = time.time()
    tl, ta, tf = run("train", True)
    vl, va, vf = run("val", False)
    sched.step()
    hist.append(dict(epoch=ep + 1, lr=opt.param_groups[0]["lr"], train_loss=tl, train_acc=ta, train_f1=tf,
                     val_loss=vl, val_acc=va, val_f1=vf))
    print(f"ep{ep+1:02d} {time.time()-t0:.0f}s tl={tl:.3f} vl={vl:.3f} vacc={va:.4f} vF1={vf:.4f}")
    if vf > best:
        best, bad = vf, 0
        torch.save(dict(state=model.state_dict(), model=a.model, mean=mean, std=std, val_f1=vf, epoch=ep + 1),
                   f"{a.out}/best_{a.model}.pt")
    else:
        bad += 1
        if bad >= a.patience:
            print("early stopping")
            break
json.dump(dict(args=vars(a), params=n_params, history=hist, best_val_f1=best),
          open(f"{a.out}/history_{a.model}.json", "w"), indent=1)
