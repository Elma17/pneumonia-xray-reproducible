"""Train and evaluate a pneumonia classifier over several seeds.

Usage:
    python train.py                                   # defaults: resnet18, 128px, seeds 0 1 2
    python train.py --model smallcnn --size 28 --epochs 3 --subset 500   # laptop smoke test
    python train.py --verify                          # also re-run seed 0 and check it is identical

Protocol (fixed before looking at test results):
  * official MedMNIST train / val / test split
  * model selection: the epoch with the best validation AUC
  * the test set is evaluated exactly once per seed, with the selected weights
  * report mean +- std over seeds, because a single seed can be lucky
"""

import argparse
import copy
import hashlib
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from src.data import get_loaders
from src.metrics import compute_metrics, plot_confusion_and_roc, plot_curves
from src.model import build_model
from src.reproducibility import environment_info, seed_everything


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet18", choices=["resnet18", "smallcnn"])
    p.add_argument("--size", type=int, default=128, choices=[28, 64, 128, 224])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--subset", type=int, default=None, help="smoke test only: first N images per split")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--out", default="./results")
    p.add_argument("--verify", action="store_true", help="re-run the first seed and assert identical results")
    return p.parse_args()


def train_labels(loader):
    ds = loader.dataset
    if isinstance(ds, torch.utils.data.Subset):
        return ds.dataset.labels[list(ds.indices)].ravel()
    return ds.labels.ravel()


@torch.no_grad()
def predict(model, loader, device, criterion):
    """Return (mean loss, true labels, P(pneumonia)) over a loader."""
    model.eval()
    losses, ys, probs = [], [], []
    for x, y in loader:
        x, y = x.to(device), y.squeeze(1).long().to(device)
        logits = model(x)
        losses.append(criterion(logits, y).item() * len(y))
        probs.append(torch.softmax(logits, 1)[:, 1].cpu())
        ys.append(y.cpu())
    y = torch.cat(ys).numpy()
    return sum(losses) / len(y), y, torch.cat(probs).numpy()


def weights_fingerprint(model) -> str:
    """SHA-256 of all weights: two runs are bit-identical iff the hashes match."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def run_one_seed(args, seed, device, out_dir, save_plots=True):
    g = seed_everything(seed)
    train_dl, val_dl, test_dl = get_loaders(
        args.size, args.batch_size, g, args.num_workers, args.data_root, args.subset
    )
    model = build_model(args.model).to(device)

    # Pneumonia is ~3x more common than normal in the training split.
    # Inverse-frequency class weights stop the model from just predicting "pneumonia".
    counts = np.bincount(train_labels(train_dl), minlength=2)
    class_w = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32, device=device)
    train_criterion = nn.CrossEntropyLoss(weight=class_w)
    eval_criterion = nn.CrossEntropyLoss()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    history = {"train_loss": [], "val_loss": [], "val_auc": [], "val_acc": []}
    best = {"auc": -1.0, "epoch": -1, "state": None}

    for epoch in range(1, args.epochs + 1):
        model.train()
        running, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.squeeze(1).long().to(device)
            opt.zero_grad()
            loss = train_criterion(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * len(y)
            n += len(y)
        sched.step()

        val_loss, yv, pv = predict(model, val_dl, device, eval_criterion)
        vm = compute_metrics(yv, pv)
        history["train_loss"].append(running / n)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(vm["auc"])
        history["val_acc"].append(vm["accuracy"])
        print(f"  seed {seed} | epoch {epoch:2d} | train loss {running / n:.4f} | "
              f"val loss {val_loss:.4f} | val AUC {vm['auc']:.4f} | val acc {vm['accuracy']:.4f}")

        if vm["auc"] > best["auc"]:
            best = {"auc": vm["auc"], "epoch": epoch, "state": copy.deepcopy(model.state_dict())}

    # Evaluate the selected checkpoint on the test set - once.
    model.load_state_dict(best["state"])
    _, yt, pt = predict(model, test_dl, device, eval_criterion)
    test = compute_metrics(yt, pt)
    result = {
        "seed": seed,
        "best_epoch": best["epoch"],
        "best_val_auc": best["auc"],
        "test": test,
        "weights_sha256_16": weights_fingerprint(model),
    }

    if save_plots:
        os.makedirs(out_dir, exist_ok=True)
        plot_curves(history, os.path.join(out_dir, f"curves_seed{seed}.png"))
        plot_confusion_and_roc(yt, pt, os.path.join(out_dir, f"test_seed{seed}.png"),
                               title=f"{args.model} @ {args.size}px, seed {seed}")
        with open(os.path.join(out_dir, f"seed{seed}.json"), "w") as f:
            json.dump({**result, "history": history}, f, indent=2)
        os.makedirs("checkpoints", exist_ok=True)
        torch.save(best["state"], f"checkpoints/{args.model}_{args.size}px_seed{seed}.pt")
    return result


def summarize(results, args, env, out_dir):
    keys = ["accuracy", "auc", "sensitivity", "specificity", "f1"]
    summary = {}
    for k in keys:
        vals = np.array([r["test"][k] for r in results])
        summary[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"config": vars(args), "environment": env, "summary": summary,
                   "per_seed": results}, f, indent=2)

    lines = [f"# Results: {args.model} @ {args.size}px, {args.epochs} epochs, seeds {args.seeds}", "",
             "| metric | " + " | ".join(f"seed {r['seed']}" for r in results) + " | mean ± std |",
             "|---|" + "---|" * (len(results) + 1)]
    for k in keys:
        row = " | ".join(f"{r['test'][k]:.4f}" for r in results)
        lines.append(f"| {k} | {row} | {summary[k]['mean']:.4f} ± {summary[k]['std']:.4f} |")
    lines += ["", "Weight fingerprints (SHA-256, first 16 hex): " +
              ", ".join(f"seed {r['seed']}: `{r['weights_sha256_16']}`" for r in results)]
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = environment_info()
    print(f"device: {device} | {json.dumps(env)}")

    out_dir = os.path.join(args.out, f"{args.model}_{args.size}px")
    os.makedirs(out_dir, exist_ok=True)

    results = []
    for seed in args.seeds:
        t0 = time.time()
        results.append(run_one_seed(args, seed, device, out_dir))
        print(f"seed {seed} done in {time.time() - t0:.0f}s: test {results[-1]['test']}")
    summarize(results, args, env, out_dir)

    if args.verify:
        seed = args.seeds[0]
        print(f"\nVerifying reproducibility: re-training seed {seed} from scratch ...")
        again = run_one_seed(args, seed, device, out_dir, save_plots=False)
        same = again["weights_sha256_16"] == results[0]["weights_sha256_16"] and again["test"] == results[0]["test"]
        verdict = "IDENTICAL" if same else "DIFFERENT"
        msg = (f"Re-run of seed {seed}: weights {again['weights_sha256_16']} vs "
               f"{results[0]['weights_sha256_16']} -> {verdict}")
        print(msg)
        with open(os.path.join(out_dir, "reproducibility_check.txt"), "w") as f:
            f.write(msg + "\n")
        if not same:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
