"""Train and evaluate CASTformer++, its ablations, or a baseline.

Paper protocol (default): stratified 80:20 split, Adam lr 1e-4 + cosine annealing, batch 32,
up to 100 epochs, early stopping (patience 10) on the validation loss, mixed precision.
In the paper the 20% subset is both the early-stopping set and the reported set; pass
--val_size 0.1 to hold out a separate validation subset and keep the 20% as a clean test set.

  python train.py --data /path/to/casting --model castformerpp --out runs/cast
  python train.py --data /path/to/casting --model swin_t --out runs/swin
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from castformerpp.baselines import ALL_MODELS, VIT_B16, build_model
from castformerpp.data import CastingDataset, DataCfg, scan_folder, stratified_split
from castformerpp.graph import GraphCfg
from castformerpp.metrics import (compute_metrics, count_flops, count_params_m, latency_ms,
                                  predict, to_device)


def seed_everything(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with one sub-folder per class")
    ap.add_argument("--model", default="castformerpp", choices=ALL_MODELS)
    ap.add_argument("--out", default="runs/exp")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0, help="training seed")
    ap.add_argument("--split_seed", type=int, default=42, help="seed of the stratified split")
    ap.add_argument("--val_size", type=float, default=0.0, help="0 = paper protocol")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--num_nodes", type=int, default=75)
    ap.add_argument("--delta", type=float, default=50.0)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--vit", default=VIT_B16, help="timm ViT name (smoke tests: vit_tiny_patch16_224)")
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N images per class")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, needs_graph, gmode, (mean, std) = build_model(
        args.model, num_classes=4, pretrained=not args.no_pretrained, vit_name=args.vit)
    items, classes = scan_folder(args.data)
    if args.limit:
        keep, seen = [], {}
        for p, c in items:
            if seen.get(c, 0) < args.limit:
                keep.append((p, c))
                seen[c] = seen.get(c, 0) + 1
        items = keep
    # the number of classes comes from the data
    if len(classes) != 4:
        print(f"note: found {len(classes)} classes {classes}; re-building the classifier head")
        model, needs_graph, gmode, (mean, std) = build_model(
            args.model, num_classes=len(classes), pretrained=not args.no_pretrained, vit_name=args.vit)
    model.to(device)

    tr, va, te = stratified_split(items, 0.2, args.val_size, args.split_seed, out / "split.json")
    dcfg = DataCfg(mean=mean, std=std,
                   graph=GraphCfg(num_nodes=args.num_nodes, delta=args.delta, lam=args.lam, mode=gmode))
    mk = lambda it, train: DataLoader(
        CastingDataset(it, dcfg, train=train, build_graphs=needs_graph),
        batch_size=args.batch_size, shuffle=train, num_workers=args.workers,
        pin_memory=device.type == "cuda", drop_last=False, persistent_workers=args.workers > 0)
    train_dl, test_dl = mk(tr, True), mk(te, False)
    val_dl = mk(va, False) if va else test_dl        # paper protocol: monitor the 20% subset
    print(f"{args.model}: train {len(tr)} | val {len(va) or len(te)} "
          f"({'held-out' if va else 'same as test'}) | test {len(te)} | classes {classes}")

    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best, best_state, bad, hist = float("inf"), None, 0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, run, n = time.time(), 0.0, 0
        for batch in train_dl:
            b = to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(b["img"], b["x"], b["adj"], b["mask"])
            loss = loss_fn(logits.float(), b["y"])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run += loss.item() * len(b["y"])
            n += len(b["y"])
        sched.step()
        probs, y, vloss = predict(model, val_dl, device, loss_fn)
        vacc = 100.0 * (probs.argmax(1) == y).mean()
        hist.append({"epoch": ep, "train_loss": run / n, "val_loss": vloss, "val_acc": vacc,
                     "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0})
        print(f"ep {ep:3d} train {run / n:.4f} val {vloss:.4f} acc {vacc:.2f} ({time.time() - t0:.0f}s)")
        if vloss < best:
            best, bad = vloss, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"model": best_state, "args": vars(args), "classes": classes, "mean": mean,
                        "std": std}, out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stopping at epoch {ep}")
                break

    model.load_state_dict(best_state)
    probs, y, _ = predict(model, test_dl, device)
    res = compute_metrics(probs, y, classes)
    ex = next(iter(test_dl))
    res.update({"model": args.model, "params_M": count_params_m(model),
                "flops_G_torch": count_flops(model, ex, device),
                "latency_ms_bs1_forward_only": latency_ms(model, ex, device),
                "seed": args.seed, "protocol": "paper (val=test)" if not va else "held-out test",
                "epochs_run": len(hist)})
    res["gmacs"] = res["flops_G_torch"] / 2
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    (out / "history.json").write_text(json.dumps(hist, indent=2))
    print(json.dumps({k: res[k] for k in ("accuracy", "f1_macro", "auc_ovr_macro", "params_M",
                                          "gmacs", "latency_ms_bs1_forward_only")}, indent=2))


if __name__ == "__main__":
    main()
