"""Interpretability figure (Section 6, Fig. 3): original | Grad-CAM (ViT branch) | graph saliency | overlay.

Grad-CAM is computed on the ViT patch tokens (14 x 14 grid) w.r.t. the predicted-class logit.
Graph saliency perturbs one node at a time (features set to zero) and records the drop in the
predicted-class probability; the value is painted onto that node's superpixel.

  python explain.py --ckpt runs/cast/best.pt --images a.jpg b.jpg --out figs/
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from castformerpp.baselines import build_model
from castformerpp.data import CastingDataset, DataCfg
from castformerpp.graph import GraphCfg


def norm01(a):
    a = a - a.min()
    return a / (a.max() + 1e-8)


def gradcam(model, tokens, x, adj, mask, cls):
    tokens = tokens.detach().requires_grad_(True)
    logits = model.fuse(tokens, x, adj, mask)
    cls = logits.argmax(1).item() if cls is None else cls
    model.zero_grad()
    logits[0, cls].backward()
    w = tokens.grad.mean(dim=1, keepdim=True)                       # (1,1,d)
    cam = F.relu((tokens * w).sum(-1))                              # (1,N)
    s = int(cam.shape[1] ** 0.5)
    cam = F.interpolate(cam.view(1, 1, s, s), size=224, mode="bilinear", align_corners=False)
    return norm01(cam[0, 0].detach().cpu().numpy()), cls


@torch.no_grad()
def graph_saliency(model, tokens, x, adj, mask, seg, cls):
    K = x.shape[1]
    base = torch.softmax(model.fuse(tokens, x, adj, mask), -1)[0, cls]
    valid = mask[0].nonzero().flatten()
    xs = x.repeat(len(valid), 1, 1)
    xs[torch.arange(len(valid)), valid] = 0.0                       # zero node i's features
    probs = torch.softmax(model.fuse(tokens.expand(len(valid), -1, -1), xs,
                                     adj.expand(len(valid), -1, -1),
                                     mask.expand(len(valid), -1)), -1)[:, cls]
    drop = (base - probs).clamp(min=0).cpu().numpy()
    sal = np.zeros(K, np.float32)
    sal[valid.cpu().numpy()] = drop
    seg = seg.cpu().numpy()
    m = np.zeros(seg.shape, np.float32)
    ok = seg >= 0
    m[ok] = sal[seg[ok]]
    return norm01(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", default="figs")
    ap.add_argument("--model", default=None, help="default: taken from the checkpoint")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    name = args.model or a["model"]
    assert name in {"castformerpp", "castformerpp_grid"}, "explain.py needs a graph + ViT model"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, gmode, (mean, std) = build_model(name, len(ck["classes"]), pretrained=False, vit_name=a["vit"])
    model.load_state_dict(ck["model"])
    model.to(device).eval()

    cfg = DataCfg(mean=tuple(ck["mean"]), std=tuple(ck["std"]),
                  graph=GraphCfg(num_nodes=a["num_nodes"], delta=a["delta"], lam=a["lam"], mode=gmode))
    ds = CastingDataset([(p, 0) for p in args.images], cfg, train=False, return_segments=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)

    for i, path in enumerate(args.images):
        b = {k: (v[None].to(device) if torch.is_tensor(v) else v) for k, v in ds[i].items()}
        tokens = model.vit_tokens(b["img"])
        cam, cls = gradcam(model, tokens, b["x"], b["adj"], b["mask"], None)
        sal = graph_saliency(model, tokens.detach(), b["x"], b["adj"], b["mask"], b["seg"][0], cls)
        rgb = ((b["img"][0].cpu().numpy().transpose(1, 2, 0) * np.array(std) + np.array(mean))
               .clip(0, 1))
        fig, ax = plt.subplots(1, 4, figsize=(14, 3.7))
        ax[0].imshow(rgb); ax[0].set_title(f"(a) input -> {ck['classes'][cls]}")
        ax[1].imshow(cam, cmap="jet"); ax[1].set_title("(b) Grad-CAM (ViT)")
        ax[2].imshow(sal, cmap="jet"); ax[2].set_title("(c) graph saliency")
        ax[3].imshow(rgb); ax[3].imshow(sal, cmap="jet", alpha=0.45); ax[3].set_title("(d) overlay")
        for x_ in ax:
            x_.axis("off")
        fig.tight_layout()
        fig.savefig(Path(args.out) / f"{i:03d}_{Path(path).stem}_explain.png", dpi=200)
        plt.close(fig)
        print("saved", Path(args.out) / f"{i:03d}_{Path(path).stem}_explain.png")


if __name__ == "__main__":
    main()
