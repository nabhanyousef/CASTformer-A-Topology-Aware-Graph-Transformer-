# CASTformer++ — reference implementation

PyTorch code following the paper "CASTformer++: A Topology-Aware Graph-Transformer Framework for
Automated Surface Defect Classification in Investment Casting".

| Paper section | File |
|---|---|
| 3 Dataset (CLAHE, augmentation, stratified split) | `castformerpp/data.py` |
| 4.2 Graph Construction Module (Sobel+Laplacian, SLIC, adjacency), Eq. 1 | `castformerpp/graph.py` |
| 4.2 GAT, Eqs. 2-3 · 4.3 ViT-M · 4.4 CFA, Eqs. 6-8 · 4.5 head | `castformerpp/model.py` |
| Table 1 baselines, Table 3 ablations | `castformerpp/baselines.py` |
| Accuracy / F1 / AUC, params, FLOPs, latency (Tables 1-2) | `castformerpp/metrics.py` |
| Training (Section 5) | `train.py` |
| Grad-CAM + graph saliency (Fig. 3) | `explain.py` |

## Setup
```
pip install -r requirements.txt
```
Data layout: `data_root/<class_name>/*.jpg` (porosity, shrinkage, crack, misrun).
ViT-B/16 ImageNet-21k weights are downloaded by `timm` on first use.

## Run
```
python train.py --data data_root --model castformerpp --out runs/cast
python train.py --data data_root --model castformerpp_concat --out runs/abl_concat   # no CFA
python train.py --data data_root --model castformerpp_grid   --out runs/abl_grid     # no SLIC
python train.py --data data_root --model gat_only            --out runs/gat
python train.py --data data_root --model vit_b16             --out runs/vit            # ViT-only
python train.py --data data_root --model resnet50|efficientnet_b4|swin_t --out runs/x
python explain.py --ckpt runs/cast/best.pt --images a.jpg b.jpg --out figs
```
Each run writes `metrics.json` (accuracy, macro-F1, OvR AUC, confusion matrix, params, FLOPs,
latency), `history.json`, `best.pt` and `split.json`.
Use `--seed 0..4` for multi-seed runs (the paper lists this as future work).

Smoke test without real data (CPU, minutes):
```
python scripts/make_synthetic_data.py /tmp/syn 12
python train.py --data /tmp/syn --model castformerpp --epochs 2 --batch_size 8 --workers 2 \
       --vit vit_tiny_patch16_224 --no_pretrained
```

## Settings taken from the paper
Adam, lr 1e-4, cosine annealing, batch 32, 100 epochs, early stopping patience 10 on validation
loss, mixed precision; λ=0.5, K=75, δ=50 px; GAT 256/128/64 with 8/8/1 heads, ELU, dropout 0.3;
ViT-B/16 (IN-21k), N=196 tokens; CLAHE clip 2.0, 8×8 tiles; noise σ=0.01, flips p=0.5,
affine ±15° rotation / ±10° shear / 0.9–1.1 scale.

## Choices the paper does not specify (my assumptions — adjust to match your original code)
- Node features (d0=9): mean R,G,B, centroid (y,x), grey std, mean/std of D, relative area.
- SLIC runs on the single-channel map D with compactness 0.1. If SLIC returns more than K regions
  the K largest are kept; fewer are zero-padded and masked.
- Sobel *magnitude* and |Laplacian| are used in Eq. 1 and D is normalised to [0,1].
- "Hidden sizes 256/128/64 with 8 heads" is read as total width (heads are concatenated).
- CFA: shared dim d=256, single head, no output projection (as in Eq. 7); the ViT class token is
  dropped and only the 196 patch tokens are used.
- MLP head: 2d→512→256→4 with ReLU + dropout 0.3. F1 is macro-averaged, AUC is one-vs-rest macro.
- Augmentation probabilities (0.5 for noise and affine) and the 9×8 grid for the grid ablation.
- Latency covers the forward pass only (batch 1); SLIC graph building (CPU, ~50 ms per image
  here) is not included. FLOPs are torch's count (2×MACs); `gmacs` is half of it.
- The GAT-only baseline here has ~0.2 M parameters vs 3.8 M in Table 2, so the paper's GAT-only
  model must have been wider; raise the GAT sizes in `GATEncoder` if you want to match it.

## Evaluation protocol
Default (`--val_size 0`) reproduces the paper: the 20% subset is used for early stopping and
reporting, which the paper itself notes may be optimistic. For a clean number use
`--val_size 0.1` (10% of the training part becomes the validation set; the 20% stays untouched).
