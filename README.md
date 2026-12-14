# Temporal YOLO11n — Multi-Frame Causal Ablation (1 / 3 / 5 / 7 Frames)

Strictly causal, early-fusion **Temporal YOLO11n** for detecting tiny dim moving targets (~4×5 px on 128×128 grayscale IR/clutter imagery) across consecutive frames, evaluated via a controlled **1-, 3-, 5-, and 7-frame ablation study** on the `EuroFighter_YOLO` dataset.

## Key Design

- **Strictly Causal Windowing:** For target frame $t$, the input channel stack is ordered chronologically as $[I_{t-(T-1)}, \dots, I_{t-1}, I_t]$, so the **last channel** (`index -1`) is always the frame being predicted (zero future lookahead).
- **Early-Fusion Channel Stacking:** Adapts YOLO11n's first convolutional layer from `3 → T` channels with I3D-style pretrained weight inflation (`w_gray / T`), keeping parameter count virtually constant across $T \in \{1, 3, 5, 7\}$ (`2.590M–2.591M`).
- **Fair Controlled Evaluation:** All four models train, validate, and test on the exact same aligned target frames (`I007..I300`, 294 frames/sequence: 1,764 train / 882 val / 882 test) across sequence-disjoint splits (`TestCase09, 10, 11` held out for test).
- **Channel-Safe Pipeline:** Custom Ultralytics dataset & transforms (`MultiChannelLetterBox`, `MultiChannelRandomPerspective`, `MultiChannelFormat`) preserve exact causal channel order (no BGR→RGB swap, no HSV jitter), apply identical geometric warps across all $T$ frames, and preload grayscale frames into RAM (~29 MB train) for fast GPU training.

---

## Ablation Study Results (Held-Out Test Set: `TestCase09`, `10`, `11`)

### Updated Run: `imgsz=512, mosaic=0.0` vs. Best Old UNet (`W=3`, Largest-CC BBox)

Trained with YOLO11n (`imgsz=512`, `mosaic=0.0`, `epochs=100`, `batch=32`, `AdamW`, `lr0=2e-3`, `cos_lr=True`, `seed=42`) on an NVIDIA RTX 2080 Ti, compared against the best legacy segmentation baseline (`best_unet_model_window_3_GIP.pth`, largest 8-connected component wrapped in a tight bounding rectangle) on the exact same 882 aligned test frames (`I007..I300`):

| Model / Frames ($T$) | mAP@0.50 | mAP@0.50:0.95 | mAP@0.25 | Precision | Recall | F1 | $P_d$@3px | $P_d$@5px | $F_a$/frame | Err (px) | Params (M) | Latency (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO $T=1$** | 0.7088 | 0.5294 | 0.7329 | 0.8901 | 0.6429 | 0.7465 | 0.6587 | 0.6599 | 0.063 | 0.27 | 2.590 | **0.99** |
| **YOLO $T=3$** | **0.9023** | **0.6727** | **0.9239** | 0.9526 | **0.8435** | **0.8948** | **0.8583** | **0.8583** | 0.027 | 0.26 | 2.590 | 1.18 |
| **YOLO $T=5$** | 0.8723 | 0.6626 | 0.8946 | **0.9646** | 0.8027 | 0.8762 | 0.8163 | 0.8175 | **0.016** | **0.25** | 2.590 | 1.13 |
| **YOLO $T=7$** | 0.8878 | 0.6693 | 0.9121 | 0.9528 | 0.8231 | 0.8832 | 0.8424 | 0.8424 | 0.022 | 0.26 | 2.591 | 1.16 |
| *Ref: UNet $W=3$ (largest-CC)* | *0.9054* | *0.7476* | *0.9629* | *0.9393* | *0.8776* | *0.9074* | *0.9308* | *0.9320* | *0.002* | *0.30* | *0.477* | *2.19* |

- Switching from `imgsz=256, mosaic=0.5` to **`imgsz=512, mosaic=0.0`** delivered a **+15 to +21 pt jump in `mAP@0.50:0.95`** (since P3 stride-8 cells shrink from `4×4` to `2×2` original pixels) and lowered mean center error from `~0.38 px` to **`0.25–0.27 px`**.
- **YOLO $T=3$ (512)** reaches **`0.9023` mAP@0.50** (+19.4 pts over $T=1$, +4.5 pts over `256`) and **`0.8948` F1** at **`1.18 ms/frame` (~850 FPS)** — nearly tying the legacy `UNet W=3` on `mAP@0.50` (`0.902` vs `0.905`) while running ~2× faster.
- **UNet $W=3$ (largest-CC)** (`0.48M` params) still leads on tight-box `mAP@0.50:0.95` (`0.748` vs `0.673`), small-target `Pd@5px` (`93.2%` vs `85.8%`), and false alarms (`0.002` vs `0.016–0.027` $F_a$/frame), because its full-resolution `128×128` decoder preserves exact pixel boundaries on `1–4 px` targets.

### Ablation Plots (`imgsz=512` + `UNet W=3` Reference)

![Metrics vs Temporal Window](runs/temporal_ablation_512/summary/metrics_vs_frames.png)

![Precision-Recall Comparison](runs/temporal_ablation_512/summary/pr_curves_comparison.png)

![Qualitative Comparison](runs/temporal_ablation_512/summary/qualitative_comparison.png)

### Original Fast Baseline (`imgsz=256, mosaic=0.5`, ~0.66 ms/frame)

| Frames ($T$) | mAP@0.50 | mAP@0.50:0.95 | mAP@0.25 | Precision | Recall | F1 | $P_d$@3px | $P_d$@5px | $F_a$/frame | Err (px) | Params (M) | Latency (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 0.6983 | 0.3764 | 0.7473 | 0.8725 | 0.5975 | 0.7093 | 0.6179 | 0.6190 | 0.067 | 0.41 | 2.590 | 0.72 |
| **3** | 0.8569 | 0.4624 | 0.8989 | 0.8942 | 0.8050 | 0.8473 | 0.8299 | 0.8299 | 0.070 | 0.38 | 2.590 | 0.93 |
| **5** | 0.8672 | **0.4817** | 0.9178 | 0.9076 | 0.8016 | 0.8513 | **0.8447** | **0.8447** | 0.039 | 0.38 | 2.590 | 0.66 |
| **7** | **0.8884** | 0.4750 | **0.9351** | **0.9508** | **0.8107** | **0.8752** | 0.8333 | 0.8345 | **0.019** | **0.37** | 2.591 | **0.66** |

---

## Repository Structure

```text
├── temporal_yolo.py                 # Main CLI orchestrator (train, eval, smoke-test, verify)
├── temporal_dataset.py              # Strictly causal window builder + channel-safe transforms
├── temporal_model.py                # Early-fusion YOLO11n (ch=T) + Ultralytics trainer/validator
├── ablation_eval.py                 # Unified test-set evaluator (mAP, Pd/Fa, plots, CSV/MD)
├── configs/yolo11n_p2.yaml          # Optional stride-4 P2 head config for tiny targets (--use-p2)
├── environment.yml                  # Conda environment specification
├── requirements.txt                 # Pip dependencies
├── run_ablation.sbatch              # SLURM cluster batch script (imgsz=256 baseline)
├── submit_git_ablation_512.sh       # Parallel SLURM launcher (imgsz=512, mosaic=0.0)
├── runs/temporal_ablation/          # Original imgsz=256, mosaic=0.5 checkpoints & summary
└── runs/temporal_ablation_512/
    ├── T{1,3,5,7}_seed42/           # Updated imgsz=512, mosaic=0.0 best.pt, results.csv, run_config.json
    └── summary/                     # Combined CSV/MD tables + comparison PNG plots (incl. UNet W=3)
```

---

## Quickstart

### 1. Environment Setup (Conda + CUDA)
```bash
conda create -n temporal_yolo python=3.11 -y
conda activate temporal_yolo
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install --no-cache-dir ultralytics opencv-python-headless matplotlib pyyaml pillow
```

### 2. Verify Dataset Causal Windows
Place `EuroFighter_YOLO/` at the repository root (or pass `--data-root /path/to/EuroFighter_YOLO`):
```bash
python temporal_yolo.py --data-root ./EuroFighter_YOLO --frames 1 3 5 7 --verify-data
```

### 3. Run the Full 1 / 3 / 5 / 7-Frame Ablation
```bash
python temporal_yolo.py \
  --data-root ./EuroFighter_YOLO \
  --frames 1 3 5 7 \
  --epochs 100 \
  --patience 25 \
  --imgsz 512 \
  --mosaic 0.0 \
  --lr0 0.002 \
  --batch 32 \
  --workers 8 \
  --device 0
```
Or submit on a SLURM GPU cluster:
```bash
sbatch run_ablation.sbatch
```

### 4. Re-Evaluate Saved Checkpoints Only
```bash
python temporal_yolo.py --data-root ./EuroFighter_YOLO --frames 1 3 5 7 --imgsz 512 --project runs/temporal_ablation_512 --eval-only
```
