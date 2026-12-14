# Temporal YOLO11n — Multi-Frame Causal Ablation (1 / 3 / 5 / 7 Frames)

Strictly causal, early-fusion **Temporal YOLO11n** for detecting tiny dim moving targets (~4×5 px on 128×128 grayscale IR/clutter imagery) across consecutive frames, evaluated via a controlled **1-, 3-, 5-, and 7-frame ablation study** on the `EuroFighter_YOLO` dataset.

## Key Design

- **Strictly Causal Windowing:** For target frame $t$, the input channel stack is ordered chronologically as $[I_{t-(T-1)}, \dots, I_{t-1}, I_t]$, so the **last channel** (`index -1`) is always the frame being predicted (zero future lookahead).
- **Early-Fusion Channel Stacking:** Adapts YOLO11n's first convolutional layer from `3 → T` channels with I3D-style pretrained weight inflation (`w_gray / T`), keeping parameter count virtually constant across $T \in \{1, 3, 5, 7\}$ (`2.590M–2.591M`).
- **Fair Controlled Evaluation:** All four models train, validate, and test on the exact same aligned target frames (`I007..I300`, 294 frames/sequence: 1,764 train / 882 val / 882 test) across sequence-disjoint splits (`TestCase09, 10, 11` held out for test).
- **Channel-Safe Pipeline:** Custom Ultralytics dataset & transforms (`MultiChannelLetterBox`, `MultiChannelRandomPerspective`, `MultiChannelFormat`) preserve exact causal channel order (no BGR→RGB swap, no HSV jitter), apply identical geometric warps across all $T$ frames, and preload grayscale frames into RAM (~29 MB train) for fast GPU training.

---

## Ablation Study Results (Held-Out Test Set: `TestCase09`, `10`, `11`)

Trained with YOLO11n (`imgsz=256`, `epochs=100`, `batch=32`, `AdamW`, `lr0=1e-3`, `cos_lr=True`, `seed=42`) on an NVIDIA RTX 2080:

| Frames ($T$) | mAP@0.50 | mAP@0.50:0.95 | mAP@0.25 | Precision | Recall | F1 | $P_d$@3px | $P_d$@5px | $F_a$/frame | Err (px) | Params (M) | Latency (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 0.6983 | 0.3764 | 0.7473 | 0.8725 | 0.5975 | 0.7093 | 0.6179 | 0.6190 | 0.067 | 0.41 | 2.590 | 0.72 |
| **3** | 0.8569 | 0.4624 | 0.8989 | 0.8942 | 0.8050 | 0.8473 | 0.8299 | 0.8299 | 0.070 | 0.38 | 2.590 | 0.93 |
| **5** | 0.8672 | **0.4817** | 0.9178 | 0.9076 | 0.8016 | 0.8513 | **0.8447** | **0.8447** | 0.039 | 0.38 | 2.590 | 0.66 |
| **7** | **0.8884** | 0.4750 | **0.9351** | **0.9508** | **0.8107** | **0.8752** | 0.8333 | 0.8345 | **0.019** | **0.37** | 2.591 | **0.66** |

- **+19.0 mAP@0.50** (`0.6983 → 0.8884`) and **+16.6 F1** (`0.7093 → 0.8752`) from 1 frame to 7 frames.
- **3.5× fewer false alarms** (`0.067 → 0.019` $F_a$/frame) with **0.37 px** mean center localization error.
- On the hardest test sequence (`TestCase10`), `mAP@0.50` jumps from **0.5643 (`T=1`) → 0.8820 (`T=7`)** (+31.8 points) and $P_d$@3px jumps from **0.5442 → 0.9048**.
- Virtually zero compute overhead: **~0.66 ms/frame (~1,500 FPS)**.

### Ablation Plots

![Metrics vs Temporal Window](runs/temporal_ablation/summary/metrics_vs_frames.png)

![Precision-Recall Comparison](runs/temporal_ablation/summary/pr_curves_comparison.png)

![Qualitative Comparison](runs/temporal_ablation/summary/qualitative_comparison.png)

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
├── run_ablation.sbatch              # SLURM cluster batch script
└── runs/temporal_ablation/
    ├── T{1,3,5,7}_seed42/           # Trained best.pt weights, results.csv, run_config.json
    └── summary/                     # Ablation CSV/MD tables and comparison PNG plots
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
  --imgsz 256 \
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
python temporal_yolo.py --data-root ./EuroFighter_YOLO --frames 1 3 5 7 --eval-only
```
