# Temporal YOLO11n Ablation Study Summary (Strictly Causal)

All models predict on the **last frame** $t$ of the causal stack $[t-(T-1), \dots, t]$ and are evaluated on the exact same held-out test frames (`TestCase09`, `TestCase10`, `TestCase11`).

| Frames ($T$) | mAP@0.50 | mAP@0.50:0.95 | mAP@0.25 | Precision | Recall | F1 | $P_d$@3px | $P_d$@5px | $F_a$/frame | Err (px) | Params (M) | Latency (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 0.6983 | 0.3764 | 0.7473 | 0.8725 | 0.5975 | 0.7093 | 0.6179 | 0.6190 | 0.067 | 0.41 | 2.590 | 0.72 |
| **3** | 0.8569 | 0.4624 | 0.8989 | 0.8942 | 0.8050 | 0.8473 | 0.8299 | 0.8299 | 0.070 | 0.38 | 2.590 | 0.93 |
| **5** | 0.8672 | 0.4817 | 0.9178 | 0.9076 | 0.8016 | 0.8513 | 0.8447 | 0.8447 | 0.039 | 0.38 | 2.590 | 0.66 |
| **7** | 0.8884 | 0.4750 | 0.9351 | 0.9508 | 0.8107 | 0.8752 | 0.8333 | 0.8345 | 0.019 | 0.37 | 2.591 | 0.66 |
