"""Unified test-set evaluator, small-target metrics, and ablation visualization.

Evaluates every trained Temporal YOLO model (T in {1, 3, 5, 7}) on the exact
same held-out test frames (TestCase09, TestCase10, TestCase11; I007..I300 when
aligned to max_T=7 with boundary='drop').

Computes:
- Standard detection metrics: mAP@0.50, mAP@0.50:0.95, mAP@0.25, best-F1 P/R/F1
- Small-target IRSTD metrics (native 128x128 px): Pd@3px, Pd@5px, Fa/frame,
  and mean center localization error (px)
- Per-sequence breakdown (TestCase09, TestCase10, TestCase11)
- Efficiency: parameters (M), inference latency (ms/frame), FPS
- Outputs: CSV tables, Markdown summary, metrics-vs-T plot, PR curves, and
  side-by-side qualitative detection comparison.
"""

from __future__ import annotations

import csv
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")  # Headless-safe backend for Linux servers
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

try:
    import torch
    import torchvision

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    torchvision = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

from temporal_dataset import (
    TemporalSample,
    build_causal_samples,
    load_causal_stack,
    load_grayscale_frame,
    resize_multichannel,
)
from temporal_model import load_temporal_checkpoint


@dataclass
class FrameEvaluationRecord:
    """Predictions and ground truth for one test frame in native pixel coords (xyxy)."""

    seq_name: str
    frame_idx: int
    target_path: str
    gt_boxes: np.ndarray  # (M, 4) xyxy in native pixel coords
    pred_boxes: np.ndarray  # (N, 4) xyxy in native pixel coords
    pred_scores: np.ndarray  # (N,) confidence scores descending


# ---------------------------------------------------------------------------
# Box Math & Pure-NumPy / Pure-Torch Metrics
# ---------------------------------------------------------------------------
def load_yolo_gt_xyxy(label_path: str | Path, img_w: int, img_h: int) -> np.ndarray:
    """Read a YOLO-format label file and convert normalized xywh -> native pixel xyxy."""
    p = Path(label_path)
    if not p.is_file():
        return np.zeros((0, 4), dtype=np.float32)

    boxes: List[List[float]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = (cx - bw / 2.0) * img_w
            y1 = (cy - bh / 2.0) * img_h
            x2 = (cx + bw / 2.0) * img_w
            y2 = (cy + bh / 2.0) * img_h
            boxes.append([x1, y1, x2, y2])
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32)
    return np.asarray(boxes, dtype=np.float32)


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N, 4) and (M, 4) xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    xa1, ya1, xa2, ya2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    xb1, yb1, xb2, yb2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    inter_w = np.maximum(0.0, np.minimum(xa2, xb2) - np.maximum(xa1, xb1))
    inter_h = np.maximum(0.0, np.minimum(ya2, yb2) - np.maximum(ya1, yb1))
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_b = np.maximum(0.0, xb2 - xb1) * np.maximum(0.0, yb2 - yb1)
    union = area_a + area_b - inter + 1e-9
    return (inter / union).astype(np.float32)


def center_distance_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distance (px) between centers of (N, 4) and (M, 4) xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    ca = np.stack([(boxes_a[:, 0] + boxes_a[:, 2]) * 0.5, (boxes_a[:, 1] + boxes_a[:, 3]) * 0.5], axis=1)
    cb = np.stack([(boxes_b[:, 0] + boxes_b[:, 2]) * 0.5, (boxes_b[:, 1] + boxes_b[:, 3]) * 0.5], axis=1)
    diff = ca[:, None, :] - cb[None, :, :]
    return np.linalg.norm(diff, axis=-1).astype(np.float32)


def compute_ap_and_pr_curve(
    records: Sequence[FrameEvaluationRecord],
    iou_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute COCO-style 101-point interpolated AP, PR curve, and best-F1 operating point."""
    total_gt = sum(len(r.gt_boxes) for r in records)
    if total_gt == 0:
        return {
            "ap": 0.0,
            "best_f1": 0.0,
            "best_p": 0.0,
            "best_r": 0.0,
            "best_conf": 0.25,
            "recall_curve": np.array([0.0, 1.0]),
            "precision_curve": np.array([0.0, 0.0]),
        }

    # Collect all detections globally as (score, frame_idx_in_list, pred_idx)
    all_dets: List[Tuple[float, int, int]] = []
    for rec_idx, rec in enumerate(records):
        for p_idx, score in enumerate(rec.pred_scores):
            all_dets.append((float(score), rec_idx, p_idx))

    if not all_dets:
        return {
            "ap": 0.0,
            "best_f1": 0.0,
            "best_p": 0.0,
            "best_r": 0.0,
            "best_conf": 0.25,
            "recall_curve": np.array([0.0, 1.0]),
            "precision_curve": np.array([0.0, 0.0]),
        }

    # Sort descending by confidence score
    all_dets.sort(key=lambda x: x[0], reverse=True)
    matched_gt = [np.zeros(len(r.gt_boxes), dtype=bool) for r in records]

    tp = np.zeros(len(all_dets), dtype=np.float64)
    fp = np.zeros(len(all_dets), dtype=np.float64)
    scores = np.zeros(len(all_dets), dtype=np.float64)

    for i, (score, rec_idx, p_idx) in enumerate(all_dets):
        scores[i] = score
        rec = records[rec_idx]
        if len(rec.gt_boxes) == 0:
            fp[i] = 1.0
            continue
        ious = box_iou_matrix(rec.pred_boxes[p_idx : p_idx + 1], rec.gt_boxes)[0]
        best_gt = int(np.argmax(ious))
        if ious[best_gt] >= iou_threshold and not matched_gt[rec_idx][best_gt]:
            tp[i] = 1.0
            matched_gt[rec_idx][best_gt] = True
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / float(total_gt)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

    # Monotonic precision envelope for AP calculation
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x_grid = np.linspace(0.0, 1.0, 101)
    trapezoid_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    ap = float(trapezoid_fn(np.interp(x_grid, mrec, mpre), x_grid))

    f1s = 2.0 * precisions * recalls / np.maximum(precisions + recalls, 1e-9)
    best_idx = int(np.argmax(f1s))

    return {
        "ap": ap,
        "best_f1": float(f1s[best_idx]),
        "best_p": float(precisions[best_idx]),
        "best_r": float(recalls[best_idx]),
        "best_conf": float(scores[best_idx]),
        "recall_curve": recalls,
        "precision_curve": precisions,
    }


def compute_small_target_metrics(
    records: Sequence[FrameEvaluationRecord],
    conf_thres: float,
    dist_thresholds: Sequence[float] = (3.0, 5.0),
) -> Dict[str, float]:
    """Compute center-distance Detection Probability (Pd), Fa/frame, and mean center error (px)."""
    n_frames = max(len(records), 1)
    total_gt = sum(len(r.gt_boxes) for r in records)

    out: Dict[str, float] = {}
    for d_th in dist_thresholds:
        tp_cnt = 0
        fp_cnt = 0
        center_errors: List[float] = []

        for rec in records:
            keep = rec.pred_scores >= conf_thres
            p_boxes = rec.pred_boxes[keep]
            gt_boxes = rec.gt_boxes

            if len(p_boxes) == 0:
                continue
            if len(gt_boxes) == 0:
                fp_cnt += len(p_boxes)
                continue

            dists = center_distance_matrix(p_boxes, gt_boxes)
            used_gt = np.zeros(len(gt_boxes), dtype=bool)
            for p_i in range(len(p_boxes)):
                best_gt = int(np.argmin(dists[p_i]))
                best_dist = float(dists[p_i, best_gt])
                if best_dist <= d_th and not used_gt[best_gt]:
                    tp_cnt += 1
                    used_gt[best_gt] = True
                    center_errors.append(best_dist)
                else:
                    fp_cnt += 1

        key_suffix = f"{int(d_th)}px"
        out[f"pd_{key_suffix}"] = float(tp_cnt / max(total_gt, 1))
        out[f"fa_per_frame_{key_suffix}"] = float(fp_cnt / n_frames)
        if d_th == dist_thresholds[0]:
            out["mean_center_err_px"] = float(np.mean(center_errors)) if center_errors else float("nan")

    return out


def summarize_records(records: Sequence[FrameEvaluationRecord]) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Compute the full metric dictionary + PR curve data from frame evaluation records."""
    res_50 = compute_ap_and_pr_curve(records, iou_threshold=0.50)
    res_25 = compute_ap_and_pr_curve(records, iou_threshold=0.25)

    iou_thresholds = np.linspace(0.50, 0.95, 10)
    aps_50_95 = [
        res_50["ap"] if abs(th - 0.50) < 1e-6 else compute_ap_and_pr_curve(records, iou_threshold=float(th))["ap"]
        for th in iou_thresholds
    ]
    map_50_95 = float(np.mean(aps_50_95))

    # Evaluate small-target Pd/Fa at the model's best-F1 confidence threshold (clamped >= 0.05)
    op_conf = max(res_50["best_conf"], 0.05)
    small_metrics = compute_small_target_metrics(records, conf_thres=op_conf, dist_thresholds=(3.0, 5.0))

    metrics: Dict[str, float] = {
        "mAP50": res_50["ap"],
        "mAP50_95": map_50_95,
        "mAP25": res_25["ap"],
        "precision": res_50["best_p"],
        "recall": res_50["best_r"],
        "f1": res_50["best_f1"],
        "best_conf": res_50["best_conf"],
        "pd_3px": small_metrics["pd_3px"],
        "pd_5px": small_metrics["pd_5px"],
        "fa_per_frame_3px": small_metrics["fa_per_frame_3px"],
        "fa_per_frame_5px": small_metrics["fa_per_frame_5px"],
        "mean_center_err_px": small_metrics["mean_center_err_px"],
    }
    curves = {
        "iou50": (res_50["recall_curve"], res_50["precision_curve"], res_50["ap"]),
        "iou25": (res_25["recall_curve"], res_25["precision_curve"], res_25["ap"]),
    }
    return metrics, curves


# ---------------------------------------------------------------------------
# Pure-Torch Batched Inference & NMS (Version-Independent)
# ---------------------------------------------------------------------------
def _decode_and_nms_batch(
    raw_output: Any,
    conf_thres: float = 0.001,
    iou_thres: float = 0.50,
    max_det: int = 100,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Decode Ultralytics Detect output (B, 4+nc, A) -> list of (boxes_xyxy, scores) per image."""
    preds = raw_output[0] if isinstance(raw_output, (list, tuple)) else raw_output
    # Shape: (B, 4 + nc, num_anchors) -> transpose to (B, num_anchors, 4 + nc)
    if preds.ndim != 3:
        raise RuntimeError(f"Unexpected YOLO prediction tensor shape: {tuple(preds.shape)}")
    preds = preds.transpose(1, 2)  # (B, A, 4 + nc)

    results: List[Tuple[np.ndarray, np.ndarray]] = []
    for b in range(preds.shape[0]):
        p = preds[b]  # (A, 4 + nc)
        cls_scores = p[:, 4:]
        scores, _ = cls_scores.max(dim=1)
        mask = scores >= conf_thres
        if not mask.any():
            results.append((np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)))
            continue

        boxes_xywh = p[mask, :4]
        scores_f = scores[mask]

        # cx, cy, w, h -> x1, y1, x2, y2
        x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5
        y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5
        x2 = boxes_xywh[:, 0] + boxes_xywh[:, 2] * 0.5
        y2 = boxes_xywh[:, 1] + boxes_xywh[:, 3] * 0.5
        boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=1)

        keep = torchvision.ops.nms(boxes_xyxy, scores_f, iou_thres)[:max_det]
        results.append(
            (
                boxes_xyxy[keep].detach().cpu().numpy().astype(np.float32),
                scores_f[keep].detach().cpu().numpy().astype(np.float32),
            )
        )
    return results


def evaluate_temporal_checkpoint(
    weights_path: str | Path,
    data_root: str | Path,
    num_frames: int,
    max_frames: int = 7,
    boundary: str = "drop",
    split: str = "test",
    imgsz: int = 256,
    batch_size: int = 32,
    device: str = "cuda:0",
    conf_thres: float = 0.001,
    iou_thres: float = 0.50,
) -> Dict[str, Any]:
    """Run full evaluation of a Temporal YOLO checkpoint on the aligned split."""
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch and torchvision are required to evaluate checkpoints.")

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model, model_ch = load_temporal_checkpoint(weights_path, device=dev)
    if model_ch != num_frames:
        raise ValueError(
            f"Checkpoint '{weights_path}' expects {model_ch} input channels, but num_frames={num_frames}."
        )

    params_count = sum(p.numel() for p in model.parameters())
    samples: List[TemporalSample] = build_causal_samples(
        data_root=data_root,
        split=split,
        num_frames=num_frames,
        max_frames=max_frames,
        boundary=boundary,
    )

    # Preload unique test frames into RAM once (~15 MB) to avoid repeated NFS PNG reads
    unique_paths = sorted({p for s in samples for p in s.window_paths})
    frame_cache = {p: load_grayscale_frame(p) for p in unique_paths}

    # Warmup for accurate latency timing
    with torch.no_grad():
        dummy = torch.zeros((1, num_frames, imgsz, imgsz), device=dev, dtype=torch.float32)
        for _ in range(5):
            _ = model(dummy)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    records: List[FrameEvaluationRecord] = []
    total_infer_sec = 0.0

    for start in range(0, len(samples), batch_size):
        batch_samples = samples[start : start + batch_size]
        batch_imgs: List[np.ndarray] = []
        orig_shapes: List[Tuple[int, int]] = []

        for s in batch_samples:
            stack = np.stack([frame_cache[p] for p in s.window_paths], axis=-1)  # (H, W, T) uint8
            h0, w0 = stack.shape[:2]
            orig_shapes.append((h0, w0))
            if (h0, w0) != (imgsz, imgsz):
                stack = resize_multichannel(stack, imgsz, imgsz)
            # (H, W, T) -> (T, H, W) preserving causal order (channel -1 == frame t)
            batch_imgs.append(stack.transpose(2, 0, 1))

        x = torch.from_numpy(np.stack(batch_imgs, axis=0)).to(dev, non_blocking=True).float() / 255.0

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            raw_out = model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        total_infer_sec += time.perf_counter() - t0

        batch_preds = _decode_and_nms_batch(raw_out, conf_thres=conf_thres, iou_thres=iou_thres)

        for s, (h0, w0), (p_boxes, p_scores) in zip(batch_samples, orig_shapes, batch_preds):
            # Rescale boxes from imgsz x imgsz -> native w0 x h0
            if len(p_boxes) > 0:
                p_boxes = p_boxes.copy()
                p_boxes[:, [0, 2]] *= float(w0) / float(imgsz)
                p_boxes[:, [1, 3]] *= float(h0) / float(imgsz)
                p_boxes[:, [0, 2]] = np.clip(p_boxes[:, [0, 2]], 0.0, float(w0))
                p_boxes[:, [1, 3]] = np.clip(p_boxes[:, [1, 3]], 0.0, float(h0))

            gt_boxes = load_yolo_gt_xyxy(s.label_path, img_w=w0, img_h=h0)
            records.append(
                FrameEvaluationRecord(
                    seq_name=s.seq_name,
                    frame_idx=s.frame_idx,
                    target_path=s.target_path,
                    gt_boxes=gt_boxes,
                    pred_boxes=p_boxes,
                    pred_scores=p_scores,
                )
            )

    overall_metrics, pr_curves = summarize_records(records)
    ms_per_frame = (total_infer_sec / max(len(samples), 1)) * 1000.0
    overall_metrics["params_M"] = params_count / 1e6
    overall_metrics["latency_ms"] = ms_per_frame
    overall_metrics["fps"] = 1000.0 / max(ms_per_frame, 1e-6)
    overall_metrics["num_eval_frames"] = float(len(samples))

    # Per-sequence metrics
    by_seq: Dict[str, List[FrameEvaluationRecord]] = defaultdict(list)
    for r in records:
        by_seq[r.seq_name].append(r)

    per_sequence: Dict[str, Dict[str, float]] = {}
    for seq_name, seq_recs in sorted(by_seq.items()):
        seq_metrics, _ = summarize_records(seq_recs)
        per_sequence[seq_name] = seq_metrics

    return {
        "metrics": overall_metrics,
        "per_sequence": per_sequence,
        "pr_curves": pr_curves,
        "records": records,
    }


# ---------------------------------------------------------------------------
# Aggregation Tables & Publication-Ready Plots
# ---------------------------------------------------------------------------
def save_ablation_reports(
    run_results: Sequence[Dict[str, Any]],
    summary_dir: str | Path,
) -> Dict[str, Path]:
    """Write CSV tables, Markdown summary, and comparison plots into `summary_dir`.

    Each entry in `run_results` is a dict containing:
        'num_frames', 'seed', 'weights', 'metrics', 'per_sequence', 'pr_curves', 'records'
    """
    out_dir = Path(summary_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: Dict[str, Path] = {}

    # 1. Raw per-run CSV
    raw_csv = out_dir / "ablation_results.csv"
    metric_keys = [
        "mAP50",
        "mAP50_95",
        "mAP25",
        "precision",
        "recall",
        "f1",
        "pd_3px",
        "pd_5px",
        "fa_per_frame_3px",
        "mean_center_err_px",
        "params_M",
        "latency_ms",
        "fps",
    ]
    with open(raw_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["num_frames", "seed", "weights"] + metric_keys)
        for r in sorted(run_results, key=lambda x: (x["num_frames"], x["seed"])):
            m = r["metrics"]
            writer.writerow([r["num_frames"], r["seed"], str(r["weights"])] + [f"{m.get(k, float('nan')):.6f}" for k in metric_keys])
    artifacts["ablation_results_csv"] = raw_csv

    # 2. Per-sequence breakdown CSV
    seq_csv = out_dir / "per_sequence_breakdown.csv"
    seq_keys = ["mAP50", "mAP50_95", "mAP25", "f1", "pd_3px", "pd_5px", "fa_per_frame_3px", "mean_center_err_px"]
    with open(seq_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["num_frames", "seed", "sequence"] + seq_keys)
        for r in sorted(run_results, key=lambda x: (x["num_frames"], x["seed"])):
            for seq_name, sm in sorted(r["per_sequence"].items()):
                writer.writerow([r["num_frames"], r["seed"], seq_name] + [f"{sm.get(k, float('nan')):.6f}" for k in seq_keys])
    artifacts["per_sequence_csv"] = seq_csv

    # 3. Aggregated Markdown summary (grouped by T across seeds)
    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in run_results:
        grouped[int(r["num_frames"])].append(r)

    sorted_t = sorted(grouped.keys())
    multi_seed = any(len(v) > 1 for v in grouped.values())

    def _fmt(vals: List[float], digits: int = 4) -> str:
        arr = np.asarray(vals, dtype=np.float64)
        mean = float(np.nanmean(arr))
        if multi_seed and len(arr) > 1:
            std = float(np.nanstd(arr))
            return f"{mean:.{digits}f} ± {std:.{digits}f}"
        return f"{mean:.{digits}f}"

    md_path = out_dir / "ablation_summary.md"
    lines = [
        "# Temporal YOLO11n Ablation Study Summary (Strictly Causal)",
        "",
        "All models predict on the **last frame** $t$ of the causal stack $[t-(T-1), \\dots, t]$ "
        "and are evaluated on the exact same held-out test frames (`TestCase09`, `TestCase10`, `TestCase11`).",
        "",
        "| Frames ($T$) | mAP@0.50 | mAP@0.50:0.95 | mAP@0.25 | Precision | Recall | F1 | $P_d$@3px | $P_d$@5px | $F_a$/frame | Err (px) | Params (M) | Latency (ms) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for t in sorted_t:
        ms = [r["metrics"] for r in grouped[t]]
        lines.append(
            f"| **{t}** | "
            f"{_fmt([m['mAP50'] for m in ms])} | "
            f"{_fmt([m['mAP50_95'] for m in ms])} | "
            f"{_fmt([m['mAP25'] for m in ms])} | "
            f"{_fmt([m['precision'] for m in ms])} | "
            f"{_fmt([m['recall'] for m in ms])} | "
            f"{_fmt([m['f1'] for m in ms])} | "
            f"{_fmt([m['pd_3px'] for m in ms])} | "
            f"{_fmt([m['pd_5px'] for m in ms])} | "
            f"{_fmt([m['fa_per_frame_3px'] for m in ms], 3)} | "
            f"{_fmt([m['mean_center_err_px'] for m in ms], 2)} | "
            f"{_fmt([m['params_M'] for m in ms], 3)} | "
            f"{_fmt([m['latency_ms'] for m in ms], 2)} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    artifacts["ablation_summary_md"] = md_path

    # 4. Plot: Metrics vs Temporal Window T
    plot_metrics_path = out_dir / "metrics_vs_frames.png"
    _plot_metrics_vs_t(grouped, sorted_t, plot_metrics_path)
    artifacts["metrics_vs_frames_png"] = plot_metrics_path

    # 5. Plot: Overlaid PR curves (first seed per T)
    plot_pr_path = out_dir / "pr_curves_comparison.png"
    _plot_pr_curves(grouped, sorted_t, plot_pr_path)
    artifacts["pr_curves_png"] = plot_pr_path

    # 6. Plot: Qualitative side-by-side comparison across T on representative test frames
    plot_qual_path = out_dir / "qualitative_comparison.png"
    _plot_qualitative_grid(grouped, sorted_t, plot_qual_path)
    artifacts["qualitative_png"] = plot_qual_path

    return artifacts


def _plot_metrics_vs_t(
    grouped: Dict[int, List[Dict[str, Any]]],
    sorted_t: List[int],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=150)

    def _agg(key: str) -> Tuple[np.ndarray, np.ndarray]:
        means, stds = [], []
        for t in sorted_t:
            vals = [r["metrics"][key] for r in grouped[t]]
            means.append(float(np.nanmean(vals)))
            stds.append(float(np.nanstd(vals)) if len(vals) > 1 else 0.0)
        return np.array(means), np.array(stds)

    x = np.array(sorted_t)

    # Panel 1: mAP metrics
    ax = axes[0, 0]
    for key, label, marker in [
        ("mAP25", "mAP@0.25", "^"),
        ("mAP50", "mAP@0.50", "o"),
        ("mAP50_95", "mAP@0.50:0.95", "s"),
    ]:
        mu, sd = _agg(key)
        ax.errorbar(x, mu, yerr=sd if sd.any() else None, marker=marker, linewidth=2, capsize=4, label=label)
    ax.set_title("Detection mAP vs. Temporal Window (T)")
    ax.set_xlabel("Input Frames (T)")
    ax.set_ylabel("mAP")
    ax.set_xticks(sorted_t)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Panel 2: Precision, Recall, F1
    ax = axes[0, 1]
    for key, label, marker in [
        ("precision", "Precision", "s"),
        ("recall", "Recall", "^"),
        ("f1", "F1 Score", "o"),
    ]:
        mu, sd = _agg(key)
        ax.errorbar(x, mu, yerr=sd if sd.any() else None, marker=marker, linewidth=2, capsize=4, label=label)
    ax.set_title("Precision / Recall / F1 (IoU=0.50)")
    ax.set_xlabel("Input Frames (T)")
    ax.set_ylabel("Score")
    ax.set_xticks(sorted_t)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Panel 3: Small-target center-distance Pd
    ax = axes[1, 0]
    for key, label, marker in [
        ("pd_3px", "Pd @ 3 px", "o"),
        ("pd_5px", "Pd @ 5 px", "s"),
    ]:
        mu, sd = _agg(key)
        ax.errorbar(x, mu, yerr=sd if sd.any() else None, marker=marker, linewidth=2, capsize=4, label=label)
    ax.set_title("Small-Target Detection Rate (Native 128x128)")
    ax.set_xlabel("Input Frames (T)")
    ax.set_ylabel("Detection Rate (Pd)")
    ax.set_xticks(sorted_t)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Panel 4: Latency vs T
    ax = axes[1, 1]
    mu_lat, sd_lat = _agg("latency_ms")
    ax.errorbar(x, mu_lat, yerr=sd_lat if sd_lat.any() else None, marker="D", linewidth=2, capsize=4, color="tab:purple")
    ax.set_title("Inference Latency vs. Temporal Window (T)")
    ax.set_xlabel("Input Frames (T)")
    ax.set_ylabel("Latency (ms / frame)")
    ax.set_xticks(sorted_t)
    ax.grid(True, alpha=0.3)

    fig.suptitle("Temporal YOLO11n Ablation (Causal Windows: [t-(T-1) .. t])", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_pr_curves(
    grouped: Dict[int, List[Dict[str, Any]]],
    sorted_t: List[int],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    for ax, iou_key, title in [
        (axes[0], "iou50", "Precision-Recall Curve (IoU = 0.50)"),
        (axes[1], "iou25", "Precision-Recall Curve (IoU = 0.25)"),
    ]:
        for t in sorted_t:
            rec, prec, ap = grouped[t][0]["pr_curves"][iou_key]
            ax.plot(rec, prec, linewidth=2, label=f"T={t} (AP={ap:.3f})")
        ax.set_title(title)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left")

    fig.suptitle("Temporal YOLO11n — Precision-Recall Comparison on Test Set", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_qualitative_grid(
    grouped: Dict[int, List[Dict[str, Any]]],
    sorted_t: List[int],
    out_path: Path,
) -> None:
    """Plot 1 representative frame per test sequence across all T values (green=GT, red=Pred)."""
    ref_records: List[FrameEvaluationRecord] = grouped[sorted_t[0]][0]["records"]
    if not ref_records:
        return

    # Pick middle frame from each test sequence (TestCase09, TestCase10, TestCase11)
    by_seq: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(ref_records):
        by_seq[r.seq_name].append(idx)

    chosen_indices = [idxs[len(idxs) // 2] for _, idxs in sorted(by_seq.items())]
    n_rows = len(chosen_indices)
    n_cols = len(sorted_t)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.4 * n_rows), dpi=150, squeeze=False)
    for row_i, rec_idx in enumerate(chosen_indices):
        for col_i, t in enumerate(sorted_t):
            ax = axes[row_i, col_i]
            run = grouped[t][0]
            rec: FrameEvaluationRecord = run["records"][rec_idx]
            conf_th = max(run["metrics"]["best_conf"], 0.10)

            img = load_causal_stack([rec.target_path])[:, :, 0]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)

            # Ground truth (green)
            for bx1, by1, bx2, by2 in rec.gt_boxes:
                rect = patches.Rectangle(
                    (bx1, by1), bx2 - bx1, by2 - by1, linewidth=1.6, edgecolor="lime", facecolor="none"
                )
                ax.add_patch(rect)

            # Predictions above threshold (red)
            keep = rec.pred_scores >= conf_th
            for (px1, py1, px2, py2), sc in zip(rec.pred_boxes[keep], rec.pred_scores[keep]):
                rect = patches.Rectangle(
                    (px1, py1), px2 - px1, py2 - py1, linewidth=1.4, edgecolor="red", facecolor="none", linestyle="--"
                )
                ax.add_patch(rect)
                ax.text(
                    px1,
                    max(py1 - 2, 4),
                    f"{sc:.2f}",
                    color="red",
                    fontsize=7,
                    fontweight="bold",
                )

            if row_i == 0:
                ax.set_title(f"T = {t} frame{'s' if t > 1 else ''}", fontsize=11, fontweight="bold")
            if col_i == 0:
                ax.set_ylabel(f"{rec.seq_name}\nI{rec.frame_idx:03d}", fontsize=10, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Qualitative Test Comparison (Green Solid = GT, Red Dashed = Prediction)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
