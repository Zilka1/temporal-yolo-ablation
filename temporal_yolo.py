#!/usr/bin/env python3
"""Temporal YOLO11n (Early Fusion, Strictly Causal) & Multi-Frame Ablation Study.

Trains and evaluates 1-frame, 3-frame, 5-frame, and 7-frame early-fusion YOLO11n
models on the EuroFighter_YOLO dataset under identical experimental controls.

Causal window invariant:
    For target frame t, the input tensor channels are ordered chronologically as
    [I_{t-(T-1)}, ..., I_{t-1}, I_t], so the LAST channel (index -1) is ALWAYS
    the frame on which the bounding box is predicted.

Examples:
    # 1. Verify dataset sequences & causal windowing (no GPU/torch needed):
    python temporal_yolo.py --verify-data

    # 2. Fast 1-epoch smoke test across T in {1, 3, 5, 7}:
    python temporal_yolo.py --frames 1 3 5 7 --smoke-test

    # 3. Full controlled ablation study (recommended on GPU):
    python temporal_yolo.py --data-root ./EuroFighter_YOLO --frames 1 3 5 7 --epochs 100 --imgsz 256

    # 4. Multi-seed ablation with optional P2 small-object head:
    python temporal_yolo.py --frames 1 3 5 7 --seeds 42 43 44 --use-p2 --epochs 100

    # 5. Re-evaluate saved checkpoints & regenerate summary tables/plots:
    python temporal_yolo.py --frames 1 3 5 7 --eval-only
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from temporal_dataset import build_causal_samples, discover_sequences, load_causal_stack


SCRIPT_DIR = Path(__file__).resolve().parent


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strictly Causal Early-Fusion Temporal YOLO11n Ablation (1/3/5/7 frames)."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=SCRIPT_DIR / "EuroFighter_YOLO",
        help="Path to EuroFighter_YOLO dataset directory (default: ./EuroFighter_YOLO).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        nargs="+",
        default=[1, 3, 5, 7],
        help="Temporal window sizes T to ablate (default: 1 3 5 7).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Reference max_T for boundary='drop' alignment (default: max(--frames)).",
    )
    parser.add_argument(
        "--boundary",
        type=str,
        choices=("drop", "pad"),
        default="drop",
        help=(
            "Boundary policy for early frames in each sequence. "
            "'drop' (default) aligns all T to identical frames I007..I300 (when max_T=7); "
            "'pad' repeats I001 to keep all 300 frames/seq."
        ),
    )
    parser.add_argument(
        "--use-p2",
        action="store_true",
        help="Use configs/yolo11n_p2.yaml (adds stride-4 P2 head for tiny ~4x5 px targets).",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Train from scratch instead of adapting pretrained yolo11n.pt weights.",
    )
    parser.add_argument(
        "--init-mode",
        type=str,
        choices=("inflate", "last_frame"),
        default="inflate",
        help=(
            "Pretrained first-conv adaptation mode: 'inflate' (I3D-style w_gray / T across channels) "
            "or 'last_frame' (w_gray on target channel -1, zeros on past frames)."
        ),
    )
    parser.add_argument("--imgsz", type=int, default=256, help="Input image resolution (default: 256).")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs per run (default: 100).")
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience (default: 25).")
    parser.add_argument("--batch", type=int, default=32, help="Batch size (default: 32).")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker processes (default: 4).")
    parser.add_argument("--lr0", type=float, default=1e-3, help="Initial learning rate for AdamW (default: 1e-3).")
    parser.add_argument("--mosaic", type=float, default=0.5, help="Mosaic probability during training (default: 0.5).")
    parser.add_argument("--close-mosaic", type=int, default=15, help="Disable mosaic in final N epochs (default: 15).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Random seeds (default: 42).")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Training/eval device: 'auto', '0', 'cuda:0', or 'cpu' (default: auto).",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=SCRIPT_DIR / "runs" / "temporal_ablation",
        help="Output directory for checkpoints, logs, tables, and plots.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and evaluate existing weights/best.pt checkpoints under --project.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 1-epoch, batch=8 end-to-end check across all requested --frames.",
    )
    parser.add_argument(
        "--verify-data",
        action="store_true",
        help="Run offline verification of sequence grouping, causal windows, and stacked tensors, then exit.",
    )
    return parser.parse_args(argv)


def verify_dataset_offline(data_root: Path, frames_list: List[int], max_frames: int, boundary: str) -> None:
    """Verify sequence integrity, strict causality, and identical target sets across all T."""
    print(f"=== Offline Dataset Verification: {data_root.resolve()} ===")
    print(f"Frames to compare: {frames_list} | max_frames={max_frames} | boundary='{boundary}'\n")

    for split in ("train", "val", "test"):
        seqs = discover_sequences(data_root, split)
        seq_summary = ", ".join(f"{k}({len(v)})" for k, v in seqs.items())
        print(f"[{split}] {len(seqs)} sequences: {seq_summary}")

        ref_targets: List[str] | None = None
        for t in frames_list:
            samples = build_causal_samples(
                data_root=data_root,
                split=split,
                num_frames=t,
                max_frames=max_frames,
                boundary=boundary,
            )
            targets = [s.target_path for s in samples]

            # 1. Identical target frame alignment across all T
            if ref_targets is None:
                ref_targets = targets
            else:
                assert targets == ref_targets, (
                    f"Target frame mismatch in {split} between T={frames_list[0]} and T={t}!"
                )

            # 2. Strict causality & zero cross-sequence contamination
            for s in samples:
                assert len(s.window_paths) == t, f"Expected window length {t}, got {len(s.window_paths)}"
                assert s.window_paths[-1] == s.target_path, (
                    f"Causal invariant violated for {s.target_path}: last frame is {s.window_paths[-1]}"
                )
                for wp in s.window_paths:
                    assert Path(wp).name.startswith(f"{s.seq_name}_"), (
                        f"Cross-sequence leak detected: {wp} inside sequence {s.seq_name}"
                    )

            # 3. Verify tensor stacking shape & channel ordering on the first sample
            first = samples[0]
            stack = load_causal_stack(first.window_paths)
            assert stack.shape == (128, 128, t) and stack.dtype == np.uint8, (
                f"Unexpected stack shape/dtype for T={t}: {stack.shape}, {stack.dtype}"
            )
            # Confirm last channel exactly equals target frame pixels
            target_only = load_causal_stack([first.target_path])[:, :, 0]
            assert np.array_equal(stack[:, :, -1], target_only), (
                f"Last channel pixel mismatch for T={t} on {first.target_path}"
            )

        sample0 = build_causal_samples(data_root, split, max_frames, max_frames, boundary)[0]
        window_names = [Path(p).name for p in sample0.window_paths]
        print(
            f"  -> OK: {len(ref_targets or [])} aligned samples across all T; "
            f"example T={max_frames} window: {window_names} -> predicts {Path(sample0.target_path).name}"
        )

    print("\nAll sequence, causal-ordering, alignment, and tensor-shape checks PASSED!")


def resolve_device(device_arg: str) -> Tuple[str, str]:
    """Return (ultralytics_device_str, torch_device_str)."""
    import torch

    if device_arg == "auto":
        if torch.cuda.is_available():
            return "0", "cuda:0"
        return "cpu", "cpu"
    if device_arg == "cpu":
        return "cpu", "cpu"
    if device_arg.isdigit():
        return device_arg, f"cuda:{device_arg}"
    return device_arg, device_arg


def run_single_experiment(
    num_frames: int,
    seed: int,
    args: argparse.Namespace,
    resolved_data_yaml: Path,
    max_frames: int,
    ul_device: str,
    torch_device: str,
) -> Dict[str, Any]:
    """Train (unless --eval-only) and evaluate one (T, seed) model on the test set."""
    import torch

    from ablation_eval import evaluate_temporal_checkpoint
    from temporal_model import TemporalDetectionTrainer

    run_name = f"T{num_frames}_seed{seed}"
    run_dir = args.project.resolve() / run_name
    best_weights = run_dir / "weights" / "best.pt"

    model_cfg = str((SCRIPT_DIR / "configs" / "yolo11n_p2.yaml").resolve()) if args.use_p2 else "yolo11n.yaml"
    pretrained_weights = None if args.no_pretrained else "yolo11n.pt"

    if not args.eval_only:
        print(f"\n{'=' * 72}")
        print(
            f"Training Temporal YOLO11n | T={num_frames} frames (causal) | seed={seed} | "
            f"imgsz={args.imgsz} | epochs={args.epochs} | p2={args.use_p2}"
        )
        print(f"{'=' * 72}")

        temporal_cfg = {
            "data_root": str(args.data_root.resolve()),
            "num_frames": num_frames,
            "max_frames": max_frames,
            "boundary": args.boundary,
            "model_cfg": model_cfg,
            "pretrained_weights": pretrained_weights,
            "init_mode": args.init_mode,
        }

        overrides: Dict[str, Any] = {
            "task": "detect",
            "mode": "train",
            "model": model_cfg,
            "data": str(resolved_data_yaml),
            "epochs": args.epochs,
            "patience": args.patience,
            "batch": args.batch,
            "imgsz": args.imgsz,
            "workers": args.workers,
            "device": ul_device,
            "project": str(args.project.resolve()),
            "name": run_name,
            "exist_ok": True,
            "seed": seed,
            "deterministic": True,
            "optimizer": "AdamW",
            "lr0": args.lr0,
            "lrf": 0.01,
            "cos_lr": True,
            "weight_decay": 5e-4,
            "warmup_epochs": 3.0 if args.epochs >= 5 else 0.0,
            # Grayscale-safe, temporally coherent augmentations
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "erasing": 0.0,
            "degrees": 0.0,
            "translate": 0.1,
            "scale": 0.25,
            "shear": 0.0,
            "perspective": 0.0,
            "flipud": 0.5,
            "fliplr": 0.5,
            "mosaic": args.mosaic,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "close_mosaic": min(args.close_mosaic, max(args.epochs - 1, 0)),
            "plots": True,
            "save": True,
            "val": True,
            "fraction": 0.15 if args.smoke_test else 1.0,
        }

        trainer = TemporalDetectionTrainer(temporal_cfg=temporal_cfg, overrides=overrides)
        trainer.train()

        # Persist experiment config alongside weights
        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
            json.dump({"temporal_cfg": temporal_cfg, "overrides": overrides}, f, indent=2)

        # Free GPU memory between ablation runs
        del trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not best_weights.is_file():
        fallback_last = run_dir / "weights" / "last.pt"
        if fallback_last.is_file():
            best_weights = fallback_last
        else:
            raise FileNotFoundError(
                f"Could not find checkpoint for {run_name} at {best_weights} (or last.pt)."
            )

    print(f"\n[Eval] Evaluating {run_name} ({best_weights.name}) on held-out TEST set...")
    eval_out = evaluate_temporal_checkpoint(
        weights_path=best_weights,
        data_root=args.data_root,
        num_frames=num_frames,
        max_frames=max_frames,
        boundary=args.boundary,
        split="test",
        imgsz=args.imgsz,
        batch_size=args.batch,
        device=torch_device,
    )
    m = eval_out["metrics"]
    print(
        f"  -> Test Results (T={num_frames}, seed={seed}): "
        f"mAP@50={m['mAP50']:.4f} | mAP@50:95={m['mAP50_95']:.4f} | mAP@25={m['mAP25']:.4f} | "
        f"F1={m['f1']:.4f} | Pd@3px={m['pd_3px']:.4f} | Fa/frame={m['fa_per_frame_3px']:.3f} | "
        f"Latency={m['latency_ms']:.2f} ms"
    )

    return {
        "num_frames": num_frames,
        "seed": seed,
        "weights": best_weights,
        **eval_out,
    }


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke_test:
        args.epochs = 1
        args.batch = min(args.batch, 8)
        args.workers = 0

    frames_list = sorted(set(args.frames))
    max_frames = args.max_frames if args.max_frames is not None else max(frames_list)

    if args.verify_data:
        verify_dataset_offline(args.data_root, frames_list, max_frames, args.boundary)
        return 0

    try:
        import torch  # noqa: F401
        import ultralytics  # noqa: F401
    except ImportError as exc:
        print(
            f"ERROR: Missing required deep learning package ({exc}).\n"
            "Install dependencies with:\n"
            "    pip install -r requirements.txt\n"
            "Or run offline dataset verification with:\n"
            "    python temporal_yolo.py --verify-data",
            file=sys.stderr,
        )
        return 1

    from ablation_eval import save_ablation_reports
    from temporal_model import create_resolved_data_yaml

    # Quick causal alignment sanity check before spending GPU hours
    verify_dataset_offline(args.data_root, frames_list, max_frames, args.boundary)

    project_dir = args.project.resolve()
    project_dir.mkdir(parents=True, exist_ok=True)
    resolved_yaml = create_resolved_data_yaml(args.data_root, project_dir / "data_resolved.yaml")
    ul_device, torch_device = resolve_device(args.device)

    print(f"\nResolved dataset YAML: {resolved_yaml}")
    print(f"Using device: {torch_device} | Output project: {project_dir}")

    all_results: List[Dict[str, Any]] = []
    for t in frames_list:
        for seed in args.seeds:
            res = run_single_experiment(
                num_frames=t,
                seed=seed,
                args=args,
                resolved_data_yaml=resolved_yaml,
                max_frames=max_frames,
                ul_device=ul_device,
                torch_device=torch_device,
            )
            all_results.append(res)

    summary_dir = project_dir / "summary"
    artifacts = save_ablation_reports(all_results, summary_dir=summary_dir)

    print(f"\n{'=' * 72}")
    print("Ablation Study Complete! Generated Summary Artifacts:")
    for name, path in artifacts.items():
        print(f"  - {name}: {path}")
    print(f"{'=' * 72}")
    print("\n" + artifacts["ablation_summary_md"].read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
