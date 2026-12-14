"""Early-fusion Temporal YOLO11n model, trainer, and validator for Ultralytics.

Key design points:
- Uses Ultralytics' native DetectionModel(cfg, ch=T, nc=nc) so saved checkpoints
  (best.pt / last.pt) remain standard, portable PyTorch/Ultralytics weights.
- Adapts pretrained 3-channel RGB weights cleanly to T grayscale input channels
  (I3D-style 'inflate' averaging or 'last_frame' residual initialization).
- Safely patches 3-channel assumptions in Ultralytics (AMP check, visualization
  plots, and final_eval AutoBackend warmup) for arbitrary T in {1, 3, 5, 7, ...}.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

try:
    import torch
    import torch.nn as nn
    import ultralytics.engine.trainer as ul_trainer_mod
    from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import LOGGER, RANK
    from ultralytics.utils.downloads import attempt_download_asset

    ULTRALYTICS_AVAILABLE = True
except ImportError:  # pragma: no cover - allows offline verification without torch/ultralytics
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    ul_trainer_mod = None  # type: ignore[assignment]
    DetectionTrainer = object  # type: ignore[assignment,misc]
    DetectionValidator = object  # type: ignore[assignment,misc]
    DetectionModel = object  # type: ignore[assignment,misc]
    ULTRALYTICS_AVAILABLE = False

from temporal_dataset import TemporalYOLODataset


def create_resolved_data_yaml(data_root: str | Path, out_path: str | Path) -> Path:
    """Create a portable data.yaml pointing to the resolved `data_root` directory."""
    root = Path(data_root).resolve()
    orig_yaml = root / "data.yaml"
    nc = 1
    names: Dict[int, str] = {0: "eurofighter"}

    if orig_yaml.is_file():
        with open(orig_yaml, "r", encoding="utf-8") as f:
            parsed = yaml.safe_load(f) or {}
        nc = int(parsed.get("nc", nc))
        raw_names = parsed.get("names", names)
        if isinstance(raw_names, list):
            names = {i: str(n) for i, n in enumerate(raw_names)}
        elif isinstance(raw_names, dict):
            names = {int(k): str(v) for k, v in raw_names.items()}

    resolved = {
        "path": root.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": nc,
        "names": names,
    }
    out = Path(out_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)
    return out


def _adapt_first_conv_weight(
    rgb_weight: "torch.Tensor",
    num_frames: int,
    init_mode: str = "inflate",
) -> "torch.Tensor":
    """Adapt a pretrained (C_out, 3, kH, kW) conv kernel to (C_out, T, kH, kW).

    Args:
        rgb_weight: Pretrained 3-channel conv weight tensor.
        num_frames: Target temporal channel count T >= 1.
        init_mode:
            - 'inflate': Average RGB -> 1 grayscale kernel, replicate across T,
              and divide by T (I3D-style weight inflation preserving activation
              scale and enabling gradient flow across all T frames from step 1).
            - 'last_frame': Place the grayscale kernel on channel index -1
              (the target frame t) and zero-initialize channels 0..T-2 so every
              T-frame model starts at the exact same operating point as T=1.
    """
    if init_mode not in ("inflate", "last_frame"):
        raise ValueError(f"Unsupported init_mode '{init_mode}'. Use 'inflate' or 'last_frame'.")

    w_gray = rgb_weight.mean(dim=1, keepdim=True)  # (C_out, 1, kH, kW)
    if num_frames == 1:
        return w_gray.clone()

    if init_mode == "inflate":
        return (w_gray.repeat(1, num_frames, 1, 1) / float(num_frames)).contiguous()

    # init_mode == "last_frame"
    w_out = torch.zeros(
        (rgb_weight.shape[0], num_frames, rgb_weight.shape[2], rgb_weight.shape[3]),
        dtype=rgb_weight.dtype,
        device=rgb_weight.device,
    )
    w_out[:, -1:, :, :] = w_gray
    return w_out


def build_temporal_yolo11n(
    num_frames: int,
    nc: int = 1,
    model_cfg: str = "yolo11n.yaml",
    pretrained_weights: Optional[str] = "yolo11n.pt",
    init_mode: str = "inflate",
    verbose: bool = True,
) -> "DetectionModel":
    """Construct a YOLO11n DetectionModel with ch=num_frames and transfer pretrained weights."""
    if not ULTRALYTICS_AVAILABLE:
        raise ImportError("PyTorch and Ultralytics must be installed to build the model.")

    model = DetectionModel(cfg=model_cfg, ch=num_frames, nc=nc, verbose=verbose)
    model.temporal_frames = num_frames  # Metadata stored on the module

    if pretrained_weights:
        weights_file = attempt_download_asset(pretrained_weights)
        pretrained_model, _ = load_temporal_checkpoint(weights_file, device="cpu")
        src_sd = pretrained_model.state_dict()
        dst_sd = model.state_dict()

        transferred = 0
        adapted_first = False
        first_conv_key = "model.0.conv.weight"

        for k, dst_v in dst_sd.items():
            if k not in src_sd:
                continue
            src_v = src_sd[k]
            if k == first_conv_key and src_v.ndim == 4 and dst_v.ndim == 4 and src_v.shape[0] == dst_v.shape[0]:
                dst_sd[k] = _adapt_first_conv_weight(src_v.to(dst_v.dtype), num_frames, init_mode=init_mode)
                transferred += 1
                adapted_first = True
            elif src_v.shape == dst_v.shape:
                dst_sd[k] = src_v.to(dst_v.dtype)
                transferred += 1

        model.load_state_dict(dst_sd, strict=True)
        if verbose:
            LOGGER.info(
                f"[TemporalYOLO] Transferred {transferred}/{len(dst_sd)} layers from {pretrained_weights} "
                f"(ch={num_frames}, first_conv_adapted={adapted_first}, init_mode='{init_mode}')."
            )

    return model


def load_temporal_checkpoint(
    weights_path: str | Path,
    device: str | "torch.device" = "cpu",
) -> Tuple["nn.Module", int]:
    """Load a saved Temporal YOLO checkpoint (.pt) safely without 3-channel AutoBackend warmup.

    Returns:
        (model_in_eval_fp32_on_device, num_input_channels)
    """
    if not ULTRALYTICS_AVAILABLE:
        raise ImportError("PyTorch and Ultralytics must be installed to load checkpoints.")

    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        model = ckpt.get("ema") or ckpt.get("model")
        if model is None:
            raise ValueError(f"Checkpoint '{weights_path}' does not contain 'model' or 'ema'.")
        model = deepcopy(model).float()
    else:
        model = ckpt.float()

    model.eval()
    model.to(device)
    first_conv = model.model[0].conv
    ch = int(first_conv.in_channels)
    return model, ch


def _unwrap_model(model: Any) -> Any:
    """Version-independent equivalent of de_parallel(model)."""
    return model.module if hasattr(model, "module") else model


def _last_frame_as_rgb(img_tensor: "torch.Tensor") -> "torch.Tensor":
    """Extract the target (last) frame from (B, T, H, W) and repeat to (B, 3, H, W) for plotting."""
    if img_tensor.ndim == 4 and img_tensor.shape[1] != 3:
        return img_tensor[:, -1:, :, :].repeat(1, 3, 1, 1)
    return img_tensor


def _all_tensors_finite(obj: Any) -> bool:
    """Recursively verify all PyTorch tensors inside nested tuples/lists/dicts are finite."""
    if isinstance(obj, torch.Tensor):
        return bool(torch.isfinite(obj).all())
    if isinstance(obj, dict):
        return all(_all_tensors_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_tensors_finite(v) for v in obj)
    return True


def _temporal_check_amp(model: "nn.Module", num_frames: int, imgsz: int = 256) -> bool:
    """T-channel-safe AMP numerical check replacing Ultralytics' 3-channel bus.jpg check."""
    device = next(model.parameters()).device
    if device.type != "cuda":
        return False
    try:
        x = torch.rand((1, num_frames, imgsz, imgsz), device=device, dtype=torch.float32)
        with torch.no_grad():
            y_fp32 = model(x)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                y_fp16 = model(x)
        ok = _all_tensors_finite(y_fp32) and _all_tensors_finite(y_fp16)
        LOGGER.info(f"[TemporalYOLO] AMP check (ch={num_frames}): {'passed' if ok else 'disabled (non-finite)'}")
        return ok
    except Exception as exc:
        LOGGER.warning(f"[TemporalYOLO] AMP check failed ({exc}); falling back to FP32.")
        return False


if ULTRALYTICS_AVAILABLE:

    class TemporalDetectionValidator(DetectionValidator):
        """DetectionValidator using TemporalYOLODataset and last-frame plotting."""

        def __init__(
            self,
            *args: Any,
            data_root: str | Path,
            num_frames: int,
            max_frames: int = 7,
            boundary: str = "drop",
            split_name: str = "val",
            **kwargs: Any,
        ) -> None:
            super().__init__(*args, **kwargs)
            self.data_root = Path(data_root).resolve()
            self.num_frames = num_frames
            self.max_frames = max_frames
            self.boundary = boundary
            self.split_name = split_name

        def build_dataset(self, img_path: Any, mode: str = "val", batch: Optional[int] = None):
            stride_val = 0
            if self.model is not None:
                stride = getattr(_unwrap_model(self.model), "stride", 32)
                stride_val = int(stride.max()) if hasattr(stride, "max") else int(stride)
            gs = max(stride_val, 32)
            return TemporalYOLODataset(
                img_path=img_path,
                imgsz=self.args.imgsz,
                batch_size=batch or self.args.batch,
                augment=False,
                hyp=self.args,
                rect=False,
                cache=False,
                single_cls=self.args.single_cls or False,
                stride=int(gs),
                pad=0.0,
                prefix=f"{self.split_name} (T={self.num_frames}): ",
                task=self.args.task,
                classes=self.args.classes,
                data=self.data,
                data_root=self.data_root,
                split=self.split_name,
                num_frames=self.num_frames,
                max_frames=self.max_frames,
                boundary=self.boundary,
            )

        def plot_val_samples(self, batch: Dict[str, Any], ni: int) -> None:
            vis_batch = dict(batch)
            vis_batch["img"] = _last_frame_as_rgb(batch["img"])
            super().plot_val_samples(vis_batch, ni)

        def plot_predictions(self, batch: Dict[str, Any], preds: Any, ni: int) -> None:
            vis_batch = dict(batch)
            vis_batch["img"] = _last_frame_as_rgb(batch["img"])
            super().plot_predictions(vis_batch, preds, ni)

    class TemporalDetectionTrainer(DetectionTrainer):
        """Ultralytics DetectionTrainer customized for causal T-frame early-fusion YOLO11n."""

        def __init__(
            self,
            temporal_cfg: Dict[str, Any],
            overrides: Optional[Dict[str, Any]] = None,
            _callbacks: Optional[Any] = None,
        ) -> None:
            self.temporal_cfg = dict(temporal_cfg)
            self.data_root = Path(self.temporal_cfg["data_root"]).resolve()
            self.num_frames = int(self.temporal_cfg["num_frames"])
            self.max_frames = int(self.temporal_cfg.get("max_frames", 7))
            self.boundary = str(self.temporal_cfg.get("boundary", "drop"))
            self.model_cfg = str(self.temporal_cfg.get("model_cfg", "yolo11n.yaml"))
            self.pretrained_weights = self.temporal_cfg.get("pretrained_weights", "yolo11n.pt")
            self.init_mode = str(self.temporal_cfg.get("init_mode", "inflate"))
            super().__init__(overrides=overrides, _callbacks=_callbacks)

        def setup_model(self):
            """Build ch=T YOLO11n model with adapted pretrained weights."""
            nc = int(self.data["nc"])
            self.model = build_temporal_yolo11n(
                num_frames=self.num_frames,
                nc=nc,
                model_cfg=self.model_cfg,
                pretrained_weights=self.pretrained_weights,
                init_mode=self.init_mode,
                verbose=(RANK == -1),
            )
            return None  # Fresh training (not resuming a checkpoint)

        def get_model(self, cfg: Any = None, weights: Any = None, verbose: bool = True):
            return build_temporal_yolo11n(
                num_frames=self.num_frames,
                nc=int(self.data["nc"]),
                model_cfg=self.model_cfg,
                pretrained_weights=self.pretrained_weights,
                init_mode=self.init_mode,
                verbose=verbose,
            )

        def _setup_train(self, *args: Any, **kwargs: Any):
            """Run Ultralytics setup with a T-channel-safe AMP check."""
            orig_check_amp = getattr(ul_trainer_mod, "check_amp", None)
            num_frames = self.num_frames
            imgsz = int(self.args.imgsz)

            def _safe_amp(m: nn.Module) -> bool:
                return _temporal_check_amp(m, num_frames=num_frames, imgsz=imgsz)

            if orig_check_amp is not None:
                ul_trainer_mod.check_amp = _safe_amp
            try:
                return super()._setup_train(*args, **kwargs)
            finally:
                if orig_check_amp is not None:
                    ul_trainer_mod.check_amp = orig_check_amp

        def build_dataset(self, img_path: Any, mode: str = "train", batch: Optional[int] = None):
            stride_val = 0
            if self.model is not None:
                stride = getattr(_unwrap_model(self.model), "stride", 32)
                stride_val = int(stride.max()) if hasattr(stride, "max") else int(stride)
            gs = max(stride_val, 32)
            split_name = "train" if mode == "train" else "val"
            return TemporalYOLODataset(
                img_path=img_path,
                imgsz=self.args.imgsz,
                batch_size=batch,
                augment=(mode == "train"),
                hyp=self.args,
                rect=False,
                cache=False,
                single_cls=self.args.single_cls or False,
                stride=int(gs),
                pad=0.0,
                prefix=f"{split_name} (T={self.num_frames}): ",
                task=self.args.task,
                classes=self.args.classes,
                data=self.data,
                fraction=self.args.fraction if mode == "train" else 1.0,
                data_root=self.data_root,
                split=split_name,
                num_frames=self.num_frames,
                max_frames=self.max_frames,
                boundary=self.boundary,
            )

        def get_validator(self):
            self.loss_names = ("box_loss", "cls_loss", "dfl_loss")
            return TemporalDetectionValidator(
                self.test_loader,
                save_dir=self.save_dir,
                args=deepcopy(self.args),
                _callbacks=self.callbacks,
                data_root=self.data_root,
                num_frames=self.num_frames,
                max_frames=self.max_frames,
                boundary=self.boundary,
                split_name="val",
            )

        def plot_training_samples(self, batch: Dict[str, Any], ni: int) -> None:
            vis_batch = dict(batch)
            vis_batch["img"] = _last_frame_as_rgb(batch["img"])
            super().plot_training_samples(vis_batch, ni)

        def final_eval(self) -> None:
            """Evaluate best.pt directly on val without invoking 3-channel AutoBackend warmup."""
            if not self.best.exists():
                return
            LOGGER.info(f"\n[TemporalYOLO] Running final validation on {self.best} (T={self.num_frames})...")
            best_model, _ = load_temporal_checkpoint(self.best, device=self.device)
            self.validator.args.plots = self.args.plots
            orig_ema = self.ema.ema if self.ema is not None else None
            orig_model = self.model
            try:
                if self.ema is not None:
                    self.ema.ema = best_model
                else:
                    self.model = best_model
                self.metrics = self.validator(trainer=self)
            finally:
                if self.ema is not None:
                    self.ema.ema = orig_ema
                self.model = orig_model
            self.metrics.pop("fitness", None)
            self.run_callbacks("on_fit_epoch_end")
