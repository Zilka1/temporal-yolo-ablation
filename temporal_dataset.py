"""Temporal dataset and multi-channel augmentation pipeline for EuroFighter_YOLO.

Key properties:
- Strictly causal windows: for target frame t, the input channel stack is
  [I_{t-(T-1)}, ..., I_{t-1}, I_t], so the LAST channel (index -1) is always
  the frame being predicted.
- Fair ablation alignment: all T values (e.g. 1, 3, 5, 7) are evaluated on the
  exact same target frames (aligned to max_T, e.g. I007..I300 when max_T=7 and
  boundary='drop'), with zero cross-sequence leakage.
- Channel-safe geometric transforms: works identically for arbitrary channel
  counts T in {1, 3, 5, 7, ...} without OpenCV 4-channel Scalar bugs or
  BGR->RGB channel reversal.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover - allows offline unit checks without cv2
    cv2 = None  # type: ignore[assignment]

try:
    import torch
    from ultralytics.data.augment import (
        Compose,
        Format,
        LetterBox,
        Mosaic,
        RandomFlip,
        RandomPerspective,
    )
    from ultralytics.data.dataset import YOLODataset

    ULTRALYTICS_AVAILABLE = True
except ImportError:  # pragma: no cover - allows dataset indexing checks without torch/ultralytics
    torch = None  # type: ignore[assignment]
    Compose = object  # type: ignore[assignment,misc]
    Format = object  # type: ignore[assignment,misc]
    LetterBox = object  # type: ignore[assignment,misc]
    Mosaic = object  # type: ignore[assignment,misc]
    RandomFlip = object  # type: ignore[assignment,misc]
    RandomPerspective = object  # type: ignore[assignment,misc]
    YOLODataset = object  # type: ignore[assignment,misc]
    ULTRALYTICS_AVAILABLE = False


FRAME_PATTERN = re.compile(r"^(?P<seq>.+)_I(?P<idx>\d+)\.(?P<ext>png|jpg|jpeg|bmp|tif|tiff)$", re.IGNORECASE)


@dataclass(frozen=True)
class TemporalSample:
    """One strictly causal temporal window ending at target frame `target_path`."""

    seq_name: str
    frame_idx: int
    target_path: str
    label_path: str
    window_paths: Tuple[str, ...]  # Length T; window_paths[-1] == target_path


def parse_frame_filename(filename: str) -> Tuple[str, int]:
    """Parse filenames like 'TestCase01_I007.png' -> ('TestCase01', 7)."""
    match = FRAME_PATTERN.match(filename)
    if not match:
        raise ValueError(
            f"Filename '{filename}' does not match expected '<Sequence>_I<Index>.<ext>' pattern."
        )
    return match.group("seq"), int(match.group("idx"))


def discover_sequences(data_root: str | Path, split: str) -> Dict[str, List[Tuple[int, Path, Path]]]:
    """Discover and chronologically sort all sequences in a split ('train', 'val', 'test').

    Returns:
        Dict mapping seq_name -> sorted list of (frame_idx, img_path, label_path).
    """
    root = Path(data_root).resolve()
    img_dir = root / "images" / split
    lbl_dir = root / "labels" / split
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {img_dir}")
    if not lbl_dir.is_dir():
        raise FileNotFoundError(f"Labels directory not found: {lbl_dir}")

    sequences: Dict[str, List[Tuple[int, Path, Path]]] = {}
    for entry in sorted(os.listdir(img_dir)):
        img_path = img_dir / entry
        if not img_path.is_file():
            continue
        seq_name, frame_idx = parse_frame_filename(entry)
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        sequences.setdefault(seq_name, []).append((frame_idx, img_path, lbl_path))

    # Sort each sequence strictly by integer frame index and verify continuity
    for seq_name, items in sequences.items():
        items.sort(key=lambda x: x[0])
        indices = [x[0] for x in items]
        if len(set(indices)) != len(indices):
            raise ValueError(f"Duplicate frame indices found in sequence '{seq_name}' ({split}).")

    return dict(sorted(sequences.items()))


def build_causal_samples(
    data_root: str | Path,
    split: str,
    num_frames: int,
    max_frames: int = 7,
    boundary: str = "drop",
) -> List[TemporalSample]:
    """Build strictly causal temporal windows for a split.

    For target position i in a sequence:
        window = [seq[i - (T - 1)], ..., seq[i - 1], seq[i]]
    so the LAST frame in the window is ALWAYS the frame being predicted.

    Args:
        data_root: Path to EuroFighter_YOLO directory.
        split: 'train', 'val', or 'test'.
        num_frames: Temporal window size T (e.g., 1, 3, 5, 7).
        max_frames: Largest T in the ablation (default 7). When boundary='drop',
            all T values start at index (max_frames - 1) so every model trains
            and evaluates on the exact same target frames.
        boundary:
            - 'drop': Drop the first (max(num_frames, max_frames) - 1) frames of
              each sequence so all T in {1, 3, 5, 7} share identical target frames.
            - 'pad': Keep all frames in every sequence by edge-replicating the
              first frame of the sequence for indices < 0.
    """
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}")
    if boundary not in ("drop", "pad"):
        raise ValueError(f"boundary must be 'drop' or 'pad', got '{boundary}'")

    sequences = discover_sequences(data_root, split)
    effective_max_t = max(num_frames, max_frames)
    start_pos = (effective_max_t - 1) if boundary == "drop" else 0

    samples: List[TemporalSample] = []
    for seq_name, items in sequences.items():
        n = len(items)
        if n <= start_pos:
            raise ValueError(
                f"Sequence '{seq_name}' ({split}) has only {n} frames; need > {start_pos}."
            )
        for pos in range(start_pos, n):
            frame_idx, target_img, target_lbl = items[pos]
            window: List[str] = []
            for offset in range(num_frames - 1, -1, -1):
                src_pos = pos - offset
                if src_pos < 0:
                    if boundary == "pad":
                        src_pos = 0
                    else:  # pragma: no cover - prevented by start_pos
                        raise RuntimeError("Invalid negative frame index under boundary='drop'.")
                window.append(str(items[src_pos][1]))

            assert window[-1] == str(target_img), "Causal invariant violated: last frame != target frame!"
            samples.append(
                TemporalSample(
                    seq_name=seq_name,
                    frame_idx=frame_idx,
                    target_path=str(target_img),
                    label_path=str(target_lbl),
                    window_paths=tuple(window),
                )
            )
    return samples


def load_grayscale_frame(path: str | Path) -> np.ndarray:
    """Load a single frame as a 2D uint8 grayscale numpy array (H, W)."""
    if cv2 is not None:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return img
    with Image.open(path) as pil_img:
        return np.asarray(pil_img.convert("L"), dtype=np.uint8)


def load_causal_stack(window_paths: Sequence[str | Path]) -> np.ndarray:
    """Load T grayscale frames and stack along the channel axis -> (H, W, T) uint8.

    Channel order is strictly chronological:
        channel 0   = t - (T - 1) (oldest)
        channel T-1 = t           (target frame to predict on)
    """
    frames = [load_grayscale_frame(p) for p in window_paths]
    stack = np.stack(frames, axis=-1)
    if stack.ndim != 3:
        raise RuntimeError(f"Expected 3D stack (H, W, T), got shape {stack.shape}")
    return stack


def resize_multichannel(img: np.ndarray, new_w: int, new_h: int, interp: Optional[int] = None) -> np.ndarray:
    """Resize an (H, W, C) uint8 array safely for ANY channel count C >= 1."""
    h, w, c = img.shape
    if (w, h) == (new_w, new_h):
        return img
    if cv2 is not None:
        if interp is None:
            interp = cv2.INTER_AREA if (new_w < w or new_h < h) else cv2.INTER_LINEAR
        if c <= 4:
            resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
            if resized.ndim == 2:
                resized = resized[..., None]
            return resized
        # For C > 4, resize per-channel to avoid OpenCV multi-channel quirks
        out = np.empty((new_h, new_w, c), dtype=img.dtype)
        for ch_idx in range(c):
            out[:, :, ch_idx] = cv2.resize(img[:, :, ch_idx], (new_w, new_h), interpolation=interp)
        return out

    # Fallback via PIL when OpenCV is unavailable
    out = np.empty((new_h, new_w, c), dtype=img.dtype)
    resample = Image.Resampling.BILINEAR
    for ch_idx in range(c):
        out[:, :, ch_idx] = np.asarray(
            Image.fromarray(img[:, :, ch_idx]).resize((new_w, new_h), resample=resample),
            dtype=img.dtype,
        )
    return out


def pad_multichannel(
    img: np.ndarray, top: int, bottom: int, left: int, right: int, pad_value: int = 114
) -> np.ndarray:
    """Constant-value padding for (H, W, C) arrays without OpenCV 4-channel Scalar limit."""
    h, w, c = img.shape
    if top == 0 and bottom == 0 and left == 0 and right == 0:
        return img
    out = np.full((h + top + bottom, w + left + right, c), pad_value, dtype=img.dtype)
    out[top : top + h, left : left + w, :] = img
    return out


def warp_affine_multichannel(
    img: np.ndarray,
    M: np.ndarray,
    dsize: Tuple[int, int],
    border_value: int = 114,
    perspective: bool = False,
) -> np.ndarray:
    """Apply identical affine/perspective warp to every channel of an (H, W, C) image."""
    assert cv2 is not None, "OpenCV (cv2) is required for geometric augmentations."
    w_out, h_out = dsize
    c = img.shape[2]
    out = np.empty((h_out, w_out, c), dtype=img.dtype)
    warp_fn = cv2.warpPerspective if perspective else cv2.warpAffine
    for ch_idx in range(c):
        out[:, :, ch_idx] = warp_fn(
            img[:, :, ch_idx],
            M,
            dsize=dsize,
            borderValue=border_value,
        )
    return out


# ---------------------------------------------------------------------------
# Ultralytics Multi-Channel Transforms & Dataset
# ---------------------------------------------------------------------------
if ULTRALYTICS_AVAILABLE:

    class MultiChannelLetterBox(LetterBox):
        """Drop-in replacement for Ultralytics LetterBox supporting arbitrary T channels."""

        def apply_image(self, labels: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
            img = labels["img"]
            if img.ndim == 2:
                img = img[..., None]
            shape = img.shape[:2]
            new_unpad = params["new_unpad"]  # (w, h)
            if shape[::-1] != new_unpad:
                interp = getattr(self, "interpolation", cv2.INTER_LINEAR)
                img = resize_multichannel(img, new_unpad[0], new_unpad[1], interp=interp)
            pad_val = int(getattr(self, "padding_value", 114))
            img = pad_multichannel(
                img,
                params["top"],
                params["bottom"],
                params["left"],
                params["right"],
                pad_value=pad_val,
            )
            labels["img"] = img
            labels["resized_shape"] = params["new_shape"]
            return labels

    class MultiChannelRandomPerspective(RandomPerspective):
        """Channel-safe RandomPerspective applying the exact same warp to all T frames."""

        def apply_image(self, labels: Dict[str, Any], params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            img = labels["img"]
            if img.ndim == 2:
                img = img[..., None]
            assert params is not None
            M = params["M"]
            size = params["size"]
            img = warp_affine_multichannel(
                img,
                M if self.perspective else M[:2],
                dsize=size,
                border_value=114,
                perspective=bool(self.perspective),
            )
            labels["img"] = img
            labels["resized_shape"] = img.shape[:2]
            return labels

    class MultiChannelFormat(Format):
        """Format transform that preserves causal channel ordering (NO BGR->RGB reversal)."""

        def _format_img(self, img: np.ndarray) -> "torch.Tensor":
            if img.ndim == 2:
                img = img[..., None]
            # Transpose (H, W, T) -> (T, H, W) WITHOUT reversing channels!
            # Channel 0 remains oldest frame (t - (T-1)); channel T-1 remains target frame t.
            img = np.ascontiguousarray(img.transpose(2, 0, 1))
            return torch.from_numpy(img)

    class TemporalYOLODataset(YOLODataset):
        """Ultralytics YOLODataset returning strictly causal T-frame grayscale stacks.

        Loads T consecutive frames on the fly from EuroFighter_YOLO without
        duplicating images on disk. Every sample's label corresponds to the LAST
        frame in its causal window [t-(T-1), ..., t].
        """

        def __init__(
            self,
            *args: Any,
            data_root: str | Path,
            split: str,
            num_frames: int = 1,
            max_frames: int = 7,
            boundary: str = "drop",
            **kwargs: Any,
        ) -> None:
            self.data_root = Path(data_root).resolve()
            self.split = split
            self.num_frames = num_frames
            self.max_frames = max_frames
            self.boundary = boundary

            self.temporal_samples: List[TemporalSample] = build_causal_samples(
                data_root=self.data_root,
                split=self.split,
                num_frames=self.num_frames,
                max_frames=self.max_frames,
                boundary=self.boundary,
            )
            self._sample_by_target: Dict[str, TemporalSample] = {
                s.target_path: s for s in self.temporal_samples
            }
            # Preload all unique grayscale frames for this split into RAM (~29 MB train, ~15 MB val).
            # Eliminates NFS disk I/O bottleneck across all T in {1, 3, 5, 7}.
            unique_paths = sorted({p for s in self.temporal_samples for p in s.window_paths})
            self._frame_cache: Dict[str, np.ndarray] = {
                p: load_grayscale_frame(p) for p in unique_paths
            }
            # Disable Ultralytics' single-image cache since we assemble T-stacks from _frame_cache
            kwargs["cache"] = False
            if isinstance(kwargs.get("data"), dict):
                kwargs["data"] = {**kwargs["data"], "channels": self.num_frames}
            super().__init__(*args, **kwargs)

        def get_img_files(self, img_path: Any) -> List[str]:
            """Return only the aligned target frame paths for this split."""
            return [s.target_path for s in self.temporal_samples]

        def load_image(self, i: int, rect_mode: bool = True) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]:
            """Load the causal T-frame stack for sample i as (H, W, T) uint8."""
            f = self.im_files[i]
            sample = self._sample_by_target[f]
            im = np.stack([self._frame_cache[p] for p in sample.window_paths], axis=-1)  # (H, W, T) uint8
            h0, w0 = im.shape[:2]

            if rect_mode:
                r = self.imgsz / max(h0, w0)
                if r != 1:
                    w_new = min(int(round(w0 * r)), self.imgsz)
                    h_new = min(int(round(h0 * r)), self.imgsz)
                    interp = cv2.INTER_LINEAR if r > 1 else cv2.INTER_AREA
                    im = resize_multichannel(im, w_new, h_new, interp=interp)
            elif not (h0 == w0 == self.imgsz):
                im = resize_multichannel(im, self.imgsz, self.imgsz, interp=cv2.INTER_LINEAR)

            if self.augment:
                self.ims[i], self.im_hw0[i], self.im_hw[i] = im, (h0, w0), im.shape[:2]
                if hasattr(self, "buffer"):
                    self.buffer.append(i)
                    max_buf = getattr(self, "max_buffer_length", 100)
                    if 1 < len(self.buffer) >= max_buf:
                        j = self.buffer.pop(0)
                        if self.cache != "ram":
                            self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None
            return im, (h0, w0), im.shape[:2]

        def build_transforms(self, hyp: Optional[Any] = None):
            """Build temporally-coherent, channel-safe augmentation pipeline."""
            if self.augment:
                hyp.mosaic = hyp.mosaic if self.augment and not self.rect else 0.0
                mosaic = Mosaic(self, imgsz=self.imgsz, p=hyp.mosaic)
                affine = MultiChannelRandomPerspective(
                    degrees=hyp.degrees,
                    translate=hyp.translate,
                    scale=hyp.scale,
                    shear=hyp.shear,
                    perspective=hyp.perspective,
                    size=(self.imgsz, self.imgsz),
                    preserve_obb=getattr(self, "use_obb", False),
                )
                pre_transform = Compose([mosaic, affine])
                # Note: RandomHSV and Albumentations are intentionally omitted because
                # they assume 3-channel BGR/RGB images. Flips are applied identically
                # across all T channels, preserving temporal & spatial motion consistency.
                transforms = Compose(
                    [
                        pre_transform,
                        RandomFlip(direction="vertical", p=hyp.flipud),
                        RandomFlip(direction="horizontal", p=hyp.fliplr),
                    ]
                )
            else:
                transforms = Compose(
                    [MultiChannelLetterBox(new_shape=(self.imgsz, self.imgsz), auto=False, scaleup=True)]
                )

            transforms.append(
                MultiChannelFormat(
                    bbox_format="xywh",
                    normalize=True,
                    return_mask=getattr(self, "use_segments", False),
                    return_keypoint=getattr(self, "use_keypoints", False),
                    return_obb=getattr(self, "use_obb", False),
                    batch_idx=True,
                    mask_ratio=getattr(hyp, "mask_ratio", 4),
                    mask_overlap=getattr(hyp, "overlap_mask", True),
                    bgr=0.0,  # Never swap channels
                )
            )
            return transforms
else:  # pragma: no cover
    TemporalYOLODataset = None  # type: ignore[assignment,misc]
