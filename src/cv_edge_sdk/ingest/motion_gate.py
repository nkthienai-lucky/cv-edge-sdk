"""Motion-gated frame skipping state machine with hysteresis hold and periodic refresh."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator


def _resize_to_dst(src: np.ndarray, dst: np.ndarray) -> None:
    """Resize ``src`` into pre-allocated ``dst`` (downscaling with fast strided/INTER_AREA)."""
    dw, dh = int(dst.shape[1]), int(dst.shape[0])
    sh, sw = int(src.shape[0]), int(src.shape[1])
    if sw == dw and sh == dh:
        np.copyto(dst, src)
    else:
        cv2.resize(src, (dw, dh), dst=dst, interpolation=cv2.INTER_AREA)


class MotionGateConfig(BaseModel):
    """Configuration for MotionGate detector-skipping policy."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    downscale_width: int = Field(default=160, ge=8)
    downscale_height: int = Field(default=90, ge=8)
    pixel_diff_threshold: int = Field(default=20, ge=1, le=255)
    min_changed_ratio: float = Field(default=0.01, ge=0.0, le=1.0)
    hold_frames: int = Field(default=4, ge=0)
    max_skip_frames: int = Field(default=15, ge=0)
    blur_ksize: int | None = Field(default=None, ge=3)

    @field_validator("blur_ksize")
    @classmethod
    def _check_odd_blur(cls, value: int | None) -> int | None:
        if value is not None and value % 2 == 0:
            raise ValueError(f"blur_ksize must be odd, got {value}")
        return value


@dataclass(frozen=True, slots=True)
class MotionGateDecision:
    """Decision returned by MotionGate.evaluate() for a single frame."""

    should_run_detector: bool
    changed_ratio: float
    reason: str
    skipped_streak: int


class MotionGate:
    """Stateful zero-allocation pixel-diff gate reducing idle detector inference load."""

    def __init__(self, config: MotionGateConfig | None = None) -> None:
        self.config = config if config is not None else MotionGateConfig()
        dh = self.config.downscale_height
        dw = self.config.downscale_width
        self._has_prev = False
        self._prev_gray: np.ndarray | None = np.empty((dh, dw), dtype=np.uint8)
        self._cur_gray = np.empty((dh, dw), dtype=np.uint8)
        self._diff_buf = np.empty((dh, dw), dtype=np.uint8)
        self._mask_buf = np.empty((dh, dw), dtype=np.uint8)
        self._bgr_small = np.empty((dh, dw, 3), dtype=np.uint8)
        self._hold_remaining = 0
        self._skipped_streak = 0

    def reset(self) -> None:
        """Clear motion history and counters."""
        self._has_prev = False
        self._hold_remaining = 0
        self._skipped_streak = 0

    def _evaluate_cur_gray(self) -> MotionGateDecision:
        if self.config.blur_ksize is not None:
            k = int(self.config.blur_ksize)
            cv2.GaussianBlur(self._cur_gray, (k, k), 0.0, dst=self._cur_gray)

        if not self._has_prev or self._prev_gray is None:
            if self._prev_gray is None:
                self._prev_gray = np.empty_like(self._cur_gray)
            self._prev_gray, self._cur_gray = self._cur_gray, self._prev_gray
            self._has_prev = True
            self._hold_remaining = self.config.hold_frames
            self._skipped_streak = 0
            return MotionGateDecision(
                should_run_detector=True,
                changed_ratio=1.0,
                reason="warmup",
                skipped_streak=0,
            )

        cv2.absdiff(self._cur_gray, self._prev_gray, dst=self._diff_buf)
        self._prev_gray, self._cur_gray = self._cur_gray, self._prev_gray
        cv2.threshold(
            self._diff_buf,
            self.config.pixel_diff_threshold - 1,
            255,
            cv2.THRESH_BINARY,
            dst=self._mask_buf,
        )
        changed_ratio = float(cv2.countNonZero(self._mask_buf)) / float(self._diff_buf.size)

        if changed_ratio >= self.config.min_changed_ratio:
            self._hold_remaining = self.config.hold_frames
            self._skipped_streak = 0
            return MotionGateDecision(
                should_run_detector=True,
                changed_ratio=changed_ratio,
                reason="motion",
                skipped_streak=0,
            )

        if self._hold_remaining > 0:
            self._hold_remaining -= 1
            self._skipped_streak = 0
            return MotionGateDecision(
                should_run_detector=True,
                changed_ratio=changed_ratio,
                reason="hysteresis_hold",
                skipped_streak=0,
            )

        if self.config.max_skip_frames > 0 and self._skipped_streak >= self.config.max_skip_frames:
            self._skipped_streak = 0
            return MotionGateDecision(
                should_run_detector=True,
                changed_ratio=changed_ratio,
                reason="periodic_refresh",
                skipped_streak=0,
            )

        self._skipped_streak += 1
        return MotionGateDecision(
            should_run_detector=False,
            changed_ratio=changed_ratio,
            reason="static_skip",
            skipped_streak=self._skipped_streak,
        )

    def evaluate_luma(self, y_plane: np.ndarray) -> MotionGateDecision:
        """Evaluate motion directly on a 2D uint8 grayscale/NV12 Y-plane (zero-alloc)."""
        if not self.config.enabled:
            return MotionGateDecision(
                should_run_detector=True,
                changed_ratio=1.0,
                reason="disabled",
                skipped_streak=0,
            )
        if y_plane.ndim != 2:
            raise ValueError(f"Expected 2D Y-plane array, got shape {y_plane.shape}")
        _resize_to_dst(y_plane, self._cur_gray)
        return self._evaluate_cur_gray()

    def evaluate(self, frame_bgr: np.ndarray) -> MotionGateDecision:
        """Evaluate whether detector inference should run for the given BGR frame."""
        if not self.config.enabled:
            return MotionGateDecision(
                should_run_detector=True,
                changed_ratio=1.0,
                reason="disabled",
                skipped_streak=0,
            )
        _resize_to_dst(frame_bgr, self._bgr_small)
        cv2.cvtColor(self._bgr_small, cv2.COLOR_BGR2GRAY, dst=self._cur_gray)
        return self._evaluate_cur_gray()


class BatchCpuMotionGate:
    """Vectorized zero-allocation CPU MotionGate across ``N`` concurrent camera streams."""

    def __init__(self, num_cams: int, config: MotionGateConfig | None = None) -> None:
        n = int(num_cams)
        if n <= 0:
            raise ValueError(f"num_cams must be >= 1, got {num_cams}")
        self.num_cams = n
        self.config = config if config is not None else MotionGateConfig()
        dh = self.config.downscale_height
        dw = self.config.downscale_width
        self._prev_stack = np.empty((n, dh, dw), dtype=np.uint8)
        self._cur_stack = np.empty((n, dh, dw), dtype=np.uint8)
        self._diff_stack = np.empty((n, dh, dw), dtype=np.uint8)
        self._bgr_small = np.empty((dh, dw, 3), dtype=np.uint8)
        self._has_prev = np.zeros(n, dtype=bool)
        self._hold_remaining = np.zeros(n, dtype=np.int32)
        self._skipped_streak = np.zeros(n, dtype=np.int32)

    def reset(self, cam_idx: int | None = None) -> None:
        """Reset state for one camera or all cameras."""
        if cam_idx is None:
            self._has_prev.fill(False)
            self._hold_remaining.fill(0)
            self._skipped_streak.fill(0)
        else:
            idx = int(cam_idx)
            self._has_prev[idx] = False
            self._hold_remaining[idx] = 0
            self._skipped_streak[idx] = 0

    def _finish_batch(self) -> list[MotionGateDecision]:
        thresh = self.config.pixel_diff_threshold
        min_ratio = self.config.min_changed_ratio
        hold_frames = self.config.hold_frames
        max_skip = self.config.max_skip_frames
        plane_pixels = float(self._cur_stack.shape[1] * self._cur_stack.shape[2])

        all_warm = bool(np.all(self._has_prev))
        dw = self._cur_stack.shape[2]
        cv2.absdiff(
            self._cur_stack.reshape(-1, dw),
            self._prev_stack.reshape(-1, dw),
            dst=self._diff_stack.reshape(-1, dw),
        )
        changed_counts = np.count_nonzero(self._diff_stack >= thresh, axis=(1, 2))
        self._prev_stack, self._cur_stack = self._cur_stack, self._prev_stack

        decisions: list[MotionGateDecision] = []
        for idx in range(self.num_cams):
            if not all_warm and not bool(self._has_prev[idx]):
                self._has_prev[idx] = True
                self._hold_remaining[idx] = hold_frames
                self._skipped_streak[idx] = 0
                decisions.append(
                    MotionGateDecision(
                        should_run_detector=True,
                        changed_ratio=1.0,
                        reason="warmup",
                        skipped_streak=0,
                    )
                )
                continue
            ratio = float(changed_counts[idx]) / plane_pixels
            if ratio >= min_ratio:
                self._hold_remaining[idx] = hold_frames
                self._skipped_streak[idx] = 0
                decisions.append(
                    MotionGateDecision(
                        should_run_detector=True,
                        changed_ratio=ratio,
                        reason="motion",
                        skipped_streak=0,
                    )
                )
            elif int(self._hold_remaining[idx]) > 0:
                self._hold_remaining[idx] -= 1
                self._skipped_streak[idx] = 0
                decisions.append(
                    MotionGateDecision(
                        should_run_detector=True,
                        changed_ratio=ratio,
                        reason="hysteresis_hold",
                        skipped_streak=0,
                    )
                )
            elif max_skip > 0 and int(self._skipped_streak[idx]) >= max_skip:
                self._skipped_streak[idx] = 0
                decisions.append(
                    MotionGateDecision(
                        should_run_detector=True,
                        changed_ratio=ratio,
                        reason="periodic_refresh",
                        skipped_streak=0,
                    )
                )
            else:
                streak = int(self._skipped_streak[idx]) + 1
                self._skipped_streak[idx] = streak
                decisions.append(
                    MotionGateDecision(
                        should_run_detector=False,
                        changed_ratio=ratio,
                        reason="static_skip",
                        skipped_streak=streak,
                    )
                )
        return decisions

    def evaluate_batch_luma(self, luma_planes: Sequence[np.ndarray]) -> list[MotionGateDecision]:
        """Evaluate motion across ``N`` 2D uint8 luma planes in one vectorized pass."""
        if len(luma_planes) != self.num_cams:
            raise ValueError(f"Expected {self.num_cams} luma planes, got {len(luma_planes)}")
        if not self.config.enabled:
            return [
                MotionGateDecision(
                    should_run_detector=True,
                    changed_ratio=1.0,
                    reason="disabled",
                    skipped_streak=0,
                )
                for _ in range(self.num_cams)
            ]
        k = self.config.blur_ksize
        for idx, y_plane in enumerate(luma_planes):
            if y_plane.ndim != 2:
                raise ValueError(f"Expected 2D Y-plane at index {idx}, got shape {y_plane.shape}")
            dst = self._cur_stack[idx]
            _resize_to_dst(y_plane, dst)
            if k is not None:
                cv2.GaussianBlur(dst, (int(k), int(k)), 0.0, dst=dst)
        return self._finish_batch()

    def evaluate_batch(self, frames_bgr: Sequence[np.ndarray]) -> list[MotionGateDecision]:
        """Evaluate motion across ``N`` BGR frames in one vectorized pass."""
        if len(frames_bgr) != self.num_cams:
            raise ValueError(f"Expected {self.num_cams} BGR frames, got {len(frames_bgr)}")
        if not self.config.enabled:
            return [
                MotionGateDecision(
                    should_run_detector=True,
                    changed_ratio=1.0,
                    reason="disabled",
                    skipped_streak=0,
                )
                for _ in range(self.num_cams)
            ]
        k = self.config.blur_ksize
        for idx, frame_bgr in enumerate(frames_bgr):
            _resize_to_dst(frame_bgr, self._bgr_small)
            dst = self._cur_stack[idx]
            cv2.cvtColor(self._bgr_small, cv2.COLOR_BGR2GRAY, dst=dst)
            if k is not None:
                cv2.GaussianBlur(dst, (int(k), int(k)), 0.0, dst=dst)
        return self._finish_batch()
