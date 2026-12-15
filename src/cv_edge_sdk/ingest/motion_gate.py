"""Motion-gated frame skipping state machine with hysteresis hold and periodic refresh."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator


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
    """Stateful pixel-diff gate reducing idle detector inference load."""

    def __init__(self, config: MotionGateConfig | None = None) -> None:
        self.config = config if config is not None else MotionGateConfig()
        self._prev_gray: np.ndarray | None = None
        self._hold_remaining = 0
        self._skipped_streak = 0

    def reset(self) -> None:
        """Clear motion history and counters."""
        self._prev_gray = None
        self._hold_remaining = 0
        self._skipped_streak = 0

    def _evaluate_gray_downscaled(self, gray: np.ndarray) -> MotionGateDecision:
        if self.config.blur_ksize is not None:
            k = int(self.config.blur_ksize)
            gray = cv2.GaussianBlur(gray, (k, k), 0.0)

        if self._prev_gray is None:
            self._prev_gray = gray
            self._hold_remaining = self.config.hold_frames
            self._skipped_streak = 0
            return MotionGateDecision(
                should_run_detector=True,
                changed_ratio=1.0,
                reason="warmup",
                skipped_streak=0,
            )

        diff = cv2.absdiff(gray, self._prev_gray)
        self._prev_gray = gray
        _, mask_u8 = cv2.threshold(
            diff, self.config.pixel_diff_threshold - 1, 255, cv2.THRESH_BINARY
        )
        changed_ratio = float(cv2.countNonZero(mask_u8)) / float(diff.size)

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
        """Evaluate motion directly on a 2D uint8 grayscale/NV12 Y-plane (skips BGR2GRAY)."""
        if not self.config.enabled:
            return MotionGateDecision(
                should_run_detector=True,
                changed_ratio=1.0,
                reason="disabled",
                skipped_streak=0,
            )
        if y_plane.ndim != 2:
            raise ValueError(f"Expected 2D Y-plane array, got shape {y_plane.shape}")
        gray = (
            cv2.resize(
                y_plane,
                (self.config.downscale_width, self.config.downscale_height),
                interpolation=cv2.INTER_AREA,
            )
            if (
                int(y_plane.shape[1]) != self.config.downscale_width
                or int(y_plane.shape[0]) != self.config.downscale_height
            )
            else y_plane.copy()
        )
        return self._evaluate_gray_downscaled(gray)

    def evaluate(self, frame_bgr: np.ndarray) -> MotionGateDecision:
        """Evaluate whether detector inference should run for the given BGR frame."""
        if not self.config.enabled:
            return MotionGateDecision(
                should_run_detector=True,
                changed_ratio=1.0,
                reason="disabled",
                skipped_streak=0,
            )

        resized = cv2.resize(
            frame_bgr,
            (self.config.downscale_width, self.config.downscale_height),
            interpolation=cv2.INTER_AREA,
        )
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        return self._evaluate_gray_downscaled(gray)
