"""
Alert handling for decision-stage events.
Non-blocking, configurable, and safe for headless execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import time
from typing import Optional


@dataclass
class AlertConfig:
    enabled: bool = False
    cooldown_sec: int = 30
    min_consecutive_frames: int = 5
    alert_type: str = "LOG"
    debug_logging: bool = False


class AlertManager:
    def __init__(self, config: AlertConfig) -> None:
        self.config = config
        self._consecutive = 0
        self._last_alert_time = 0.0

    def update(self, fall_detected: bool, frame_index: int) -> None:
        if not self.config.enabled:
            return

        if fall_detected:
            self._consecutive += 1
        else:
            self._consecutive = 0

        if self._consecutive < self.config.min_consecutive_frames:
            return

        now = time.monotonic()
        elapsed = now - self._last_alert_time
        if elapsed < float(self.config.cooldown_sec):
            if self.config.debug_logging:
                remaining = float(self.config.cooldown_sec) - elapsed
                print(
                    f"[DEBUG] alert cooldown active frame={frame_index} "
                    f"remaining={remaining:.1f}s"
                )
            return

        if self.config.debug_logging:
            print(f"[DEBUG] alert armed frame={frame_index}")

        self._trigger_alert(frame_index)
        self._last_alert_time = now

    def _trigger_alert(self, frame_index: int) -> None:
        if self.config.alert_type == "FILE":
            self._write_alert_file(frame_index)
        else:
            # Default to LOG for unknown types to remain safe and non-blocking.
            print("[ALERT] FALL DETECTED")

        if self.config.debug_logging:
            print(f"[DEBUG] alert triggered frame={frame_index} type={self.config.alert_type}")

    @staticmethod
    def _write_alert_file(frame_index: int) -> None:
        timestamp = datetime.now().isoformat()
        with open("alerts.log", "a", encoding="utf-8") as f:
            f.write(f"{timestamp} FALL DETECTED frame={frame_index}\n")
