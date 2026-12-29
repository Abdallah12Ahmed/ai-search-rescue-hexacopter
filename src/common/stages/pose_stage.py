from pathlib import Path
from typing import List, Dict, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

try:
    import config as runtime_config
except Exception:
    runtime_config = None


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class PoseStage:
    """YOLOv8 pose estimation stage (per person crop)."""

    def __init__(
        self,
        model_path: str = "",
        device: str = "cuda:0",
        use_fp16: bool = False,
        pose_every_n: int = 1,
        bbox_padding: float = 0.15,
        keypoint_conf_thresh: float = 0.3,
    ) -> None:
        self.device = device
        self.use_fp16 = use_fp16
        self.pose_every_n = max(1, int(pose_every_n))
        self.bbox_padding = max(0.0, float(bbox_padding))
        self.keypoint_conf_thresh = float(keypoint_conf_thresh)
        self.execution_mode = "DESKTOP"
        self.visualize = True
        self._last_keypoints = {}
        self.last_pose_ran = False

        if runtime_config is not None:
            self.execution_mode = getattr(runtime_config, "EXECUTION_MODE", "DESKTOP")
            profiles = getattr(runtime_config, "MODEL_PROFILES", {})
            profile = profiles.get(self.execution_mode, {})
            model_path = profile.get("POSE_MODEL", model_path)
            pose_every_n = profile.get("POSE_EVERY_N", self.pose_every_n)
            self.pose_every_n = max(1, int(pose_every_n))
            if self.execution_mode == "JETSON":
                self.visualize = bool(getattr(runtime_config, "JETSON_VISUALIZE", True))

        if self.device.startswith("cuda") and not torch.cuda.is_available():
            print("WARNING: CUDA not available, falling back to CPU")
            self.device = "cpu"

        self.model = self._load_model(model_path)
        print(f"[PoseStage] mode={self.execution_mode} device={self.device} model={model_path}")

    def _load_model(self, model_path: str) -> YOLO:
        model_path = PROJECT_ROOT / model_path

        if not model_path.exists():
            model_name = model_path.name
            print(f"Pose model not found, downloading {model_name}...")
            model = YOLO(model_name)
            model_path.parent.mkdir(exist_ok=True, parents=True)
            downloaded = Path(model_name)
            if downloaded.exists():
                downloaded.replace(model_path)
            model.to(self.device)
            return model

        model = YOLO(str(model_path))
        model.to(self.device)
        return model

    def run(self, frame: np.ndarray, detections: List[Dict], frame_index: int) -> np.ndarray:
        if not detections:
            self.last_pose_ran = False
            return frame

        annotated = frame if self.execution_mode == "JETSON" else frame.copy()
        h, w = frame.shape[:2]
        should_run_pose = frame_index % self.pose_every_n == 0
        self.last_pose_ran = should_run_pose

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cache_key = det.get("track_id")
            if cache_key is None:
                cache_key = id(det)

            if not should_run_pose:
                cached = self._last_keypoints.get(cache_key)
                if cached is not None:
                    det["keypoints"] = cached
                    if self.visualize:
                        self._draw_keypoints(annotated, cached)
                continue

            x1 = max(0, min(int(x1), w - 1))
            x2 = max(0, min(int(x2), w - 1))
            y1 = max(0, min(int(y1), h - 1))
            y2 = max(0, min(int(y2), h - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            pad_w = int(round((x2 - x1) * self.bbox_padding))
            pad_h = int(round((y2 - y1) * self.bbox_padding))
            px1 = max(0, x1 - pad_w)
            py1 = max(0, y1 - pad_h)
            px2 = min(w - 1, x2 + pad_w)
            py2 = min(h - 1, y2 + pad_h)

            if px2 <= px1 or py2 <= py1:
                continue

            crop = annotated[py1:py2, px1:px2]
            if crop.size == 0:
                continue

            with torch.no_grad():
                results = self.model(crop, device=self.device, half=self.use_fp16, verbose=False)
            # Avoid drawing a second bounding box from the pose stage; detector box is the single source of truth.
            # Keep keypoints/skeleton only to prevent overlapping green/blue boxes.
            pose_plot = None
            if self.execution_mode != "JETSON" and self.visualize:
                pose_plot = results[0].plot(boxes=False)

            if results[0].keypoints is not None and results[0].keypoints.data is not None:
                kpts = results[0].keypoints.data.cpu().numpy()
                if kpts.shape[0] > 0:
                    det["keypoints"] = self._offset_keypoints(
                        kpts[0],
                        px1,
                        py1,
                        self.keypoint_conf_thresh,
                    )
                    self._last_keypoints[cache_key] = det["keypoints"]
            if self.visualize:
                if self.execution_mode == "JETSON":
                    if "keypoints" in det:
                        self._draw_keypoints(annotated, det["keypoints"])
                else:
                    if pose_plot is None or pose_plot.size == 0:
                        continue
                    if pose_plot.shape[:2] != crop.shape[:2]:
                        pose_plot = pose_plot[: crop.shape[0], : crop.shape[1]]
                    annotated[py1:py2, px1:px2] = pose_plot

        return annotated

    @staticmethod
    def _offset_keypoints(
        kpts: np.ndarray,
        x_offset: int,
        y_offset: int,
        conf_thresh: float,
    ) -> List[Tuple[float, float, float]]:
        adjusted = []
        for x, y, conf in kpts:
            if float(conf) < conf_thresh:
                adjusted.append((float("nan"), float("nan"), 0.0))
                continue
            adjusted.append((float(x + x_offset), float(y + y_offset), float(conf)))
        return adjusted

    def _draw_keypoints(self, frame: np.ndarray, kpts: List[Tuple[float, float, float]]) -> None:
        if not kpts:
            return
        # COCO keypoint skeleton (17 keypoints).
        skeleton = [
            (5, 7), (7, 9),
            (6, 8), (8, 10),
            (5, 6),
            (5, 11), (6, 12),
            (11, 12),
            (11, 13), (13, 15),
            (12, 14), (14, 16),
        ]

        for i, j in skeleton:
            if i >= len(kpts) or j >= len(kpts):
                continue
            x1, y1, c1 = kpts[i]
            x2, y2, c2 = kpts[j]
            if c1 < self.keypoint_conf_thresh or c2 < self.keypoint_conf_thresh:
                continue
            cv2.line(
                frame,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (0, 255, 255),
                2,
            )

        for x, y, conf in kpts:
            if conf < self.keypoint_conf_thresh:
                continue
            cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 255), -1)
