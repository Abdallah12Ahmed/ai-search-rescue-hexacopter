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


class DetectionStage:
    """YOLOv8 detection stage (persons by default)."""

    def __init__(
        self,
        model_path: str = "",
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = "cuda:0",
        person_only: bool = True,
        person_class_id: int = 0,
        use_fp16: bool = False,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.person_only = person_only
        self.person_class_id = int(person_class_id)
        self.use_fp16 = use_fp16
        self.imgsz = None

        execution_mode = "DESKTOP"
        if runtime_config is not None:
            execution_mode = getattr(runtime_config, "EXECUTION_MODE", "DESKTOP")
            profiles = getattr(runtime_config, "MODEL_PROFILES", {})
            profile = profiles.get(execution_mode, {})
            model_path = profile.get("DETECTION_MODEL", model_path)
            imgsz = profile.get("IMGSZ")
            if imgsz is not None:
                self.imgsz = int(imgsz)
            if hasattr(runtime_config, "SHOW_ONLY_PERSON"):
                self.person_only = bool(getattr(runtime_config, "SHOW_ONLY_PERSON"))
            if hasattr(runtime_config, "PERSON_CLASS_ID"):
                self.person_class_id = int(getattr(runtime_config, "PERSON_CLASS_ID"))

        if self.device.startswith("cuda") and not torch.cuda.is_available():
            print("WARNING: CUDA not available, falling back to CPU")
            self.device = "cpu"

        self.model = self._load_model(model_path)
        print(f"[DetectionStage] mode={execution_mode} device={self.device} model={model_path}")

    def _load_model(self, model_path: str) -> YOLO:
        model_path = PROJECT_ROOT / model_path

        if not model_path.exists():
            best_model = PROJECT_ROOT / "models" / "best.pt"
            if best_model.exists():
                print(f"Using trained model: {best_model}")
                model_path = best_model
            else:
                model_name = model_path.name
                print(f"Model not found, downloading {model_name}...")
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

    def run(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
        with torch.no_grad():
            if self.imgsz is not None:
                results = self.model(
                    frame,
                    conf=self.conf_threshold,
                    iou=self.iou_threshold,
                    device=self.device,
                    half=self.use_fp16,
                    imgsz=self.imgsz,
                    verbose=False,
                )
            else:
                results = self.model(
                    frame,
                    conf=self.conf_threshold,
                    iou=self.iou_threshold,
                    device=self.device,
                    half=self.use_fp16,
                    verbose=False,
                )

        result = results[0]
        boxes = result.boxes

        detections: List[Dict] = []
        annotated_frame = frame.copy()

        for box in boxes:
            cls = int(box.cls[0])
            if self.person_only and cls != self.person_class_id:
                continue

            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            h, w = frame.shape[:2]
            x1 = max(0, min(x1, w - 1))
            x2 = max(0, min(x2, w - 1))
            y1 = max(0, min(y1, h - 1))
            y2 = max(0, min(y2, h - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "confidence": conf,
                    "class_id": cls,
                }
            )

        detections = self._apply_nms(detections, self.iou_threshold)

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            conf = det["confidence"]
            cls = det["class_id"]

            color = (0, 255, 0)
            thickness = 2
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)

            label = f"Person {conf:.2f}" if cls == self.person_class_id else f"Class {cls} {conf:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            font_thickness = 2

            (text_width, text_height), _ = cv2.getTextSize(
                label, font, font_scale, font_thickness
            )

            cv2.rectangle(
                annotated_frame,
                (x1, max(0, y1 - text_height - 10)),
                (x1 + text_width, y1),
                color,
                -1,
            )

            cv2.putText(
                annotated_frame,
                label,
                (x1, max(0, y1 - 5)),
                font,
                font_scale,
                (255, 255, 255),
                font_thickness,
            )

        return annotated_frame, detections

    @staticmethod
    def _iou(box_a: List[int], box_b: List[int]) -> float:
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])

        inter_w = max(0, x2 - x1)
        inter_h = max(0, y2 - y1)
        inter_area = inter_w * inter_h

        area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
        area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])

        union = area_a + area_b - inter_area
        if union <= 0:
            return 0.0

        return inter_area / union

    @classmethod
    def _apply_nms(cls, detections: List[Dict], iou_threshold: float) -> List[Dict]:
        if not detections:
            return []

        indices = sorted(range(len(detections)), key=lambda i: detections[i]["confidence"], reverse=True)
        keep: List[Dict] = []

        while indices:
            current = indices.pop(0)
            current_det = detections[current]
            keep.append(current_det)

            remaining = []
            for idx in indices:
                iou = cls._iou(current_det["bbox"], detections[idx]["bbox"])
                if iou <= iou_threshold:
                    remaining.append(idx)
            indices = remaining

        return keep
