"""
Person Detection Module
YOLOv8-based person detector for drone rescue system
"""

import cv2
import numpy as np
import torch
from typing import List, Dict, Optional
from src.common.stages import DetectionStage
try:
    import config as runtime_config
except Exception:
    runtime_config = None


class PersonDetector:
    """YOLOv8-based person detector"""
    
    def __init__(self,
                 model_variant: str = "",
                 conf_threshold: float = 0.5,
                 iou_threshold: float = 0.45,
                 device: str = "cuda",
                 img_size: int = 640,
                 person_class_id: int = 0):
        """
        Initialize person detector
        
        Args:
            model_variant: YOLOv8 model variant (e.g., 'yolov8x.pt')
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            device: Device to run inference on ('cuda' or 'cpu')
            img_size: Input image size
            person_class_id: COCO class ID for person (default: 0)
        """
        self.model_variant = model_variant
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.img_size = img_size
        self.person_class_id = person_class_id

        if runtime_config is not None:
            execution_mode = getattr(runtime_config, "EXECUTION_MODE", "DESKTOP")
            profiles = getattr(runtime_config, "MODEL_PROFILES", {})
            profile = profiles.get(execution_mode, {})
            self.model_variant = profile.get("DETECTION_MODEL", self.model_variant)
            imgsz = profile.get("IMGSZ")
            if imgsz is not None:
                self.img_size = int(imgsz)
        
        # Check CUDA availability
        if device == "cuda" and not torch.cuda.is_available():
            print("Warning: CUDA not available, falling back to CPU")
            self.device = "cpu"
        
        # Load model via DetectionStage (single source of truth).
        stage = DetectionStage(
            model_path=self.model_variant,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            device=self.device,
            person_only=True,
            use_fp16=False,
        )
        self.model = stage.model

        print(f"PersonDetector initialized:")
        print(f"  Model: {self.model_variant}")
        print(f"  Device: {self.device}")
        if runtime_config is not None:
            print(f"  Execution mode: {getattr(runtime_config, 'EXECUTION_MODE', 'DESKTOP')}")
        print(f"  Confidence threshold: {self.conf_threshold}")
        print(f"  IoU threshold: {self.iou_threshold}")
    
    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect persons in frame
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            List of detection dictionaries, each containing:
                - bbox: [x1, y1, x2, y2]
                - confidence: float
                - width: int
                - height: int
                - crop: np.ndarray (cropped person image)
        """
        if frame is None or frame.size == 0:
            return []
        
        # Run inference
        with torch.no_grad():
            results = self.model(
                frame,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                device=self.device,
                imgsz=self.img_size,
                verbose=False
            )
        
        # Process results
        detections = []
        result = results[0]
        boxes = result.boxes
        
        for box in boxes:
            cls = int(box.cls[0])
            
            # Filter for person class only
            if cls != self.person_class_id:
                continue
            
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            
            # Ensure valid bounding box
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            
            # Skip invalid boxes
            if x2 <= x1 or y2 <= y1:
                continue
            
            width = x2 - x1
            height = y2 - y1
            
            # Extract crop
            crop = frame[y1:y2, x1:x2].copy()
            
            detection = {
                'bbox': [x1, y1, x2, y2],
                'confidence': conf,
                'width': width,
                'height': height,
                'crop': crop
            }
            
            detections.append(detection)

        detections = self._apply_nms(detections, self.iou_threshold)
        
        return detections
    
    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Dict]]:
        """
        Detect persons in multiple frames (batch processing)
        
        Args:
            frames: List of input frames
            
        Returns:
            List of detection lists (one per frame)
        """
        if not frames:
            return []
        
        # Run batch inference
        with torch.no_grad():
            results = self.model(
                frames,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                device=self.device,
                imgsz=self.img_size,
                verbose=False
            )
        
        # Process each result
        all_detections = []
        for frame, result in zip(frames, results):
            detections = []
            boxes = result.boxes
            
            for box in boxes:
                cls = int(box.cls[0])
                
                # Filter for person class only
                if cls != self.person_class_id:
                    continue
                
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                
                # Ensure valid bounding box
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                
                # Skip invalid boxes
                if x2 <= x1 or y2 <= y1:
                    continue
                
                width = x2 - x1
                height = y2 - y1
                
                # Extract crop
                crop = frame[y1:y2, x1:x2].copy()
                
                detection = {
                    'bbox': [x1, y1, x2, y2],
                    'confidence': conf,
                    'width': width,
                    'height': height,
                    'crop': crop
                }
                
                detections.append(detection)
            
            detections = self._apply_nms(detections, self.iou_threshold)
            all_detections.append(detections)
        
        return all_detections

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
    
    def set_confidence_threshold(self, threshold: float):
        """Update confidence threshold"""
        self.conf_threshold = threshold
    
    def set_iou_threshold(self, threshold: float):
        """Update IoU threshold"""
        self.iou_threshold = threshold
    
    def get_model_info(self) -> Dict:
        """Get model information"""
        return {
            'model_variant': self.model_variant,
            'device': self.device,
            'conf_threshold': self.conf_threshold,
            'iou_threshold': self.iou_threshold,
            'img_size': self.img_size,
            'person_class_id': self.person_class_id
        }
