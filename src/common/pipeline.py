"""
Main Pipeline Module
Integrates detection, classification, and tracking
"""

import cv2
import numpy as np
import json
import time
from datetime import datetime
from typing import List, Dict, Optional
from pathlib import Path

from src.common.detector import PersonDetector
from src.common.classifier import NeedsHelpClassifier
from src.common.tracker import CentroidTracker
from src.common.stages import DetectionStage, TrackingStage, PoseStage, DecisionStage
from src.common.alert import AlertManager, AlertConfig

try:
    import config as runtime_config
except Exception:
    runtime_config = None

class DroneRescuePipeline:
    """Main pipeline for drone rescue AI module"""
    
    def __init__(self,
                 detector: PersonDetector,
                 classifier: NeedsHelpClassifier,
                 use_tracking: bool = True,
                 display: bool = True,
                 save_frames: bool = False,
                 save_path: str = "results/frames",
                 json_output: bool = True,
                 json_path: str = "results/detections.json",
                 bbox_color: tuple = (0, 255, 0),
                 bbox_needs_help_color: tuple = (0, 0, 255),
                 bbox_thickness: int = 2):
        """
        Initialize rescue pipeline
        
        Args:
            detector: PersonDetector instance
            classifier: NeedsHelpClassifier instance
            use_tracking: Enable object tracking
            display: Display annotated frames
            save_frames: Save annotated frames to disk
            save_path: Path to save frames
            json_output: Output JSON detections
            json_path: Path to JSON output file
            bbox_color: Color for normal detections (B, G, R)
            bbox_needs_help_color: Color for needs-help detections (B, G, R)
            bbox_thickness: Bounding box line thickness
        """
        self.detector = detector
        self.classifier = classifier
        self.use_tracking = use_tracking
        self.display = display
        self.save_frames = save_frames
        self.save_path = save_path
        self.json_output = json_output
        self.json_path = json_path
        self.bbox_color = bbox_color
        self.bbox_needs_help_color = bbox_needs_help_color
        self.bbox_thickness = bbox_thickness
        
        # Initialize tracker
        self.tracker = CentroidTracker(max_disappeared=30) if use_tracking else None
        
        # Setup output directories
        if self.save_frames:
            Path(self.save_path).mkdir(parents=True, exist_ok=True)
        
        if self.json_output:
            Path(self.json_path).parent.mkdir(parents=True, exist_ok=True)
            # Initialize JSON file
            with open(self.json_path, 'w') as f:
                json.dump([], f)
        
        # Statistics
        self.frame_count = 0
        self.total_detections = 0
        self.total_needs_help = 0
        self.fps_history = []
        
    def process_frame(self, frame: np.ndarray) -> tuple:
        """
        Process a single frame
        
        Args:
            frame: Input frame (BGR)
            
        Returns:
            Tuple of (annotated_frame, detections_list)
        """
        start_time = time.time()
        
        # Step 1: Detect persons
        detections = self.detector.detect(frame)
        
        # Step 2: Track objects (if enabled)
        if self.use_tracking and self.tracker is not None and len(detections) > 0:
            tracked_objects = self.tracker.update(detections)
        else:
            # Assign simple sequential IDs
            tracked_objects = {i: det for i, det in enumerate(detections)}
        
        # Step 3: Classify each detection
        results = []
        annotated_frame = frame.copy()
        
        for person_id, detection in tracked_objects.items():
            # Classify
            classification = self.classifier.classify(detection, person_id)
            
            # Combine detection and classification
            result = {
                'id': person_id,
                'bbox': detection['bbox'],
                'confidence': detection['confidence'],
                'needs_help_prob': classification['needs_help_prob'],
                'needs_help_label': classification['needs_help_label'],
                'timestamp': datetime.now().isoformat(),
                'frame_id': self.frame_count
            }
            
            # Add debug info if available
            if 'debug_info' in classification:
                result['debug_info'] = classification['debug_info']
            
            results.append(result)
            
            # Update statistics
            self.total_detections += 1
            if classification['needs_help_label']:
                self.total_needs_help += 1
            
            # Draw on frame
            annotated_frame = self._draw_detection(
                annotated_frame, 
                detection, 
                person_id, 
                classification
            )
        
        # Calculate FPS
        elapsed = time.time() - start_time
        fps = 1.0 / elapsed if elapsed > 0 else 0
        self.fps_history.append(fps)
        
        # Draw FPS and stats
        annotated_frame = self._draw_stats(annotated_frame, fps, len(results))
        
        # Save frame if needed
        if self.save_frames:
            frame_path = Path(self.save_path) / f"frame_{self.frame_count:06d}.jpg"
            cv2.imwrite(str(frame_path), annotated_frame)
        
        # Save JSON if needed
        if self.json_output and len(results) > 0:
            self._save_json(results)
        
        self.frame_count += 1
        
        return annotated_frame, results
    
    def _draw_detection(self, 
                       frame: np.ndarray, 
                       detection: Dict, 
                       person_id: int,
                       classification: Dict) -> np.ndarray:
        """Draw bounding box and labels on frame"""
        x1, y1, x2, y2 = detection['bbox']
        conf = detection['confidence']
        needs_help = classification['needs_help_label']
        prob = classification['needs_help_prob']
        
        # Choose color
        color = self.bbox_needs_help_color if needs_help else self.bbox_color
        
        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.bbox_thickness)
        
        # Prepare label
        label = f"ID:{person_id} Conf:{conf:.2f}"
        status = "NEEDS HELP" if needs_help else "OK"
        status_label = f"{status} ({prob:.2f})"
        
        # Draw labels with background
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        
        # Label 1: ID and confidence
        (w1, h1), _ = cv2.getTextSize(label, font, font_scale, thickness)
        cv2.rectangle(frame, (x1, y1 - h1 - 10), (x1 + w1, y1), color, -1)
        cv2.putText(frame, label, (x1, y1 - 5), font, font_scale, (255, 255, 255), thickness)
        
        # Label 2: Status
        (w2, h2), _ = cv2.getTextSize(status_label, font, font_scale, thickness)
        cv2.rectangle(frame, (x1, y2), (x1 + w2, y2 + h2 + 10), color, -1)
        cv2.putText(frame, status_label, (x1, y2 + h2 + 5), font, font_scale, (255, 255, 255), thickness)
        
        return frame
    
    def _draw_stats(self, frame: np.ndarray, fps: float, num_detections: int) -> np.ndarray:
        """Draw statistics on frame"""
        if runtime_config is not None:
            if getattr(runtime_config, "EXECUTION_MODE", "DESKTOP") == "JETSON":
                return frame
            if not bool(getattr(runtime_config, "VISUALIZE", True)):
                return frame
        h, w = frame.shape[:2]
        
        # Prepare stats text
        stats = [
            f"FPS: {fps:.1f}",
            f"Frame: {self.frame_count}",
            f"Detected: {num_detections}",
            f"Needs Help: {self.total_needs_help}"
        ]
        
        # Draw background
        bg_height = len(stats) * 25 + 10
        cv2.rectangle(frame, (10, 10), (250, bg_height), (0, 0, 0), -1)
        
        # Draw text
        font = cv2.FONT_HERSHEY_SIMPLEX
        for i, stat in enumerate(stats):
            y = 30 + i * 25
            cv2.putText(frame, stat, (20, y), font, 0.6, (0, 255, 0), 2)
        
        return frame
    
    def _save_json(self, results: List[Dict]):
        """Append results to JSON file"""
        try:
            # Read existing data
            with open(self.json_path, 'r') as f:
                data = json.load(f)
            
            # Append new results
            data.extend(results)
            
            # Write back
            with open(self.json_path, 'w') as f:
                json.dump(data, f, indent=2, default=self._json_serializer)
        except Exception as e:
            print(f"Error saving JSON: {e}")
    
    def _json_serializer(self, obj):
        """Custom JSON serializer for numpy types"""
        import numpy as np
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
    
    def get_statistics(self) -> Dict:
        """Get pipeline statistics"""
        avg_fps = np.mean(self.fps_history) if self.fps_history else 0
        
        return {
            'total_frames': self.frame_count,
            'total_detections': self.total_detections,
            'total_needs_help': self.total_needs_help,
            'average_fps': avg_fps,
            'needs_help_ratio': self.total_needs_help / max(1, self.total_detections)
        }
    
    def reset_statistics(self):
        """Reset statistics counters"""
        self.frame_count = 0
        self.total_detections = 0
        self.total_needs_help = 0
        self.fps_history = []


class Pipeline:
    """Explicit detection -> pose (-> decision) pipeline for inference."""

    def __init__(
        self,
        detection_model_path: str = "",
        pose_model_path: str = "",
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = "cuda:0",
        person_only: bool = True,
        include_decision: bool = True,
        pose_every_n: int = 1,
        realtime: bool = False,
        jetson: bool = False,
        log_every_n: int = 30,
    ) -> None:
        self.realtime = realtime
        self.jetson = jetson
        self.log_every_n = max(1, int(log_every_n))
        self.frame_index = 0
        self.execution_mode = "DESKTOP"
        self.debug_logging = False
        self.debug_visualize = False
        self.debug_save_frames = False
        self.debug_save_every_n = 30
        self.alert_manager = None
        # runtime_config is consumed in stages/utilities; no pipeline overrides needed.
        if runtime_config is not None:
            self.execution_mode = getattr(runtime_config, "EXECUTION_MODE", "DESKTOP")
            print(f"[Pipeline] mode={self.execution_mode}")
            if self.execution_mode == "JETSON":
                self.debug_logging = bool(getattr(runtime_config, "DEBUG_LOGGING", False))
                self.debug_visualize = bool(getattr(runtime_config, "DEBUG_VISUALIZE", False))
                self.debug_save_frames = bool(getattr(runtime_config, "DEBUG_SAVE_FRAMES", False))
                self.debug_save_every_n = max(
                    1, int(getattr(runtime_config, "DEBUG_SAVE_EVERY_N", 30))
                )
                if self.debug_logging:
                    print(f"[DEBUG] frame_save_every_n={self.debug_save_every_n}")
            enable_alerts = bool(getattr(runtime_config, "ENABLE_ALERTS", False))
            if enable_alerts:
                self.alert_manager = AlertManager(
                    AlertConfig(
                        enabled=True,
                        cooldown_sec=int(getattr(runtime_config, "ALERT_COOLDOWN_SEC", 30)),
                        min_consecutive_frames=int(
                            getattr(runtime_config, "ALERT_MIN_CONSECUTIVE_FRAMES", 5)
                        ),
                        alert_type=str(getattr(runtime_config, "ALERT_TYPE", "LOG")).upper(),
                        debug_logging=bool(getattr(runtime_config, "DEBUG_LOGGING", False)),
                    )
                )

        use_fp16 = bool(self.jetson and device.startswith("cuda"))

        self.detection_stage = DetectionStage(
            model_path=detection_model_path,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            device=device,
            person_only=person_only,
            use_fp16=use_fp16,
        )
        self.tracking_stage = TrackingStage()
        self.pose_stage = PoseStage(
            model_path=pose_model_path,
            device=device,
            use_fp16=use_fp16,
            pose_every_n=pose_every_n,
        )
        self.decision_stage = DecisionStage() if include_decision else None
        self.last_detections = []
        self.last_timings = {}

    def process_frame(self, frame: np.ndarray, image_mode: bool = False) -> np.ndarray:
        start_total = time.perf_counter()

        start = time.perf_counter()
        annotated_frame, detections = self.detection_stage.run(frame)
        self.last_timings["detection_ms"] = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        # Tracking stabilizes person IDs, which keeps pose/gesture signals consistent across frames.
        detections = self.tracking_stage.run(detections)
        self.last_timings["tracking_ms"] = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        # Pose runs after detection to focus compute on person crops instead of the full frame.
        annotated_frame = self.pose_stage.run(annotated_frame, detections, self.frame_index)
        self.last_timings["pose_ms"] = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        if self.decision_stage is not None:
            annotated_frame = self.decision_stage.run(
                annotated_frame,
                detections,
                image_mode=image_mode,
            )
        self.last_timings["decision_ms"] = (time.perf_counter() - start) * 1000.0

        if self.alert_manager is not None:
            fall_detected = any(
                det.get("assistance_state") == "FALLEN" for det in detections
            )
            self.alert_manager.update(fall_detected, self.frame_index)

        self.last_timings["total_ms"] = (time.perf_counter() - start_total) * 1000.0
        self.last_detections = detections

        if self.execution_mode == "JETSON":
            if self.debug_logging:
                pose_ran = getattr(self.pose_stage, "last_pose_ran", False)
                fallen_count = sum(
                    1
                    for det in detections
                    if det.get("assistance_state") == "FALLEN"
                )
                print(
                    f"[DEBUG] frame={self.frame_index} "
                    f"detections={len(detections)} "
                    f"pose_ran={pose_ran} "
                    f"fallen={fallen_count}"
                )

            if self.debug_visualize:
                cv2.imshow("Jetson Debug", annotated_frame)
                cv2.waitKey(1)

            if self.debug_save_frames and self.frame_index % self.debug_save_every_n == 0:
                debug_dir = Path("debug")
                debug_dir.mkdir(parents=True, exist_ok=True)
                frame_path = debug_dir / f"frame_{self.frame_index:06d}.jpg"
                cv2.imwrite(str(frame_path), annotated_frame)
                if self.debug_logging:
                    print(f"[DEBUG] Saved frame {self.frame_index}")

        self._maybe_log()
        self.frame_index += 1
        return annotated_frame

    def _maybe_log(self) -> None:
        if not self.realtime:
            return
        if self.frame_index % self.log_every_n != 0:
            return

        total_ms = self.last_timings.get("total_ms", 0.0)
        fps = 1000.0 / total_ms if total_ms > 0 else 0.0
        print(
            f"[Pipeline] fps={fps:.1f} "
            f"d={self.last_timings.get('detection_ms', 0.0):.1f}ms "
            f"t={self.last_timings.get('tracking_ms', 0.0):.1f}ms "
            f"p={self.last_timings.get('pose_ms', 0.0):.1f}ms "
            f"g={self.last_timings.get('decision_ms', 0.0):.1f}ms"
        )
