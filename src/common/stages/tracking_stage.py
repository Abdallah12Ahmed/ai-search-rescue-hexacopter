from typing import Dict, List, Tuple

import numpy as np


class TrackingStage:
    """Lightweight tracker with IoU matching and EMA smoothing."""

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_missed: int = 15,
        ema_alpha: float = 0.6,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.ema_alpha = ema_alpha
        self.next_id = 0
        self.tracks: Dict[int, Dict] = {}

    def run(self, detections: List[Dict]) -> List[Dict]:
        if not detections:
            self._age_tracks(set())
            return detections

        det_bboxes = [det["bbox"] for det in detections]
        track_ids = list(self.tracks.keys())

        matches = []
        unmatched_dets = set(range(len(detections)))
        unmatched_tracks = set(track_ids)

        if track_ids:
            iou_matrix = np.zeros((len(track_ids), len(detections)), dtype=np.float32)
            for i, track_id in enumerate(track_ids):
                track_bbox = self.tracks[track_id]["bbox"]
                for j, det_bbox in enumerate(det_bboxes):
                    iou_matrix[i, j] = self._iou(track_bbox, det_bbox)

            while True:
                i, j = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
                if iou_matrix[i, j] < self.iou_threshold:
                    break
                track_id = track_ids[i]
                matches.append((track_id, j))
                unmatched_tracks.discard(track_id)
                unmatched_dets.discard(j)
                iou_matrix[i, :] = -1
                iou_matrix[:, j] = -1

        for track_id, det_index in matches:
            det = detections[det_index]
            smoothed_bbox = self._smooth_bbox(track_id, det["bbox"])
            self.tracks[track_id]["bbox"] = smoothed_bbox
            self.tracks[track_id]["missed"] = 0
            det["bbox"] = smoothed_bbox
            det["track_id"] = track_id

        for det_index in unmatched_dets:
            det = detections[det_index]
            track_id = self._create_track(det["bbox"])
            det["track_id"] = track_id

        self._age_tracks(unmatched_tracks)
        return detections

    def _create_track(self, bbox: List[int]) -> int:
        track_id = self.next_id
        self.next_id += 1
        self.tracks[track_id] = {"bbox": bbox, "missed": 0}
        return track_id

    def _age_tracks(self, unmatched_tracks: set) -> None:
        for track_id in list(unmatched_tracks):
            track = self.tracks.get(track_id)
            if track is None:
                continue
            track["missed"] += 1
            if track["missed"] > self.max_missed:
                self.tracks.pop(track_id, None)

    def _smooth_bbox(self, track_id: int, new_bbox: List[int]) -> List[int]:
        prev_bbox = self.tracks[track_id]["bbox"]
        alpha = self.ema_alpha
        smoothed = [
            int(alpha * new_bbox[i] + (1 - alpha) * prev_bbox[i]) for i in range(4)
        ]
        return smoothed

    @staticmethod
    def _iou(a: List[int], b: List[int]) -> float:
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])

        inter_w = max(0, x2 - x1)
        inter_h = max(0, y2 - y1)
        inter_area = inter_w * inter_h

        area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
        area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
        union = area_a + area_b - inter_area

        return float(inter_area / union) if union > 0 else 0.0
