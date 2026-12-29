from collections import deque
from typing import Dict, List, Tuple

import cv2
import numpy as np


class DecisionStage:
    """Rule-based gesture detection using pose keypoints."""

    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_WRIST = 9
    RIGHT_WRIST = 10
    LEFT_HIP = 11
    RIGHT_HIP = 12
    NOSE = 0

    def __init__(
        self,
        wave_window: int = 10,
        wave_min_amp: float = 15.0,
        keypoint_conf_thresh: float = 0.3,
    ) -> None:
        self.wave_window = max(3, int(wave_window))
        self.wave_min_amp = float(wave_min_amp)
        self.keypoint_conf_thresh = float(keypoint_conf_thresh)
        # Assistance logic parameters (frame-based windows, no timestamps needed).
        self.hands_up_need_frames = 15
        self.hands_up_window = 20
        self.wave_help_window = 30
        self.wave_need_count = 3
        self.normal_clear_frames = 8
        self.fallen_exit_frames = 6
        self.fallen_need_frames = 6
        self.fallen_ratio_threshold = 1.1
        self.fallen_motion_window = 8
        self.fallen_motion_thresh = 12.0
        self.fallen_area_thresh = 0.12
        self.fallen_height_drop_ratio = 0.25
        self.fallen_height_stable_frames = 4
        self.image_ratio_threshold = 1.4
        self.image_height_ratio = 0.4
        # Pose reliability gating (fallback to bbox-only when pose is unreliable).
        self.pose_min_visible_kpts = 6
        self.pose_min_core_kpts = 2
        # BBox-fallback parameters (lightweight, real-time friendly).
        self.box_ratio_fallen = 0.65  # height / width
        self.box_ratio_drop = 0.25    # drop fraction from previous ratio
        self.box_vertical_drop = 0.20  # normalized by previous height
        self.box_still_frames = 6
        self.box_still_disp_px = 8.0
        self.box_still_ratio_delta = 0.08
        self.box_low_ratio_frames = 6
        self.hands_up_exit_frames = max(3, self.hands_up_need_frames // 2)
        self.wave_exit_count = max(1, self.wave_need_count // 2)
        self.assumed_fps = 30.0
        self.hands_up_need_seconds = max(0.5, self.hands_up_need_frames / self.assumed_fps)
        self.static_need_seconds = 12.0
        self.motion_disp_thresh = self.fallen_motion_thresh
        self.motion_area_thresh = self.fallen_area_thresh
        self.history: Dict[int, Dict[str, object]] = {}
        self.fall_history = {}

    def run(self, frame: np.ndarray, detections: List[Dict], image_mode: bool = False) -> np.ndarray:
        for det in detections:
            track_id = det.get("track_id")
            kpts = det.get("keypoints")
            gesture = "NONE"
            assistance_state = "NORMAL"

            if track_id is not None and kpts is not None:
                gesture, hands_up, wave_now = self._detect_gesture(track_id, kpts, image_mode=image_mode)
                assistance_state = self._detect_assistance_state(
                    track_id,
                    kpts,
                    det["bbox"],
                    hands_up,
                    wave_now,
                    frame.shape,
                    image_mode=image_mode,
                )

            det["gesture"] = gesture
            det["assistance_state"] = assistance_state

            y_offset = 0
            if assistance_state != "NORMAL":
                color = self._assistance_color(assistance_state)
                y_offset = self._draw_label(frame, det, assistance_state, color=color)
            if gesture != "NONE":
                gesture_color = (0, 255, 255) if gesture == "WAVE" else (0, 0, 255)
                self._draw_label(frame, det, gesture, color=gesture_color, y_offset=y_offset)

        return frame

    def _detect_gesture(
        self, track_id: int, kpts: List[Tuple[float, float, float]], image_mode: bool = False
    ) -> Tuple[str, bool, bool]:
        if len(kpts) <= max(self.LEFT_SHOULDER, self.RIGHT_SHOULDER, self.LEFT_WRIST, self.RIGHT_WRIST):
            return "NONE", False, False

        left_shoulder = kpts[self.LEFT_SHOULDER]
        right_shoulder = kpts[self.RIGHT_SHOULDER]
        left_wrist = kpts[self.LEFT_WRIST]
        right_wrist = kpts[self.RIGHT_WRIST]

        hands_up = self._hands_up(
            left_wrist,
            right_wrist,
            left_shoulder,
            right_shoulder,
            conf_thresh=self.keypoint_conf_thresh,
        )

        wave_now = False
        if not image_mode:
            self._update_wave_history(track_id, left_wrist, right_wrist)
            wave_now = self._is_wave(track_id)

        if hands_up:
            return "HANDS_UP", hands_up, wave_now
        if wave_now:
            return "WAVE", hands_up, wave_now

        return "NONE", hands_up, wave_now

    @staticmethod
    def _hands_up(
        left_wrist: Tuple[float, float, float],
        right_wrist: Tuple[float, float, float],
        left_shoulder: Tuple[float, float, float],
        right_shoulder: Tuple[float, float, float],
        conf_thresh: float = 0.3,
    ) -> bool:
        lwx, lwy, lwc = left_wrist
        rwx, rwy, rwc = right_wrist
        lsx, lsy, lsc = left_shoulder
        rsx, rsy, rsc = right_shoulder

        if min(lwc, rwc, lsc, rsc) < conf_thresh:
            return False

        return lwy < lsy and rwy < rsy

    def _update_wave_history(
        self,
        track_id: int,
        left_wrist: Tuple[float, float, float],
        right_wrist: Tuple[float, float, float],
    ) -> None:
        track_state = self._get_track_state(track_id)
        if left_wrist[2] >= self.keypoint_conf_thresh:
            track_state["left"].append(left_wrist[1])
        if right_wrist[2] >= self.keypoint_conf_thresh:
            track_state["right"].append(right_wrist[1])

    def _is_wave(self, track_id: int) -> bool:
        track_hist = self.history.get(track_id)
        if not track_hist:
            return False

        return self._wave_in_series(track_hist["left"]) or self._wave_in_series(track_hist["right"])

    def _wave_in_series(self, series: deque) -> bool:
        if len(series) < 5:
            return False

        ys = np.array(series, dtype=np.float32)
        amp = float(np.max(ys) - np.min(ys))
        if amp < self.wave_min_amp:
            return False

        diffs = np.diff(ys)
        signs = np.sign(diffs)
        sign_changes = np.sum(signs[1:] * signs[:-1] < 0)

        return sign_changes >= 2

    def _detect_assistance_state(
        self,
        track_id: int,
        kpts: List[Tuple[float, float, float]],
        bbox: Tuple[int, int, int, int],
        hands_up: bool,
        wave_now: bool,
        frame_shape: Tuple[int, int, int],
        image_mode: bool = False,
    ) -> str:
        if image_mode:
            if self._instant_fall(kpts, bbox):
                return "FALLEN"
            return "NORMAL"

        track_state = self._get_track_state(track_id)
        wave_event = wave_now and not track_state["prev_wave"]
        track_state["prev_wave"] = wave_now

        track_state["hands_up_hits"].append(1 if hands_up else 0)
        track_state["wave_hits"].append(1 if wave_event else 0)
        if hands_up:
            track_state["hands_up_streak"] += 1
        else:
            track_state["hands_up_streak"] = 0

        hands_up_streak = track_state["hands_up_streak"]
        hands_up_seconds = hands_up_streak / self.assumed_fps

        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        area = max(1.0, float(x2 - x1) * float(y2 - y1))
        prev_center = track_state["last_center"]
        prev_area = track_state["last_area"]
        moving = False
        if prev_center is not None and prev_area is not None:
            disp = float(np.hypot(cx - prev_center[0], cy - prev_center[1]))
            area_change = abs(area - prev_area) / max(1.0, prev_area)
            moving = disp >= self.motion_disp_thresh or area_change >= self.motion_area_thresh
        track_state["last_center"] = (cx, cy)
        track_state["last_area"] = area

        if moving:
            track_state["static_frames"] = 0
        else:
            track_state["static_frames"] += 1
        static_seconds = track_state["static_frames"] / self.assumed_fps

        if self._instant_fall(kpts, bbox):
            track_state["state"] = "FALLEN"
            return "FALLEN"

        if self._fall_event(track_id, kpts, bbox):
            track_state["state"] = "FALL_EVENT"
            return "FALL_EVENT"

        if moving:
            track_state["hands_up_streak"] = 0
            track_state["state"] = "NORMAL"
            return "NORMAL"

        upright = self._is_upright_pose(kpts)

        if hands_up_seconds >= self.hands_up_need_seconds:
            track_state["state"] = "NEED_HELP"
            return "NEED_HELP"

        if static_seconds >= self.static_need_seconds and not upright:
            track_state["state"] = "NEED_HELP"
            return "NEED_HELP"

        track_state["state"] = "NORMAL"
        return "NORMAL"

    def _midpoint(self, a, b):
        return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)

    def _torso_angle(self, kpts):
        import numpy as np

        try:
            ls = kpts[self.LEFT_SHOULDER]
            rs = kpts[self.RIGHT_SHOULDER]
            lh = kpts[self.LEFT_HIP]
            rh = kpts[self.RIGHT_HIP]
        except Exception:
            return 0

        mid_sh = self._midpoint(ls, rs)
        mid_hip = self._midpoint(lh, rh)

        dx = mid_hip[0] - mid_sh[0]
        dy = mid_hip[1] - mid_sh[1]

        if abs(dy) < 1e-3:
            return 90

        angle = np.degrees(np.arctan2(abs(dx), abs(dy)))
        return angle

    def _bbox_ratio(self, bbox):
        x1, y1, x2, y2 = bbox

        w = max(1, x2 - x1)
        h = max(1, y2 - y1)

        return w / h

    def _instant_fall(self, kpts, bbox):

        import numpy as np

        score = 0

        torso_angle = self._torso_angle(kpts)
        bbox_ratio = self._bbox_ratio(bbox)

        if torso_angle > 45:
            score += 1

        if bbox_ratio > 1.2:
            score += 1

        try:
            hip = kpts[11]
            knee = kpts[13]
            ankle = kpts[15]

            v1 = np.array([hip[0] - knee[0], hip[1] - knee[1]])
            v2 = np.array([ankle[0] - knee[0], ankle[1] - knee[1]])

            cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            angle = np.degrees(np.arccos(np.clip(cos, -1, 1)))

            if angle < 120:
                score += 1
        except Exception:
            pass

        return score >= 2

    def _fall_event(self, track_id, kpts, bbox):

        if track_id not in self.fall_history:
            self.fall_history[track_id] = []

        try:
            hip_y = (kpts[11][1] + kpts[12][1]) / 2
        except Exception:
            return False
        ratio = self._bbox_ratio(bbox)

        self.fall_history[track_id].append((hip_y, ratio))

        if len(self.fall_history[track_id]) < 6:
            return False

        start = self.fall_history[track_id][0]
        end = self.fall_history[track_id][-1]

        hip_drop = (end[0] - start[0]) / start[0]

        if hip_drop > 0.25 and end[1] > 1.2:
            return True

        if len(self.fall_history[track_id]) > 10:
            self.fall_history[track_id].pop(0)

        return False

    def _is_fallen_image_only(
        self,
        bbox: Tuple[int, int, int, int],
        image_height: int,
    ) -> bool:
        if image_height <= 0:
            return False
        x1, y1, x2, y2 = bbox
        bbox_w = max(1.0, float(x2 - x1))
        bbox_h = max(1.0, float(y2 - y1))
        ratio_ok = (bbox_w / bbox_h) >= self.image_ratio_threshold
        height_ok = (bbox_h / float(image_height)) <= self.image_height_ratio
        return ratio_ok and height_ok

    def _is_pose_reliable(self, kpts: List[Tuple[float, float, float]]) -> bool:
        if not kpts:
            return False
        visible = [kp for kp in kpts if kp[2] >= self.keypoint_conf_thresh]
        if len(visible) < self.pose_min_visible_kpts:
            return False
        core_indices = (self.LEFT_SHOULDER, self.RIGHT_SHOULDER, self.LEFT_HIP, self.RIGHT_HIP)
        core_visible = sum(
            1
            for idx in core_indices
            if idx < len(kpts) and kpts[idx][2] >= self.keypoint_conf_thresh
        )
        return core_visible >= self.pose_min_core_kpts

    def _update_bbox_state(
        self,
        track_state: Dict[str, object],
        bbox: Tuple[int, int, int, int],
    ) -> Dict[str, float]:
        x1, y1, x2, y2 = bbox
        w = max(1.0, float(x2 - x1))
        h = max(1.0, float(y2 - y1))
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        ratio = h / w

        prev_ratio = track_state.get("last_ratio")
        prev_center = track_state.get("last_center")
        prev_h = track_state.get("last_height")

        ratio_drop = 0.0
        vertical_drop = 0.0
        disp = 0.0
        ratio_delta = 0.0

        if prev_ratio is not None:
            ratio_drop = (float(prev_ratio) - ratio) / max(1e-6, float(prev_ratio))
            ratio_delta = abs(ratio - float(prev_ratio))
        if prev_center is not None and prev_h is not None:
            disp = float(np.hypot(cx - prev_center[0], cy - prev_center[1]))
            vertical_drop = (cy - float(prev_center[1])) / max(1.0, float(prev_h))

        still_disp_thresh = max(self.box_still_disp_px, 0.08 * h)
        still = disp <= still_disp_thresh and ratio_delta <= self.box_still_ratio_delta

        if still:
            track_state["still_frames"] += 1
        else:
            track_state["still_frames"] = 0

        if ratio <= self.box_ratio_fallen:
            track_state["low_ratio_frames"] += 1
        else:
            track_state["low_ratio_frames"] = 0

        track_state["last_ratio"] = ratio
        track_state["last_center"] = (cx, cy)
        track_state["last_height"] = h

        return {
            "ratio": ratio,
            "ratio_drop": ratio_drop,
            "vertical_drop": vertical_drop,
            "still": 1.0 if still else 0.0,
        }

    def _is_fallen_box(
        self,
        track_state: Dict[str, object],
        bbox: Tuple[int, int, int, int],
        image_height: int,
    ) -> bool:
        signals = self._update_bbox_state(track_state, bbox)
        ratio = signals["ratio"]
        ratio_drop = signals["ratio_drop"]
        vertical_drop = signals["vertical_drop"]

        ratio_ok = ratio <= self.box_ratio_fallen
        ratio_drop_ok = ratio_drop >= self.box_ratio_drop
        vertical_drop_ok = vertical_drop >= self.box_vertical_drop
        still_ok = track_state["still_frames"] >= self.box_still_frames
        low_ratio_ok = track_state["low_ratio_frames"] >= self.box_low_ratio_frames

        # Primary: posture change + stillness
        if ratio_ok and (ratio_drop_ok or vertical_drop_ok) and still_ok:
            return True
        # Secondary: already-lying posture + sustained stillness
        return ratio_ok and low_ratio_ok and still_ok

    def _is_fallen_pose(
        self,
        kpts: List[Tuple[float, float, float]],
        bbox: Tuple[int, int, int, int],
        image_mode: bool = False,
    ) -> bool:
        x1, y1, x2, y2 = bbox
        bbox_h = max(1.0, float(y2 - y1))

        def _valid(idx: int) -> bool:
            return idx < len(kpts) and kpts[idx][2] >= self.keypoint_conf_thresh

        # Criterion A: proximity to ground (avg shoulders+hips close to bottom of bbox)
        joint_ys = []
        for idx in (self.LEFT_SHOULDER, self.RIGHT_SHOULDER, self.LEFT_HIP, self.RIGHT_HIP):
            if _valid(idx):
                joint_ys.append(kpts[idx][1])
        avg_joint_y = float(np.mean(joint_ys)) if joint_ys else None
        criterion_a = avg_joint_y is not None and avg_joint_y > (y2 - 0.25 * bbox_h)

        # Criterion B: non-upright torso (spine angle from vertical)
        def _midpoint(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float]:
            return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)

        criterion_b = False
        if _valid(self.LEFT_SHOULDER) and _valid(self.RIGHT_SHOULDER) and _valid(self.LEFT_HIP) and _valid(self.RIGHT_HIP):
            mid_shoulder = _midpoint(kpts[self.LEFT_SHOULDER], kpts[self.RIGHT_SHOULDER])
            mid_hip = _midpoint(kpts[self.LEFT_HIP], kpts[self.RIGHT_HIP])
            dx = mid_hip[0] - mid_shoulder[0]
            dy = mid_hip[1] - mid_shoulder[1]
            if abs(dy) > 1e-3:
                angle_deg = float(np.degrees(np.arctan2(abs(dx), abs(dy))))
                criterion_b = angle_deg > 35.0

        # Criterion C: abnormal pose (bent knees or torso nearly horizontal)
        def _knee_angle(hip, knee, ankle) -> float:
            v1 = np.array([hip[0] - knee[0], hip[1] - knee[1]], dtype=np.float32)
            v2 = np.array([ankle[0] - knee[0], ankle[1] - knee[1]], dtype=np.float32)
            n1 = np.linalg.norm(v1)
            n2 = np.linalg.norm(v2)
            if n1 < 1e-3 or n2 < 1e-3:
                return 180.0
            cosang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            return float(np.degrees(np.arccos(cosang)))

        criterion_c = False
        if _valid(11) and _valid(13) and _valid(15):
            criterion_c = _knee_angle(kpts[11], kpts[13], kpts[15]) < 120.0
        if not criterion_c and _valid(12) and _valid(14) and _valid(16):
            criterion_c = _knee_angle(kpts[12], kpts[14], kpts[16]) < 120.0
        if not criterion_c and _valid(self.LEFT_SHOULDER) and _valid(self.RIGHT_SHOULDER) and _valid(self.LEFT_HIP) and _valid(self.RIGHT_HIP):
            mid_shoulder = _midpoint(kpts[self.LEFT_SHOULDER], kpts[self.RIGHT_SHOULDER])
            mid_hip = _midpoint(kpts[self.LEFT_HIP], kpts[self.RIGHT_HIP])
            torso_span = abs(mid_hip[1] - mid_shoulder[1])
            criterion_c = torso_span <= (0.2 * bbox_h)

        # Image mode is less reliable per-frame, so use 2-of-3 voting; video stays strict.
        if image_mode:
            return sum((criterion_a, criterion_b, criterion_c)) >= 2
        return criterion_a and criterion_b and criterion_c

    def _is_upright_pose(self, kpts: List[Tuple[float, float, float]]) -> bool:
        if (
            len(kpts) <= max(self.LEFT_SHOULDER, self.RIGHT_SHOULDER, self.LEFT_HIP, self.RIGHT_HIP)
            or kpts[self.LEFT_SHOULDER][2] < self.keypoint_conf_thresh
            or kpts[self.RIGHT_SHOULDER][2] < self.keypoint_conf_thresh
            or kpts[self.LEFT_HIP][2] < self.keypoint_conf_thresh
            or kpts[self.RIGHT_HIP][2] < self.keypoint_conf_thresh
        ):
            return True

        mid_shoulder = (
            (kpts[self.LEFT_SHOULDER][0] + kpts[self.RIGHT_SHOULDER][0]) / 2.0,
            (kpts[self.LEFT_SHOULDER][1] + kpts[self.RIGHT_SHOULDER][1]) / 2.0,
        )
        mid_hip = (
            (kpts[self.LEFT_HIP][0] + kpts[self.RIGHT_HIP][0]) / 2.0,
            (kpts[self.LEFT_HIP][1] + kpts[self.RIGHT_HIP][1]) / 2.0,
        )
        dx = mid_hip[0] - mid_shoulder[0]
        dy = mid_hip[1] - mid_shoulder[1]
        if abs(dy) < 1e-3:
            return False
        angle_deg = float(np.degrees(np.arctan2(abs(dx), abs(dy))))
        return angle_deg <= 35.0

    def _is_possible_help_image_pose(
        self,
        kpts: List[Tuple[float, float, float]],
        bbox: Tuple[int, int, int, int],
    ) -> bool:
        x1, y1, x2, y2 = bbox
        bbox_h = max(1.0, float(y2 - y1))

        def _valid(idx: int) -> bool:
            return idx < len(kpts) and kpts[idx][2] >= self.keypoint_conf_thresh

        # Relaxed cue A: torso noticeably tilted (but not necessarily fallen).
        torso_tilt = False
        if _valid(self.LEFT_SHOULDER) and _valid(self.RIGHT_SHOULDER) and _valid(self.LEFT_HIP) and _valid(self.RIGHT_HIP):
            mid_shoulder = (
                (kpts[self.LEFT_SHOULDER][0] + kpts[self.RIGHT_SHOULDER][0]) / 2.0,
                (kpts[self.LEFT_SHOULDER][1] + kpts[self.RIGHT_SHOULDER][1]) / 2.0,
            )
            mid_hip = (
                (kpts[self.LEFT_HIP][0] + kpts[self.RIGHT_HIP][0]) / 2.0,
                (kpts[self.LEFT_HIP][1] + kpts[self.RIGHT_HIP][1]) / 2.0,
            )
            dx = mid_hip[0] - mid_shoulder[0]
            dy = mid_hip[1] - mid_shoulder[1]
            if abs(dy) > 1e-3:
                angle_deg = float(np.degrees(np.arctan2(abs(dx), abs(dy))))
                torso_tilt = angle_deg >= 25.0

        # Relaxed cue B: hips low in the box (crouched/seated).
        hip_ys = []
        for idx in (self.LEFT_HIP, self.RIGHT_HIP):
            if _valid(idx):
                hip_ys.append(kpts[idx][1])
        hips_low = False
        if hip_ys:
            avg_hip_y = float(np.mean(hip_ys))
            hips_low = avg_hip_y > (y2 - 0.45 * bbox_h)

        # Relaxed cue C: bent knee (crouched/seated), looser threshold than fallen.
        def _knee_angle(hip, knee, ankle) -> float:
            v1 = np.array([hip[0] - knee[0], hip[1] - knee[1]], dtype=np.float32)
            v2 = np.array([ankle[0] - knee[0], ankle[1] - knee[1]], dtype=np.float32)
            n1 = np.linalg.norm(v1)
            n2 = np.linalg.norm(v2)
            if n1 < 1e-3 or n2 < 1e-3:
                return 180.0
            cosang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            return float(np.degrees(np.arccos(cosang)))

        bent_knee = False
        if _valid(11) and _valid(13) and _valid(15):
            bent_knee = _knee_angle(kpts[11], kpts[13], kpts[15]) < 140.0
        if not bent_knee and _valid(12) and _valid(14) and _valid(16):
            bent_knee = _knee_angle(kpts[12], kpts[14], kpts[16]) < 140.0

        return sum((torso_tilt, hips_low, bent_knee)) >= 2

    def _is_fallen(
        self,
        track_state: Dict[str, object],
        bbox: Tuple[int, int, int, int],
        image_height: int,
    ) -> bool:
        x1, y1, x2, y2 = bbox
        bbox_w = max(1.0, float(x2 - x1))
        bbox_h = max(1.0, float(y2 - y1))
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        area = bbox_w * bbox_h

        history_len = len(track_state["centers"])

        track_state["centers"].append((cx, cy))
        track_state["areas"].append(area)
        track_state["heights"].append(bbox_h)

        if history_len < 2:
            # Image mode fallback: with a single frame there is no motion history,
            # so use geometry-only cues for fallen detection.
            if image_height <= 0:
                return False
            ratio_ok = (bbox_w / bbox_h) >= self.image_ratio_threshold
            height_ok = (bbox_h / float(image_height)) <= self.image_height_ratio
            return ratio_ok and height_ok

        # Motion-based logic is required because pose can be missing/invalid
        # when a person is lying on the ground or heavily occluded.
        static_person = False
        if len(track_state["centers"]) >= self.fallen_motion_window:
            start_cx, start_cy = track_state["centers"][0]
            end_cx, end_cy = track_state["centers"][-1]
            disp = float(np.hypot(end_cx - start_cx, end_cy - start_cy))

            start_area = track_state["areas"][0]
            end_area = track_state["areas"][-1]
            area_change = abs(end_area - start_area) / max(1.0, start_area)

            static_person = disp < self.fallen_motion_thresh and area_change < self.fallen_area_thresh

        lying_geometry = (bbox_w / bbox_h) >= self.fallen_ratio_threshold

        height_drop = False
        heights = track_state["heights"]
        if len(heights) >= self.fallen_motion_window:
            recent = list(heights)[:-1]
            recent_avg = float(np.mean(recent)) if recent else bbox_h
            drop_ratio = (recent_avg - bbox_h) / max(1.0, recent_avg)
            if drop_ratio >= self.fallen_height_drop_ratio:
                track_state["height_drop_stable"] = 0
                height_drop = True
        if track_state["height_drop_stable"] >= 0:
            if len(heights) >= self.fallen_height_stable_frames:
                stable_slice = list(heights)[-self.fallen_height_stable_frames :]
                stable_span = max(stable_slice) - min(stable_slice)
                if stable_span <= (0.08 * bbox_h):
                    track_state["height_drop_stable"] += 1
                else:
                    track_state["height_drop_stable"] = -1
            height_drop = height_drop or (
                track_state["height_drop_stable"] >= self.fallen_height_stable_frames
            )

        # Condition A: static + lying geometry
        # Condition C: height drop followed by stability
        return (static_person and lying_geometry) or height_drop

    def _get_track_state(self, track_id: int) -> Dict[str, object]:
        if track_id not in self.history:
            self.history[track_id] = {
                "left": deque(maxlen=self.wave_window),
                "right": deque(maxlen=self.wave_window),
                "hands_up_hits": deque(maxlen=self.hands_up_window),
                "wave_hits": deque(maxlen=self.wave_help_window),
                "centers": deque(maxlen=self.fallen_motion_window),
                "areas": deque(maxlen=self.fallen_motion_window),
                "heights": deque(maxlen=self.fallen_motion_window),
                "hands_up_streak": 0,
                "prev_wave": False,
                "fallen_streak": 0,
                "height_drop_stable": -1,
                "state": "NORMAL",
                "normal_clear": 0,
                "fallen_clear": 0,
                "static_frames": 0,
                "last_center": None,
                "last_area": None,
                "last_ratio": None,
                "last_height": None,
                "still_frames": 0,
                "low_ratio_frames": 0,
            }
        return self.history[track_id]

    @staticmethod
    def _assistance_color(state: str) -> Tuple[int, int, int]:
        if state == "NEED_HELP":
            return (0, 0, 255)
        if state == "POSSIBLE_HELP":
            return (0, 255, 255)
        return (255, 0, 255)

    @staticmethod
    def _draw_label(
        frame: np.ndarray,
        det: Dict,
        label: str,
        color: Tuple[int, int, int],
        y_offset: int = 0,
    ) -> int:
        x1, y1, x2, _ = det["bbox"]
        if label == "NONE":
            return 0

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2

        (text_width, text_height), _ = cv2.getTextSize(
            label, font, font_scale, thickness
        )
        top = max(0, y1 - text_height - 10 - y_offset)
        cv2.rectangle(frame, (x1, top), (x1 + text_width, y1 - y_offset), color, -1)
        cv2.putText(
            frame,
            label,
            (x1, y1 - 5 - y_offset),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
        )
        return text_height + 8
