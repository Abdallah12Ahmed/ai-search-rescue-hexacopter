"""
Global execution mode configuration.

Defaults preserve current desktop behavior. Jetson-specific settings are opt-in
and not wired into runtime yet.
"""

# Execution mode selector (opt-in). Defaults to DESKTOP to preserve behavior.
# Allowed values: "DESKTOP" | "JETSON"
EXECUTION_MODE = "DESKTOP"


# Global visualization toggle (opt-in). Desktop keeps current behavior.
VISUALIZE = True
SHOW_ONLY_PERSON = True
PERSON_CLASS_ID = 0

# Model profiles driven by EXECUTION_MODE.
MODEL_PROFILES = {
    "DESKTOP": {
        "DETECTION_MODEL": "models/yolov8x.pt",
        "POSE_MODEL": "models/yolov8x-pose.pt",
        "IMGSZ": 640,
        "POSE_EVERY_N": 1,
    },
    "JETSON": {
        "DETECTION_MODEL": "models/yolov8n.pt",
        "POSE_MODEL": "models/yolov8n-pose.pt",
        "IMGSZ": 640,
        "POSE_EVERY_N": 3,
    },
}

# Jetson-specific parameters (opt-in, disabled by default).
# These mirror existing defaults to ensure no behavior changes until used.
JETSON_VISUALIZE = True

# Jetson debug flags (opt-in, disabled by default).
# DEBUG_LOGGING = False
# DEBUG_VISUALIZE = False
# DEBUG_SAVE_FRAMES = False
# DEBUG_SAVE_EVERY_N = 30

# Jetson mode tempreraly override (opt-in, disabled by default).
DEBUG_LOGGING = True
DEBUG_SAVE_FRAMES = True
DEBUG_VISUALIZE = False
DEBUG_SAVE_EVERY_N = 1

# Alert system (opt-in, disabled by default).
ENABLE_ALERTS = False
ALERT_COOLDOWN_SEC = 30
ALERT_MIN_CONSECUTIVE_FRAMES = 5
ALERT_TYPE = "LOG"  # options: LOG, FILE, BUZZER, MQTT (future-safe)
