# LEGACY FILE - NOT USED IN CURRENT PIPELINE
# Kept as a minimal reference for earlier pose experiments.

def main() -> None:
    from ultralytics import YOLO

    model = YOLO("yolov8x-pose.pt")
    model.predict(
        source="F:/images/test_video3.mp4",
        show=True,
        device=0,
    )


if __name__ == "__main__":
    main()
