# AI Drone Rescue - Person Detection and Assistance Cues

## Project Overview
This project targets drone-based search and rescue. It provides two inference paths:

- A laptop pipeline that runs YOLOv8x person detection and a needs-help classifier.
- An inference pipeline that runs detection, tracking, pose estimation, and rule-based assistance cues (hands-up, wave, fallen).

The training workflow is focused on YOLOv8x using the VisDrone dataset, with utilities to prepare and validate the dataset.

## Project Structure
```
AI_Drone_SW/
  src/
    common/                 Core detection, tracking, pose, and decision stages
    inference/              Image/video/webcam detection scripts
    laptop/                 Laptop runtime pipeline (detector + classifier)
    jetson/                 Jetson Nano runtime and TensorRT export
    training/               YOLOv8x training and dataset validation
    utils/                  Dataset preparation helpers (VisDrone)
  configs/                  Dataset configs (VisDrone)
  Drawing_Graphs/           Training analysis and reporting scripts
  Bat/                      Windows helper scripts
  models/                   Model weights (empty by default)
  datasets/                 Dataset root (not included)
  results/                  Training outputs and analysis
  config.yaml               Runtime configuration
  train_classifier.py       Needs-help classifier training
  train_yolo_hub.py          Ultralytics HUB training helper
  automate_pipeline.py       Automation wrapper (expects scripts/ directory)
```

## Installation & Setup
### Prerequisites
- Python 3.8+
- CUDA-capable GPU for training (training scripts enforce CUDA)

### Python Dependencies
Install from the repo’s `requirements.txt`:

```
pip install -r requirements.txt
```

Optional (only if you use the related features):
- Jetson/TensorRT: `pycuda`, `tensorrt`
- Improved classifier script: `h5py`
- `utils/fall_support.py`: `mediapipe`

### Models
- `models/yolov8x-pose.pt` is included in this repo and used by the inference pipeline.
- `yolov8x.pt` (detection) is downloaded automatically by Ultralytics if missing.
- The needs-help classifier defaults to `models/needs_help_classifier.pth` and must be trained or replaced.

## How to Run
### Laptop pipeline (detector + needs-help classifier)
```
python src/laptop/run_local.py --source 0
python src/laptop/run_local.py --source path/to/video.mp4
```

### Image detection (detection + tracking + pose + decision)
```
python src/inference/detect_images.py --input path/to/image.jpg
python src/inference/detect_images.py --input path/to/folder --output results/images
```

### Video detection (detection + tracking + pose + decision)
```
python src/inference/detect_videos.py --input path/to/video.mp4
python src/inference/detect_videos.py --input path/to/video.mp4 --output results/output.mp4
```

### Jetson Nano (TensorRT engine)
```
python src/jetson/export_tensorrt.py --model yolov8x.pt --output models/yolov8x.engine
python src/jetson/run_jetson.py --engine models/yolov8x.engine
```

### Training YOLOv8x
```
python src/training/prepare_and_validate.py
python src/training/train_yolov8x.py --validate
```

### Training the needs-help classifier
```
python train_classifier.py --data-dir path/to/classifier_dataset --output models/needs_help_classifier.pth
```

## How to Test (Images, Videos, Webcam)
### Image Testing
Files:
- `src/inference/detect_images.py`
- `Bat/test_my_image.bat`
- `Bat/detect_my_photos.bat`

Examples:
```
python src/inference/detect_images.py --input path/to/image.jpg
python src/inference/detect_images.py --input path/to/folder --output results/images --no-display
```

### Video Testing
Files:
- `src/inference/detect_videos.py`

Examples:
```
python src/inference/detect_videos.py --input path/to/video.mp4
python src/inference/detect_videos.py --input path/to/folder --output results/videos --no-display
```

Note: `Bat/detect_my_videos.bat` now mirrors drag-and-drop behavior like the photo script and uses `src/inference/detect_videos.py`.

### Webcam Testing
Files:
- `src/inference/detect_videos.py` (webcam mode)
- `src/laptop/run_local.py` (full detector + classifier pipeline)

Examples:
```
python src/inference/detect_videos.py --input 0
python src/laptop/run_local.py --source 0
```

## Configuration
- Runtime config: `config.yaml`
- Dataset config: `configs/visdrone.yaml`

## Notes
- `automate_pipeline.py` expects a `scripts/` directory that is not present in this repository.
- `src/inference/pose_estimation.py` is marked as legacy in the file header.
