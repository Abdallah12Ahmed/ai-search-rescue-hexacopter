<div align="center">

<br/>

# AI-Enabled Search & Rescue Hexacopter

### Aerial Person Detection, Pose Estimation & Real-Time Assistance Cues

*A **Senior Graduation Project** built collaboratively by a team of Computer & Control Engineering students — combining **YOLOv8x** aerial person detection, **YOLOv8x-Pose** distress-cue recognition, a custom **Needs-Help Classifier**, and **Jetson Nano / TensorRT** edge deployment for rapid disaster response.*

<br/>

<!-- Dark-Glass Tech Stack Dock -->
<p>
  <img src="https://img.shields.io/badge/Python-3.8+-161B22?style=for-the-badge&logo=python&logoColor=3776AB&labelColor=0D1117" alt="Python" />
  <img src="https://img.shields.io/badge/YOLOv8x_%26_Pose-Ultralytics-161B22?style=for-the-badge&logo=pytorch&logoColor=EE4C2C&labelColor=0D1117" alt="YOLOv8x" />
  <img src="https://img.shields.io/badge/OpenCV-Computer_Vision-161B22?style=for-the-badge&logo=opencv&logoColor=5C3EE8&labelColor=0D1117" alt="OpenCV" />
  <img src="https://img.shields.io/badge/Jetson_Nano-TensorRT-161B22?style=for-the-badge&logo=nvidia&logoColor=76B900&labelColor=0D1117" alt="NVIDIA Jetson TensorRT" />
  <img src="https://img.shields.io/badge/Dataset-VisDrone-161B22?style=for-the-badge&logo=databricks&logoColor=38BDF8&labelColor=0D1117" alt="VisDrone" />
  <img src="https://img.shields.io/badge/IEEE_IC--ESI'2026-Top_10_Overall-161B22?style=for-the-badge&logo=ieee&logoColor=10B981&labelColor=0D1117" alt="IEEE Top 10" />
</p>

<!-- Live Flight Demo CTA -->
<p>
  <a href="https://drive.google.com/file/d/1q-Ladc2O2k-XRfYsdzU7XPWFVJsPUhu_/view?usp=sharing" target="_blank">
    <img src="https://img.shields.io/badge/%E2%96%B6_Watch_Live_Flight_%26_Detection_Demo-Google_Drive-10B981?style=for-the-badge&logo=googledrive&logoColor=FFFFFF&labelColor=0D1117" alt="Watch Live Flight Demo" />
  </a>
</p>

<!-- Quick Jump Navigation -->
<p>
  <a href="#at-a-glance">At a Glance</a> &nbsp;•&nbsp;
  <a href="#inference-architecture">Architecture</a> &nbsp;•&nbsp;
  <a href="#core-capabilities">Capabilities</a> &nbsp;•&nbsp;
  <a href="#project-structure">Structure</a> &nbsp;•&nbsp;
  <a href="#installation-usage">Usage &amp; Training</a> &nbsp;•&nbsp;
  <a href="#graduation-project-team">Graduation Project &amp; Team</a>
</p>

<br/>

> **Academic & Collaborative Context:** Developed as a **B.Sc. Senior Graduation Project** by a multidisciplinary team of engineering students at the *Higher Institute of Engineering, El-Shorouk Academy* (Class of 2026).

</div>

<br/>

---

<a id="at-a-glance"></a>
### `// At a Glance`

<table>
  <tr>
    <td width="25%" align="center">
      <h3>2 Inference Paths</h3>
      <sub>Laptop Detector + Classifier pipeline &amp; Full Pose-Based Assistance Engine</sub>
    </td>
    <td width="25%" align="center">
      <h3>3 Distress Cues</h3>
      <sub>Rule-based pose recognition for <code>hands-up</code>, <code>wave</code> &amp; <code>fallen</code> states</sub>
    </td>
    <td width="25%" align="center">
      <h3>Edge &amp; GPU Ready</h3>
      <sub>NVIDIA Jetson Nano TensorRT engine export + Ground GPU offloading</sub>
    </td>
    <td width="25%" align="center">
      <h3>IEEE Top 10 &amp; Paper</h3>
      <sub>Top 10 Overall at IEEE IC-ESI'2026 &amp; co-authored IEEE conference paper</sub>
    </td>
  </tr>
</table>

<br/>

---

<a id="inference-architecture"></a>
### `// Inference Architecture`

The software stack supports two complementary real-time inference workflows depending on mission hardware and latency targets — running either on a Ground Control Station (GCS) GPU or exported to **TensorRT** on an **NVIDIA Jetson Nano**:

```mermaid
flowchart LR
    IN["Input Source<br/>Drone Stream · Video · Image · Webcam"]

    subgraph PathA ["Path A: Full Pose &amp; Cue Pipeline (src/inference)"]
        DET1["YOLOv8x Person Detection<br/>&amp; Multi-Object Tracking"]
        POSE["YOLOv8x-Pose<br/>Keypoint Estimation"]
        CUE["Rule-Based Decision Engine<br/>Hands-Up · Wave · Fallen"]
    end

    subgraph PathB ["Path B: Laptop Classifier Pipeline (src/laptop)"]
        DET2["YOLOv8x<br/>Person Detection"]
        CLS["PyTorch Needs-Help<br/>Classifier (.pth)"]
    end

    subgraph Edge ["Edge Deployment (src/jetson)"]
        TRT["TensorRT Engine Export<br/>yolov8x.engine on Jetson Nano"]
    end

    OUT["Annotated Feed &amp; Distress Alerts"]

    IN --> DET1 --> POSE --> CUE --> OUT
    IN --> DET2 --> CLS --> OUT
    IN -.->|"Onboard Edge Option"| TRT -.-> OUT
```

<br/>

---

<a id="core-capabilities"></a>
### `// Core Capabilities`

<table>
  <tr>
    <td width="50%" valign="top">
      <h4>Aerial Person Detection (VisDrone + YOLOv8x)</h4>
      Trained and validated on the <strong>VisDrone</strong> aerial dataset using modular preparation and CUDA-accelerated training scripts to accurately detect small-scale human targets from drone altitudes.
      <br/><br/>
      <code>YOLOv8x</code> <code>VisDrone</code> <code>CUDA Training</code>
    </td>
    <td width="50%" valign="top">
      <h4>Pose Estimation &amp; Rule-Based Assistance Cues</h4>
      Combines multi-object tracking with <strong>YOLOv8x-Pose</strong> keypoints to evaluate posture and motion patterns, flagging stranded individuals showing <code>hands-up</code>, <code>wave</code>, or <code>fallen</code> distress signals.
      <br/><br/>
      <code>YOLOv8x-Pose</code> <code>Tracking</code> <code>Distress Cues</code>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>Dual-Stage Laptop Runtime Pipeline</h4>
      Dedicated local runtime (<code>src/laptop/run_local.py</code>) pairing <strong>YOLOv8x</strong> person detection with a custom PyTorch <strong>Needs-Help Classifier</strong> (<code>needs_help_classifier.pth</code>) for webcam or live video streams.
      <br/><br/>
      <code>PyTorch Classifier</code> <code>Real-Time Video</code> <code>Ground Station</code>
    </td>
    <td width="50%" valign="top">
      <h4>Jetson Nano Edge &amp; TensorRT Optimization</h4>
      Includes dedicated scripts (<code>src/jetson/</code>) to convert PyTorch weights into optimized <strong>TensorRT</strong> engines (<code>.engine</code>) for onboard execution alongside the hexacopter's edge hardware.
      <br/><br/>
      <code>Jetson Nano</code> <code>TensorRT</code> <code>Edge AI</code>
    </td>
  </tr>
</table>

<br/>

---

<a id="project-structure"></a>
### `// Project Structure`

<details>
<summary><strong>View Repository Layout</strong></summary>

```text
ai-search-rescue-hexacopter/
├── src/
│   ├── common/                 # Core detection, tracking, pose & decision stages
│   ├── inference/              # Image, video & webcam detection pipelines
│   ├── laptop/                 # Laptop runtime pipeline (YOLOv8x + needs-help classifier)
│   ├── jetson/                 # Jetson Nano runtime & TensorRT engine export
│   ├── training/               # YOLOv8x training & VisDrone dataset validation
│   └── utils/                  # Dataset preparation & preprocessing helpers
├── configs/
│   └── visdrone.yaml           # VisDrone dataset configuration
├── config.yaml                 # Central runtime parameters & thresholds
├── config.py                   # Python configuration loader
├── train_classifier.py         # Needs-help classifier training script
├── automate_pipeline.py        # End-to-end pipeline automation wrapper
├── requirements.txt            # Core Python dependencies
└── README.md
```

</details>

<br/>

---

<a id="installation-usage"></a>
### `// Installation & Usage`

#### 1. Prerequisites & Setup
- **Python 3.8+**
- **CUDA-capable GPU** *(required for training scripts)*

```bash
git clone [https://github.com/Abdallah12Ahmed/ai-search-rescue-hexacopter.git](https://github.com/Abdallah12Ahmed/ai-search-rescue-hexacopter.git)
cd ai-search-rescue-hexacopter
python -m venv .venv
pip install -r requirements.txt
```

> **Optional Dependencies:** Install `pycuda` and `tensorrt` for Jetson Nano edge export, `mediapipe` for `utils/fall_support.py`, and `h5py` for extended classifier utilities.
>
> **Model Weights & Datasets:** Heavy datasets (`VisDrone`) and large trained weights (`.pt` / `.pth`) are excluded from version control to keep the repository lightweight. Ultralytics downloads base `yolov8x.pt` weights automatically on first run; the needs-help classifier expects `models/needs_help_classifier.pth`.

---

#### 2. Running Inference

**Laptop Pipeline (Detector + Needs-Help Classifier)**
```bash
# Live webcam / stream
python src/laptop/run_local.py --source 0

# Video file
python src/laptop/run_local.py --source path/to/video.mp4
```

**Full Pipeline (Detection + Tracking + Pose + Assistance Cues)**
```bash
# Single image or folder (headless option available via --no-display)
python src/inference/detect_images.py --input path/to/image.jpg
python src/inference/detect_images.py --input path/to/folder --output results/images --no-display

# Video file or webcam (input 0)
python src/inference/detect_videos.py --input path/to/video.mp4 --output results/output.mp4
python src/inference/detect_videos.py --input 0
```

**Jetson Nano (TensorRT Export & Runtime)**
```bash
python src/jetson/export_tensorrt.py --model yolov8x.pt --output models/yolov8x.engine
python src/jetson/run_jetson.py --engine models/yolov8x.engine
```

---

#### 3. Training Workflows

**Train YOLOv8x on VisDrone**
```bash
python src/training/prepare_and_validate.py
python src/training/train_yolov8x.py --validate
```

**Train the Needs-Help Classifier**
```bash
python train_classifier.py --data-dir path/to/classifier_dataset --output models/needs_help_classifier.pth
```

<br/>

---

<a id="graduation-project-team"></a>
### `// Graduation Project, Recognition & Team`

This repository represents the **AI Vision & Assistance Detection software module** of our broader **AI- & IoT-Enabled Search-and-Rescue Hexacopter** senior graduation project, built collaboratively by a team of **5 Computer & Control Engineering students** at the *Higher Institute of Engineering, El-Shorouk Academy* (Class of 2026).

* **Competition Achievement:** Ranked **Top 10 Teams Overall** at the **IEEE IC-ESI'2026 Competition** (Alexandria, Egypt, May 2026).
* **Published Research:** Co-authored IEEE conference paper — *"Design and Implementation of an AI-Enabled Search-and-Rescue Hexacopter with Edge Processing and Real-Time Assistance Detection"* (2026).
* **Collaborative Engineering Scope:**
  * **Edge & System Integration:** NVIDIA Jetson Nano 4GB, Arducam IMX477 camera, low-latency GStreamer/RTSP video offloading, and Ground Control Station integration.
  * **AI & Computer Vision:** Aerial person detection (YOLOv8x / VisDrone), pose-based assistance cue recognition, needs-help classification, and wildfire detection modules.
  * **Flight Control & Hardware:** Custom hexacopter airframe, Pixhawk 2.4.8 (ArduPilot / PyMAVLink), and emergency payload airdrop mechanism.
