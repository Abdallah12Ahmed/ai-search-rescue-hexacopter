"""
YOLOv8x Video Detection Script
Run person detection on your own videos

Usage:
    python src/inference/detect_videos.py --input "rtsp://192.168.1.6:8554/live"
    python src/inference/detect_videos.py --input "rtsp://192.168.100.13:8554/live"
    python src/inference/detect_videos.py --input path/to/video.mp4
    python src/inference/detect_videos.py --input path/to/video_folder/
    python src/inference/detect_videos.py --input path/to/video.mp4 --output results/output.mp4
    python src/inference/detect_videos.py --input path/to/video_folder/ --output results/
"""

import os
import sys


os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "protocol_whitelist;file,udp,rtp,rtsp,tcp"

import cv2
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm
import argparse
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.pipeline import Pipeline
try:
    import config as runtime_config
except Exception:
    runtime_config = None

#1
def is_stream(source: str) -> bool:
    return (
        source.startswith(("udp://", "rtsp://")) or
        "udpsrc" in source
    )


class VideoDetector:
    """Detect persons in videos"""
    
    def __init__(self,
                 model_path: str = "models/yolov8x.pt",
                 conf_threshold: float = 0.2,
                 iou_threshold: float = 0.45,
                 device: str = "cuda:0",
                 use_fp16: bool = True,
                 person_only: bool = True,
                 realtime: bool = False,
                 jetson: bool = False,
                 pose_every_n: int = 1):
        """
        Initialize detector
        
        Args:
            model_path: Path to YOLOv8 model
            conf_threshold: Confidence threshold
            iou_threshold: IoU threshold for NMS
            device: Device to use (cuda:0 or cpu)
            use_fp16: Use FP16 precision
            person_only: Filter only person class
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.use_fp16 = use_fp16
        self.person_only = person_only
        self.person_class_id = 0
        self.execution_mode = "DESKTOP"
        self.visualize = True

        if runtime_config is not None:
            self.execution_mode = getattr(runtime_config, "EXECUTION_MODE", "DESKTOP")
            self.visualize = bool(getattr(runtime_config, "VISUALIZE", True))
        
        # Check GPU
        if device.startswith('cuda'):
            if not torch.cuda.is_available():
                print("⚠️  CUDA not available, falling back to CPU")
                self.device = 'cpu'
                self.use_fp16 = False
            else:
                print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        
        # Disable FP16 to avoid dtype issues (YOLOv8 handles optimization internally)
        self.use_fp16 = False
        
        self.pipeline = Pipeline(
            detection_model_path=model_path,
            pose_model_path="models/yolov8x-pose.pt",
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            device=self.device,
            person_only=person_only,
            pose_every_n=pose_every_n,
            realtime=realtime,
            jetson=jetson,
        )
        
        print(f"✓ Device: {self.device}")
        print(f"✓ Confidence: {self.conf_threshold}")
    
    def detect_frame(self, frame: np.ndarray) -> tuple:
        """
        Detect persons in a single frame
        
        Args:
            frame: Input frame (numpy array)
            
        Returns:
            Tuple of (annotated_frame, detections_list)
        """
        annotated_frame = self.pipeline.process_frame(frame, image_mode=False)
        detections = self.pipeline.last_detections
        return annotated_frame, detections

    
    def _add_statistics_overlay(self, frame: np.ndarray, detections: list, video_name: str, 
                                frame_num: int, total_frames: int, fps: float) -> np.ndarray:
        """Add detailed statistics panel on the right side (non-intrusive)"""
        if self.execution_mode == "JETSON" or not self.visualize:
            return frame
        h, w = frame.shape[:2]
        
        # Create a new frame with extended width for the panel
        panel_width = 350
        new_width = w + panel_width
        extended_frame = np.zeros((h, new_width, 3), dtype=np.uint8)
        
        # Copy original frame to the left side (unchanged)
        extended_frame[:, :w] = frame
        
        # Create dark panel on the right side
        panel_color = (40, 40, 40)  # Dark gray
        extended_frame[:, w:] = panel_color
        
        # Now work with the extended frame
        frame = extended_frame
        
        # Prepare statistics (panel starts at x = w)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        line_height = 25
        y_offset = 30
        x_margin = w + 15  # Start from the right panel
        panel_end = new_width - 15
        
        # Helper function to draw text with shadow
        def draw_text_with_shadow(img, text, pos, color=(255, 255, 255)):
            x, y = pos
            # Shadow
            cv2.putText(img, text, (x + 1, y + 1), font, font_scale, (0, 0, 0), font_thickness + 1)
            # Text
            cv2.putText(img, text, (x, y), font, font_scale, color, font_thickness)
        
        # Title
        title_font_scale = 0.7
        draw_text_with_shadow(frame, "DETECTION REPORT", (x_margin, y_offset), (0, 255, 255))
        y_offset += line_height + 10
        
        # Separator line
        cv2.line(frame, (x_margin, y_offset), (panel_end, y_offset), (100, 100, 100), 1)
        y_offset += 15
        
        # Video information
        draw_text_with_shadow(frame, "VIDEO INFO:", (x_margin, y_offset), (100, 200, 255))
        y_offset += line_height
        
        draw_text_with_shadow(frame, f"  File: {video_name[:30]}", (x_margin, y_offset))
        y_offset += line_height
        
        draw_text_with_shadow(frame, f"  Size: {w} x {h} px", (x_margin, y_offset))
        y_offset += line_height
        
        draw_text_with_shadow(frame, f"  FPS: {fps:.1f}", (x_margin, y_offset))
        y_offset += line_height
        
        # Frame progress
        progress_pct = (frame_num / total_frames) * 100 if total_frames > 0 else 0
        draw_text_with_shadow(frame, f"  Frame: {frame_num}/{total_frames}", (x_margin, y_offset))
        y_offset += line_height
        
        draw_text_with_shadow(frame, f"  Progress: {progress_pct:.1f}%", (x_margin, y_offset))
        y_offset += line_height
        
        draw_text_with_shadow(frame, f"  Model: YOLOv8x", (x_margin, y_offset))
        y_offset += line_height
        
        draw_text_with_shadow(frame, f"  Device: {self.device.upper()}", (x_margin, y_offset))
        y_offset += line_height
        
        draw_text_with_shadow(frame, f"  Conf: {self.conf_threshold}", (x_margin, y_offset))
        y_offset += line_height + 5
        
        # Separator line
        cv2.line(frame, (x_margin, y_offset), (panel_end, y_offset), (100, 100, 100), 1)
        y_offset += 15
        
        # Detection summary
        draw_text_with_shadow(frame, "DETECTION SUMMARY:", (x_margin, y_offset), (100, 200, 255))
        y_offset += line_height
        
        total_persons = len(detections)
        draw_text_with_shadow(frame, f"  Total Detected: {total_persons}", (x_margin, y_offset), (0, 255, 0))
        y_offset += line_height
        
        if total_persons > 0:
            # Calculate statistics
            confidences = [d['confidence'] for d in detections]
            avg_conf = np.mean(confidences)
            max_conf = np.max(confidences)
            min_conf = np.min(confidences)
            
            areas = []
            for det in detections:
                x1, y1, x2, y2 = det['bbox']
                areas.append(max(0, x2 - x1) * max(0, y2 - y1))
            avg_area = np.mean(areas)
            
            draw_text_with_shadow(frame, f"  Avg Confidence: {avg_conf:.2f}", (x_margin, y_offset))
            y_offset += line_height
            
            draw_text_with_shadow(frame, f"  Max Confidence: {max_conf:.2f}", (x_margin, y_offset))
            y_offset += line_height
            
            draw_text_with_shadow(frame, f"  Min Confidence: {min_conf:.2f}", (x_margin, y_offset))
            y_offset += line_height
            
            draw_text_with_shadow(frame, f"  Avg Size: {int(avg_area)} px²", (x_margin, y_offset))
            y_offset += line_height + 5
        else:
            draw_text_with_shadow(frame, "  No persons detected", (x_margin, y_offset), (255, 100, 100))
            y_offset += line_height + 5
        
        # Separator line
        cv2.line(frame, (x_margin, y_offset), (panel_end, y_offset), (100, 100, 100), 1)
        y_offset += 15
        
        # Individual detections
        if total_persons > 0:
            draw_text_with_shadow(frame, "DETECTED PERSONS:", (x_margin, y_offset), (100, 200, 255))
            y_offset += line_height
            
            # Show up to 8 detections (less than images due to space)
            for i, det in enumerate(detections[:8], 1):
                conf = det['confidence']
                bbox = det['bbox']
                
                # Color code by confidence
                if conf >= 0.7:
                    conf_color = (0, 255, 0)  # Green - high confidence
                elif conf >= 0.4:
                    conf_color = (0, 255, 255)  # Yellow - medium confidence
                else:
                    conf_color = (0, 165, 255)  # Orange - low confidence
                
                draw_text_with_shadow(frame, f"  Person #{i}:", (x_margin, y_offset), (200, 200, 200))
                y_offset += line_height
                
                draw_text_with_shadow(frame, f"    Conf: {conf:.2f}", (x_margin, y_offset), conf_color)
                y_offset += line_height
                
                width = max(0, bbox[2] - bbox[0])
                height = max(0, bbox[3] - bbox[1])
                draw_text_with_shadow(frame, f"    Size: {width}x{height} px", (x_margin, y_offset))
                y_offset += line_height
                
                # Add spacing between persons
                y_offset += 5
                
                # Stop if we run out of space
                if y_offset > h - 80:
                    remaining = total_persons - i
                    if remaining > 0:
                        draw_text_with_shadow(frame, f"  ... and {remaining} more", (x_margin, y_offset), (150, 150, 150))
                    break
        
        # Add footer at bottom
        footer_y = h - 40
        cv2.line(frame, (x_margin, footer_y), (panel_end, footer_y), (100, 100, 100), 1)
        footer_y += 20
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        draw_text_with_shadow(frame, f"Generated: {timestamp}", (x_margin, footer_y), (150, 150, 150))
        
        return frame
    
    def process_single_video(self, video_path: str, output_path: str = None, display: bool = True):
        """
        Process a single video
        
        Args:
            video_path: Path to input video
            output_path: Path to save output video (optional)
            display: Display frames live
        """
        """is_input_stream = is_stream(video_path)

        if not is_input_stream:
            video_path = Path(video_path)
            if not video_path.exists():
                print(f"❌ Video not found: {video_path}")
                return 0

        #video_path = Path(video_path)
        
        #if not video_path.exists():
        #    print(f"❌ Video not found: {video_path}")
        #    return 0
        
        print(f"\nProcessing: {video_path.name}")"""
        is_input_stream = True
        input_src = str(video_path) if is_input_stream else str(video_path)

        if isinstance(video_path, str) and video_path.startswith("rtsp://"):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000"

        cap = cv2.VideoCapture(input_src, cv2.CAP_FFMPEG)

        if not cap.isOpened():
            print(f"❌ Could not open video/stream: {input_src}")
            return 0

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 30.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        print(f"  Resolution: {frame_width}x{frame_height}")
        print(f"  FPS: {fps:.2f}")
        print(f"  Total frames: {total_frames}")
        if total_frames > 0:
            print(f"  Duration: {total_frames / fps:.2f}s")
        
        # Open video
        #cap = cv2.VideoCapture(str(video_path))
        #cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
        #os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "protocol_whitelist;file,rtp,udp"

        """if is_input_stream:
            cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG)
        else:
            input_src = str(video_path)
            cap = cv2.VideoCapture(input_src, cv2.CAP_FFMPEG)


        if not cap.isOpened():
            print(f"❌ Could not open video: {video_path}")
            return 0"""

        input_src = str(video_path)
        cap = cv2.VideoCapture(input_src, cv2.CAP_FFMPEG)

        if not cap.isOpened():
            print("❌ Could not open UDP stream on port 5000")
            exit()
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"  Resolution: {frame_width}x{frame_height}")
        print(f"  FPS: {fps:.2f}")
        print(f"  Total frames: {total_frames}")
        print(f"  Duration: {total_frames/fps:.2f}s")
        
        # Setup video writer if output is specified
        writer = None
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(exist_ok=True, parents=True)
            
            # Output will have extended width due to statistics panel
            panel_width = 350
            output_width = frame_width + panel_width
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(
                str(output_path),
                fourcc,
                fps,
                (output_width, frame_height)
            )
            
            if not writer.isOpened():
                print(f"⚠️  Could not create video writer, trying alternative codec...")
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                output_path = output_path.with_suffix('.avi')
                writer = cv2.VideoWriter(
                    str(output_path),
                    fourcc,
                    fps,
                    (output_width, frame_height)
                )
        
        # Process frames
        total_detections = 0
        frame_num = 0
        
        pbar = tqdm(total=total_frames, desc="Processing frames", unit="frame")
        video_name = str(video_path)
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            frame_num += 1
            
            # Detection -> pose pipeline
            annotated_frame = self.pipeline.process_frame(frame, image_mode=False)
            detections = self.pipeline.last_detections
            
            # Add statistics overlay
            annotated_frame = self._add_statistics_overlay(
                annotated_frame,
                detections,
                video_name,
                frame_num,
                total_frames,
                fps
            )

            """annotated_frame = self._add_statistics_overlay(
                annotated_frame, 
                detections, 
                video_path.name,
                frame_num,
                total_frames,
                fps
            )"""
            
            total_detections += len(detections)
            
            # Write frame
            if writer:
                writer.write(annotated_frame)
            
            # Display frame
            if display and self.execution_mode != "JETSON" and self.visualize:
                # Resize if frame is too large
                h, w = annotated_frame.shape[:2]
                max_size = 1200
                if max(h, w) > max_size:
                    scale = max_size / max(h, w)
                    new_w = int(w * scale)
                    new_h = int(h * scale)
                    display_frame = cv2.resize(annotated_frame, (new_w, new_h))
                else:
                    display_frame = annotated_frame
                
                cv2.imshow("Video Detection (Press 'q' to quit)", display_frame)
                
                # Check for quit key
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n⚠️  Stopped by user")
                    break
            
            pbar.update(1)
        
        pbar.close()
        
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        # Print results
        print(f"✓ Processed {frame_num} frames")
        print(f"✓ Total persons detected: {total_detections}")
        print(f"✓ Average persons per frame: {total_detections/frame_num:.2f}")
        
        if output_path:
            print(f"✓ Saved to: {output_path}")
        
        return total_detections

    
    def process_folder(self, input_folder: str, output_folder: str = None, display: bool = False):
        """
        Process all videos in a folder
        
        Args:
            input_folder: Path to input folder
            output_folder: Path to output folder (optional)
            display: Display each frame
        """
        input_folder = Path(input_folder)
        
        if not input_folder.exists():
            print(f"❌ Folder not found: {input_folder}")
            return
        
        # Get all video files
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm', '.m4v']
        video_files = []
        for ext in video_extensions:
            video_files.extend(input_folder.glob(f'*{ext}'))
            video_files.extend(input_folder.glob(f'*{ext.upper()}'))
        
        if len(video_files) == 0:
            print(f"❌ No videos found in: {input_folder}")
            return
        
        print(f"\nFound {len(video_files)} videos")
        print("="*70)
        
        # Setup output folder
        if output_folder:
            output_folder = Path(output_folder)
            output_folder.mkdir(exist_ok=True, parents=True)
        
        # Process each video
        overall_detections = 0
        
        for i, video_path in enumerate(video_files, 1):
            print(f"\n[{i}/{len(video_files)}] Processing: {video_path.name}")
            print("-"*70)
            
            # Determine output path
            output_path = None
            if output_folder:
                output_path = output_folder / video_path.name
            
            # Process video
            detections = self.process_single_video(video_path, output_path, display)
            overall_detections += detections
            
            print("-"*70)
        
        print("\n" + "="*70)
        print("Processing Complete!")
        print("="*70)
        print(f"Processed: {len(video_files)} videos")
        print(f"Total persons detected: {overall_detections}")
        if output_folder:
            print(f"Results saved to: {output_folder}")

    def process_webcam(self, camera_index: int = 0, output_path: str = None, display: bool = True):
        """
        Process webcam stream
        
        Args:
            camera_index: Webcam index (default: 0)
            output_path: Optional output video file
            display: Display frames live
        """
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

        if not cap.isOpened():
            print(f"Could not open webcam (index={camera_index}). Check device and permissions.")
            return 0

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = None
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(exist_ok=True, parents=True)
            panel_width = 350
            output_width = frame_width + panel_width
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(
                str(output_path),
                fourcc,
                fps if fps > 0 else 30,
                (output_width, frame_height)
            )

        total_detections = 0
        frame_num = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_num += 1

            annotated_frame = self.pipeline.process_frame(frame, image_mode=False)
            detections = self.pipeline.last_detections

            annotated_frame = self._add_statistics_overlay(
                annotated_frame,
                detections,
                f"Webcam {camera_index}",
                frame_num,
                0,
                fps if fps > 0 else 30,
            )

            total_detections += len(detections)

            if writer:
                writer.write(annotated_frame)

            if display and self.execution_mode != "JETSON" and self.visualize:
                cv2.imshow("Webcam Detection (Press 'q' to quit)", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\nâڑ ï¸ڈ  Stopped by user")
                    break

        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

        print(f"âœ“ Processed {frame_num} frames")
        print(f"âœ“ Total persons detected: {total_detections}")
        if output_path:
            print(f"âœ“ Saved to: {output_path}")

        return total_detections


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="YOLOv8x Person Detection on Videos",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single video
  python src/inference/detect_videos.py --input video.mp4
  
  # Single video with output
  python src/inference/detect_videos.py --input video.mp4 --output result.mp4
  
  # Folder of videos
  python src/inference/detect_videos.py --input videos/ --output results/
  
  # Folder without display
  python src/inference/detect_videos.py --input videos/ --output results/ --no-display
  
  # Custom model
  python src/inference/detect_videos.py --input video.mp4 --model models/best.pt
  
  # Detect only persons (filter other classes)
  python src/inference/detect_videos.py --input video.mp4 --person-only
  
  # Process without saving (just display)
  python src/inference/detect_videos.py --input video.mp4
        """
    )
    
    parser.add_argument('--input', type=str, required=True,
                       help='Input video file or folder')
    parser.add_argument('--output', type=str, default=None,
                       help='Output video file or folder (optional)')
    parser.add_argument('--model', type=str, default='models/yolov8x.pt',
                       help='Path to YOLOv8 model (default: models/yolov8x.pt)')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='Confidence threshold (default: 0.5)')
    parser.add_argument('--iou', type=float, default=0.45,
                       help='IoU threshold (default: 0.45)')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='Device (cuda:0 or cpu, default: cuda:0)')
    parser.add_argument('--no-fp16', action='store_true',
                       help='Disable FP16 precision')
    parser.add_argument('--person-only', action='store_true',
                       help='Detect only persons (default: detect all classes)')
    parser.add_argument('--no-display', action='store_true',
                       help='Do not display frames during processing')
    parser.add_argument('--realtime', action='store_true',
                       help='Enable realtime logging')
    parser.add_argument('--jetson', action='store_true',
                       help='Enable Jetson-optimized settings')
    parser.add_argument('--pose-skip', type=int, default=1,
                       help='Run pose estimation every N frames (default: 1)')
    
    args = parser.parse_args()
    
    # Print header
    print("\n" + "="*70)
    print("YOLOv8x Video Person Detection")
    print("="*70)
    
    # Create detector
    detector = VideoDetector(
        model_path=args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device,
        use_fp16=not args.no_fp16,
        person_only=args.person_only,
        realtime=args.realtime,
        jetson=args.jetson,
        pose_every_n=args.pose_skip,
    )
    
    # Process input

    input_path = Path(args.input)

    if args.input.isdigit():
        # Webcam
        detector.process_webcam(
            int(args.input),
            args.output,
            display=not args.no_display
        )

    elif is_stream(args.input):
        # 🔥 UDP / GStreamer Stream
        detector.process_single_video(
            args.input,
            args.output,
            display=not args.no_display
        )

    elif input_path.is_file():
        # Single video file
        detector.process_single_video(
            args.input,
            args.output,
            display=not args.no_display
        )

    elif input_path.is_dir():
        # Folder of videos
        detector.process_folder(
            args.input,
            args.output,
            display=not args.no_display
        )

    else:
        print(f"❌ Input not found: {args.input}")


    """input_path = Path(args.input)
    
    if args.input.isdigit():
        detector.process_webcam(
            int(args.input),
            args.output,
            display=not args.no_display
        )
    elif input_path.is_file():
        # Single video
        detector.process_single_video(
            args.input,
            args.output,
            display=not args.no_display
        )
    elif input_path.is_dir():
        # Folder of videos
        detector.process_folder(
            args.input,
            args.output,
            display=not args.no_display
        )
    else:
        print(f"❌ Input not found: {args.input}")
        return"""


if __name__ == "__main__":
    main()
