"""
YOLOv8x Image Detection Script
Run person detection on your own images

Usage:
    python src/inference/detect_images.py --input path/to/image.jpg
    python src/inference/detect_images.py --input path/to/folder/
    python src/inference/detect_images.py --input path/to/folder/ --output results/my_detections/
"""

import os
import sys
from pathlib import Path
import cv2
import torch
import numpy as np
from tqdm import tqdm
import argparse

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.common.pipeline import Pipeline
try:
    import config as runtime_config
except Exception:
    runtime_config = None


class ImageDetector:
    """Detect persons in images"""
    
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
    
    def detect_image(self, image_path: Path) -> tuple:
        """
        Detect persons in a single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Tuple of (annotated_image, detections_list)
        """
        # Read image
        image = cv2.imread(str(image_path))
        
        if image is None:
            print(f"⚠️  Could not read image: {image_path}")
            return None, []
        
        # Run pipeline: detection -> pose
        annotated_image = self.pipeline.process_frame(image, image_mode=True)
        detections = self.pipeline.last_detections
        
        # Add detailed statistics overlay on the left side
        annotated_image = self._add_statistics_overlay(annotated_image, detections, image_path)
        
        return annotated_image, detections
    
    def _add_statistics_overlay(self, image: np.ndarray, detections: list, image_path: Path) -> np.ndarray:
        """Add detailed statistics panel on the right side (non-intrusive)"""
        if self.execution_mode == "JETSON" or not self.visualize:
            return image
        h, w = image.shape[:2]
        
        # Create a new image with extended width for the panel
        panel_width = 350
        new_width = w + panel_width
        extended_image = np.zeros((h, new_width, 3), dtype=np.uint8)
        
        # Copy original image to the left side (unchanged)
        extended_image[:, :w] = image
        
        # Create dark panel on the right side
        panel_color = (40, 40, 40)  # Dark gray
        extended_image[:, w:] = panel_color
        
        # Now work with the extended image
        image = extended_image
        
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
        draw_text_with_shadow(image, "DETECTION REPORT", (x_margin, y_offset), (0, 255, 255))
        y_offset += line_height + 10
        
        # Separator line
        cv2.line(image, (x_margin, y_offset), (panel_end, y_offset), (100, 100, 100), 1)
        y_offset += 15
        
        # Image information
        draw_text_with_shadow(image, "IMAGE INFO:", (x_margin, y_offset), (100, 200, 255))
        y_offset += line_height
        
        draw_text_with_shadow(image, f"  File: {image_path.name[:30]}", (x_margin, y_offset))
        y_offset += line_height
        
        draw_text_with_shadow(image, f"  Size: {w} x {h} px", (x_margin, y_offset))
        y_offset += line_height
        
        draw_text_with_shadow(image, f"  Model: YOLOv8x", (x_margin, y_offset))
        y_offset += line_height
        
        draw_text_with_shadow(image, f"  Device: {self.device.upper()}", (x_margin, y_offset))
        y_offset += line_height
        
        draw_text_with_shadow(image, f"  Conf: {self.conf_threshold}", (x_margin, y_offset))
        y_offset += line_height + 5
        
        # Separator line
        cv2.line(image, (x_margin, y_offset), (panel_end, y_offset), (100, 100, 100), 1)
        y_offset += 15
        
        # Detection summary
        draw_text_with_shadow(image, "DETECTION SUMMARY:", (x_margin, y_offset), (100, 200, 255))
        y_offset += line_height
        
        total_persons = len(detections)
        draw_text_with_shadow(image, f"  Total Detected: {total_persons}", (x_margin, y_offset), (0, 255, 0))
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
            
            draw_text_with_shadow(image, f"  Avg Confidence: {avg_conf:.2f}", (x_margin, y_offset))
            y_offset += line_height
            
            draw_text_with_shadow(image, f"  Max Confidence: {max_conf:.2f}", (x_margin, y_offset))
            y_offset += line_height
            
            draw_text_with_shadow(image, f"  Min Confidence: {min_conf:.2f}", (x_margin, y_offset))
            y_offset += line_height
            
            draw_text_with_shadow(image, f"  Avg Size: {int(avg_area)} px²", (x_margin, y_offset))
            y_offset += line_height + 5
        else:
            draw_text_with_shadow(image, "  No persons detected", (x_margin, y_offset), (255, 100, 100))
            y_offset += line_height + 5
        
        # Separator line
        cv2.line(image, (x_margin, y_offset), (panel_end, y_offset), (100, 100, 100), 1)
        y_offset += 15
        
        # Individual detections
        if total_persons > 0:
            draw_text_with_shadow(image, "DETECTED PERSONS:", (x_margin, y_offset), (100, 200, 255))
            y_offset += line_height
            
            # Show up to 10 detections
            for i, det in enumerate(detections[:10], 1):
                conf = det['confidence']
                bbox = det['bbox']
                # Color code by confidence
                if conf >= 0.7:
                    conf_color = (0, 255, 0)  # Green - high confidence
                elif conf >= 0.4:
                    conf_color = (0, 255, 255)  # Yellow - medium confidence
                else:
                    conf_color = (0, 165, 255)  # Orange - low confidence
                
                draw_text_with_shadow(image, f"  Person #{i}:", (x_margin, y_offset), (200, 200, 200))
                y_offset += line_height
                
                draw_text_with_shadow(image, f"    Conf: {conf:.2f}", (x_margin, y_offset), conf_color)
                y_offset += line_height
                
                width = max(0, bbox[2] - bbox[0])
                height = max(0, bbox[3] - bbox[1])
                draw_text_with_shadow(image, f"    Size: {width}x{height} px", (x_margin, y_offset))
                y_offset += line_height
                
                draw_text_with_shadow(image, f"    Pos: ({bbox[0]}, {bbox[1]})", (x_margin, y_offset))
                y_offset += line_height
                
                # Add spacing between persons
                y_offset += 5
                
                # Stop if we run out of space
                if y_offset > h - 50:
                    remaining = total_persons - i
                    if remaining > 0:
                        draw_text_with_shadow(image, f"  ... and {remaining} more", (x_margin, y_offset), (150, 150, 150))
                    break
        
        # Add footer at bottom
        footer_y = h - 40
        cv2.line(image, (x_margin, footer_y), (panel_end, footer_y), (100, 100, 100), 1)
        footer_y += 20
        
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        draw_text_with_shadow(image, f"Generated: {timestamp}", (x_margin, footer_y), (150, 150, 150))
        
        return image
    
    def process_single_image(self, image_path: str, output_path: str = None, display: bool = True):
        """
        Process a single image
        
        Args:
            image_path: Path to input image
            output_path: Path to save output image (optional)
            display: Display result
        """
        image_path = Path(image_path)
        
        if not image_path.exists():
            print(f"❌ Image not found: {image_path}")
            return
        
        print(f"\nProcessing: {image_path.name}")
        
        # Detect
        annotated_image, detections = self.detect_image(image_path)
        
        if annotated_image is None:
            return
        
        # Print results
        print(f"✓ Detected {len(detections)} person(s)")
        for i, det in enumerate(detections, 1):
            print(f"  Person {i}: confidence={det['confidence']:.2f}, "
                  f"bbox={det['bbox']}")
        
        # Save output
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(exist_ok=True, parents=True)
            cv2.imwrite(str(output_path), annotated_image)
            print(f"✓ Saved to: {output_path}")
        
        # Display
        if display and self.execution_mode != "JETSON" and self.visualize:
            # Resize if image is too large
            h, w = annotated_image.shape[:2]
            max_size = 1200
            if max(h, w) > max_size:
                scale = max_size / max(h, w)
                new_w = int(w * scale)
                new_h = int(h * scale)
                annotated_image = cv2.resize(annotated_image, (new_w, new_h))
            
            cv2.imshow("Detection Result (Press any key to close)", annotated_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    
    def process_folder(self, input_folder: str, output_folder: str = None, display: bool = False):
        """
        Process all images in a folder
        
        Args:
            input_folder: Path to input folder
            output_folder: Path to output folder (optional)
            display: Display each result
        """
        input_folder = Path(input_folder)
        
        if not input_folder.exists():
            print(f"❌ Folder not found: {input_folder}")
            return
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        image_files = []
        for ext in image_extensions:
            image_files.extend(input_folder.glob(f'*{ext}'))
            image_files.extend(input_folder.glob(f'*{ext.upper()}'))
        
        if len(image_files) == 0:
            print(f"❌ No images found in: {input_folder}")
            return
        
        print(f"\nFound {len(image_files)} images")
        print("="*70)
        
        # Setup output folder
        if output_folder:
            output_folder = Path(output_folder)
            output_folder.mkdir(exist_ok=True, parents=True)
        
        # Process each image
        total_detections = 0
        
        for image_path in tqdm(image_files, desc="Processing images"):
            # Detect
            annotated_image, detections = self.detect_image(image_path)
            
            if annotated_image is None:
                continue
            
            total_detections += len(detections)
            
            # Save output
            if output_folder:
                output_path = output_folder / image_path.name
                cv2.imwrite(str(output_path), annotated_image)
            
            # Display
            if display and self.execution_mode != "JETSON" and self.visualize:
                cv2.imshow("Detection Result (Press 'q' to skip, any key for next)", annotated_image)
                key = cv2.waitKey(0) & 0xFF
                if key == ord('q'):
                    display = False
                cv2.destroyAllWindows()
        
        print("\n" + "="*70)
        print("Processing Complete!")
        print("="*70)
        print(f"Processed: {len(image_files)} images")
        print(f"Total persons detected: {total_detections}")
        if output_folder:
            print(f"Results saved to: {output_folder}")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(
        description="YOLOv8x Person Detection on Images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single image
  python src/inference/detect_images.py --input photo.jpg
  
  # Single image with output
  python src/inference/detect_images.py --input photo.jpg --output result.jpg
  
  # Folder of images
  python src/inference/detect_images.py --input photos/ --output results/
  
  # Folder without display
  python src/inference/detect_images.py --input photos/ --output results/ --no-display
  
  # Custom model
  python src/inference/detect_images.py --input photo.jpg --model models/best.pt
  
  # Detect only persons (filter other classes)
  python src/inference/detect_images.py --input photo.jpg --person-only
        """
    )
    
    parser.add_argument('--input', type=str, required=True,
                       help='Input image file or folder')
    parser.add_argument('--output', type=str, default=None,
                       help='Output image file or folder (optional)')
    parser.add_argument('--model', type=str, default='models/yolov8x.pt',
                       help='Path to YOLOv8 model (default: models/yolov8x.pt)')
    parser.add_argument('--conf', type=float, default=0.2,
                       help='Confidence threshold (default: 0.2 for aerial images)')
    parser.add_argument('--iou', type=float, default=0.45,
                       help='IoU threshold (default: 0.45)')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='Device (cuda:0 or cpu, default: cuda:0)')
    parser.add_argument('--no-fp16', action='store_true',
                       help='Disable FP16 precision')
    parser.add_argument('--person-only', action='store_true',
                       help='Detect only persons (default: detect all classes)')
    parser.add_argument('--no-display', action='store_true',
                       help='Do not display results')
    parser.add_argument('--realtime', action='store_true',
                       help='Enable realtime logging')
    parser.add_argument('--jetson', action='store_true',
                       help='Enable Jetson-optimized settings')
    parser.add_argument('--pose-skip', type=int, default=1,
                       help='Run pose estimation every N frames (default: 1)')
    
    args = parser.parse_args()
    
    # Print header
    print("\n" + "="*70)
    print("YOLOv8x Person Detection")
    print("="*70)
    
    # Create detector
    detector = ImageDetector(
        model_path=args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device,
        use_fp16=not args.no_fp16,
        person_only=args.person_only,  # Default: False (detect all classes)
        realtime=args.realtime,
        jetson=args.jetson,
        pose_every_n=args.pose_skip,
    )
    
    # Process input
    input_path = Path(args.input)
    
    if input_path.is_file():
        # Single image
        detector.process_single_image(
            args.input,
            args.output,
            display=not args.no_display
        )
    elif input_path.is_dir():
        # Folder of images
        detector.process_folder(
            args.input,
            args.output,
            display=not args.no_display
        )
    else:
        print(f"❌ Input not found: {args.input}")
        return


if __name__ == "__main__":
    main()
