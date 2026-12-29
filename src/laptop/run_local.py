"""
Run Local (Laptop Mode)
Real-time detection and classification using webcam or video file
"""

import argparse
import cv2
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.common.config_loader import ConfigLoader
from src.common.detector import PersonDetector
from src.common.classifier import NeedsHelpClassifier
from src.common.pipeline import DroneRescuePipeline
from src.common.utils import display_frame


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="AI Drone Rescue - Laptop Mode")
    
    parser.add_argument(
        '--source',
        type=str,
        default='0',
        help='Video source: 0 for webcam, or path to video file'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (cuda/cpu). Overrides config if provided.'
    )
    
    parser.add_argument(
        '--display',
        action='store_true',
        default=True,
        help='Display output video'
    )
    
    parser.add_argument(
        '--no-display',
        action='store_true',
        help='Disable display'
    )
    
    parser.add_argument(
        '--save-video',
        type=str,
        default=None,
        help='Path to save output video'
    )
    
    parser.add_argument(
        '--classifier-type',
        type=str,
        choices=['learned', 'heuristic', 'hybrid'],
        default=None,
        help='Classifier type. Overrides config if provided.'
    )
    
    return parser.parse_args()


def main():
    """Main execution function"""
    # Parse arguments
    args = parse_args()
    
    # Load configuration
    print("Loading configuration...")
    config = ConfigLoader(args.config)
    
    # Parse video source
    source = args.source
    if source.isdigit():
        source = int(source)
    
    # Initialize video capture
    print(f"Opening video source: {source}")
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        print(f"Error: Could not open video source {source}")
        sys.exit(1)
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Video properties: {frame_width}x{frame_height} @ {fps} FPS")
    
    # Initialize detector
    print("Initializing YOLOv8 detector...")
    device = args.device if args.device else config.get('model.yolo.device', 'cuda')  # type: ignore
    
    detector = PersonDetector(
        model_variant=config.get('model.yolo.variant', 'yolov8x'),  # type: ignore
        conf_threshold=config.get('model.yolo.conf_threshold', 0.5),  # type: ignore
        iou_threshold=config.get('model.yolo.iou_threshold', 0.45),  # type: ignore
        device=device,  # type: ignore
        img_size=config.get('model.yolo.img_size', 640)  # type: ignore
    )
    
    # Initialize classifier
    print("Initializing needs-help classifier...")
    classifier_type = args.classifier_type if args.classifier_type else config.get('model.classifier.type', 'heuristic')  # type: ignore
    
    classifier = NeedsHelpClassifier(
        classifier_type=classifier_type,  # type: ignore
        model_path=config.get('model.classifier.model_path'),  # type: ignore
        input_size=tuple(config.get('model.classifier.input_size', [128, 128])),  # type: ignore
        threshold=config.get('model.classifier.threshold', 0.6),  # type: ignore
        device=device,  # type: ignore
        aspect_ratio_threshold=config.get('heuristic.aspect_ratio_threshold', 1.5),  # type: ignore
        stationary_frames=config.get('heuristic.stationary_frames', 8),  # type: ignore
        movement_threshold=config.get('heuristic.movement_threshold', 0.05),  # type: ignore
        enable_posture_check=config.get('heuristic.enable_posture_check', True),  # type: ignore
        enable_movement_check=config.get('heuristic.enable_movement_check', True)  # type: ignore
    )
    
    # Initialize pipeline
    print("Initializing pipeline...")
    display_enabled = args.display and not args.no_display
    
    pipeline = DroneRescuePipeline(
        detector=detector,
        classifier=classifier,
        use_tracking=True,
        display=display_enabled,
        save_frames=config.get('output.save_frames', False),  # type: ignore
        save_path=config.get('output.save_path', 'output/frames'),  # type: ignore
        json_output=config.get('output.json_output', True),  # type: ignore
        json_path=config.get('output.json_path', 'output/detections.json'),  # type: ignore
        bbox_color=tuple(config.get('output.bbox_color', [0, 255, 0])),  # type: ignore
        bbox_needs_help_color=tuple(config.get('output.bbox_needs_help_color', [0, 0, 255])),  # type: ignore
        bbox_thickness=config.get('output.bbox_thickness', 2)  # type: ignore
    )
    
    # Setup video writer if needed
    video_writer = None
    if args.save_video:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # type: ignore
        video_writer = cv2.VideoWriter(args.save_video, fourcc, fps, (frame_width, frame_height))
        print(f"Saving video to: {args.save_video}")
    
    print("\n" + "="*60)
    print("AI Drone Rescue - Laptop Mode")
    print("="*60)
    print(f"Detector: {detector.model_variant} on {detector.device}")
    print(f"Classifier: {classifier_type}")
    print(f"Display: {display_enabled}")
    print("Press 'q' to quit, 's' to show statistics")
    print("="*60 + "\n")
    
    # Main processing loop
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("End of video stream or error reading frame")
                break
            
            # Process frame
            annotated_frame, results = pipeline.process_frame(frame)
            
            # Display
            if display_enabled:
                key = display_frame(annotated_frame, "Drone Rescue - Laptop Mode", 1)
                
                if key == ord('q'):
                    print("\nQuitting...")
                    break
                elif key == ord('s'):
                    stats = pipeline.get_statistics()
                    print("\n" + "="*60)
                    print("Statistics:")
                    for k, v in stats.items():
                        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")
                    print("="*60 + "\n")
            
            # Save video
            if video_writer:
                video_writer.write(annotated_frame)
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        # Cleanup
        print("\nCleaning up...")
        cap.release()
        if video_writer:
            video_writer.release()
        cv2.destroyAllWindows()
        
        # Print final statistics
        stats = pipeline.get_statistics()
        print("\n" + "="*60)
        print("Final Statistics:")
        print("="*60)
        for k, v in stats.items():
            print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")
        print("="*60)
        
        print("\nDone!")


if __name__ == "__main__":
    main()
