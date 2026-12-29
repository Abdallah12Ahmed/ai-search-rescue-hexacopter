"""
Export YOLOv8 to TensorRT
Converts YOLOv8 model to TensorRT engine for Jetson Nano
"""

import argparse
from pathlib import Path
from ultralytics.models.yolo import YOLO


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Export YOLOv8 to TensorRT")
    
    parser.add_argument(
        '--model',
        type=str,
        default='yolov8x.pt',
        help='YOLOv8 model path or variant name'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='models/yolov8x.engine',
        help='Output TensorRT engine path'
    )
    
    parser.add_argument(
        '--imgsz',
        type=int,
        default=640,
        help='Input image size'
    )
    
    parser.add_argument(
        '--fp16',
        action='store_true',
        help='Use FP16 precision'
    )
    
    parser.add_argument(
        '--device',
        type=int,
        default=0,
        help='CUDA device ID'
    )
    
    return parser.parse_args()


def main():
    """Main export function"""
    args = parse_args()
    
    # Create output directory
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading YOLOv8 model: {args.model}")
    model = YOLO(args.model)
    
    print(f"\nExporting to TensorRT engine...")
    print(f"  Image size: {args.imgsz}")
    print(f"  FP16: {args.fp16}")
    print(f"  Device: {args.device}")
    
    # Export to TensorRT
    try:
        model.export(
            format='engine',
            imgsz=args.imgsz,
            half=args.fp16,
            device=args.device,
            workspace=4,  # 4GB workspace
            verbose=True
        )
        
        print(f"\nExport successful!")
        print(f"Engine saved to: {args.output}")
        
    except Exception as e:
        print(f"\nExport failed: {e}")
        print("\nNote: TensorRT export requires:")
        print("  1. NVIDIA GPU with CUDA")
        print("  2. TensorRT installed")
        print("  3. Run on the target device (Jetson Nano) for best compatibility")


if __name__ == "__main__":
    main()
