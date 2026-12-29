"""
Run Jetson Nano Mode
Optimized inference using TensorRT engine
"""

import argparse
import cv2
import sys
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.common.config_loader import ConfigLoader
from src.common.classifier import NeedsHelpClassifier
from src.common.pipeline import DroneRescuePipeline
from src.common.utils import display_frame
from typing import Any

# TensorRT support (optional - requires pycuda and tensorrt)
trt: Any = None
cuda: Any = None
TRT_AVAILABLE = False

try:
    import pycuda.driver as cuda  # type: ignore
    import pycuda.autoinit  # type: ignore # noqa: F401
    import tensorrt as trt  # type: ignore
    TRT_AVAILABLE = True
except ImportError:
    print("Warning: TensorRT not available. Install pycuda and tensorrt for TensorRT support.")


class TensorRTDetector:
    """YOLOv8 detector using TensorRT engine"""
    
    def __init__(self, engine_path: str, conf_threshold: float = 0.5):
        """
        Initialize TensorRT detector
        
        Args:
            engine_path: Path to TensorRT engine file
            conf_threshold: Confidence threshold
        """
        if not TRT_AVAILABLE:
            raise RuntimeError("TensorRT not available. Please install pycuda and tensorrt.")
        
        self.engine_path = engine_path
        self.conf_threshold = conf_threshold
        self.person_class_id = 0
        
        # Load engine
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        
        with open(engine_path, 'rb') as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        
        self.context = self.engine.create_execution_context()
        
        # Allocate buffers
        self.inputs, self.outputs, self.bindings = self._allocate_buffers()
        
        print(f"Loaded TensorRT engine from {engine_path}")
    
    def _allocate_buffers(self):
        """Allocate input/output buffers"""
        inputs = []
        outputs = []
        bindings = []
        
        for i in range(self.engine.num_bindings):
            size = trt.volume(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            
            # Allocate host and device buffers
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            bindings.append(int(device_mem))
            
            if self.engine.binding_is_input(i):
                inputs.append({'host': host_mem, 'device': device_mem})
            else:
                outputs.append({'host': host_mem, 'device': device_mem})
        
        return inputs, outputs, bindings
    
    def detect(self, frame: np.ndarray):
        """
        Run detection on frame
        
        Args:
            frame: Input frame (BGR)
            
        Returns:
            List of detections
        """
        # Preprocess
        input_tensor = self._preprocess(frame)
        
        # Copy to device
        np.copyto(self.inputs[0]['host'], input_tensor.ravel())
        cuda.memcpy_htod(self.inputs[0]['device'], self.inputs[0]['host'])
        
        # Run inference
        self.context.execute_v2(bindings=self.bindings)
        
        # Copy back to host
        cuda.memcpy_dtoh(self.outputs[0]['host'], self.outputs[0]['device'])
        
        # Postprocess
        detections = self._postprocess(self.outputs[0]['host'], frame.shape[:2])
        
        return detections
    
    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Preprocess frame for inference"""
        # Resize to 640x640
        resized = cv2.resize(frame, (640, 640))
        
        # Convert to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize
        normalized = rgb.astype(np.float32) / 255.0
        
        # Transpose to CHW
        transposed = np.transpose(normalized, (2, 0, 1))
        
        # Add batch dimension
        batched = np.expand_dims(transposed, axis=0)
        
        return batched.astype(np.float32)
    
    def _postprocess(self, output: np.ndarray, original_shape: tuple):
        """Postprocess network output"""
        # This is a simplified version - actual implementation depends on model output format
        # For YOLOv8, outputs are typically [batch, num_boxes, 85] where 85 = x, y, w, h, conf + 80 classes
        
        detections = []
        
        # Parse output (simplified - needs actual YOLOv8 output parsing)
        # This would need to be adapted based on your specific TensorRT engine output format
        
        return detections


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="AI Drone Rescue - Jetson Nano Mode")
    
    parser.add_argument(
        '--engine',
        type=str,
        required=True,
        help='Path to TensorRT engine file'
    )
    
    parser.add_argument(
        '--camera',
        type=str,
        default='/dev/video0',
        help='Camera device path'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--fallback-cpu',
        action='store_true',
        help='Fallback to CPU-based YOLOv8 if TensorRT not available'
    )
    
    return parser.parse_args()


def main():
    """Main execution function"""
    args = parse_args()
    
    # Load configuration
    print("Loading configuration...")
    config = ConfigLoader(args.config)
    
    # Initialize camera
    print(f"Opening camera: {args.camera}")
    
    # Try to parse as integer (for /dev/video0 -> 0)
    camera_source = args.camera
    if camera_source.startswith('/dev/video'):
        try:
            camera_source = int(camera_source.replace('/dev/video', ''))
        except:
            pass
    
    cap = cv2.VideoCapture(camera_source)
    
    if not cap.isOpened():
        print(f"Error: Could not open camera {args.camera}")
        sys.exit(1)
    
    # Get camera properties
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Camera properties: {frame_width}x{frame_height} @ {fps} FPS")
    
    # Initialize detector
    print("Initializing detector...")
    
    if TRT_AVAILABLE and not args.fallback_cpu:
        try:
            conf_val = config.get('model.yolo.conf_threshold', 0.5)
            detector = TensorRTDetector(
                engine_path=args.engine,
                conf_threshold=float(conf_val) if conf_val is not None else 0.5  # type: ignore
            )
            print("Using TensorRT engine")
        except Exception as e:
            print(f"Failed to load TensorRT engine: {e}")
            if args.fallback_cpu:
                print("Falling back to CPU-based YOLOv8...")
                from src.common.detector import PersonDetector
                conf_val = config.get('model.yolo.conf_threshold', 0.5)
                detector = PersonDetector(
                    model_variant='yolov8x',
                    conf_threshold=float(conf_val) if conf_val is not None else 0.5,  # type: ignore
                    device='cpu'
                )
            else:
                sys.exit(1)
    else:
        print("TensorRT not available, using CPU-based YOLOv8...")
        from src.common.detector import PersonDetector
        conf_val = config.get('model.yolo.conf_threshold', 0.5)
        detector = PersonDetector(
            model_variant='yolov8x',
            conf_threshold=float(conf_val) if conf_val is not None else 0.5,  # type: ignore
            device='cpu'
        )
    
    # Initialize classifier
    print("Initializing classifier...")
    threshold_val = config.get('model.classifier.threshold', 0.6)
    aspect_val = config.get('heuristic.aspect_ratio_threshold', 1.5)
    frames_val = config.get('heuristic.stationary_frames', 8)
    movement_val = config.get('heuristic.movement_threshold', 0.05)
    
    classifier = NeedsHelpClassifier(
        classifier_type='heuristic',  # Use heuristic for Jetson performance
        threshold=float(threshold_val) if threshold_val is not None else 0.6,  # type: ignore
        device='cpu',
        aspect_ratio_threshold=float(aspect_val) if aspect_val is not None else 1.5,  # type: ignore
        stationary_frames=int(frames_val) if frames_val is not None else 8,  # type: ignore
        movement_threshold=float(movement_val) if movement_val is not None else 0.05  # type: ignore
    )
    
    # Initialize pipeline
    print("Initializing pipeline...")
    pipeline = DroneRescuePipeline(
        detector=detector,  # type: ignore
        classifier=classifier,
        use_tracking=True,
        display=True,
        save_frames=False,
        json_output=config.get('output.json_output', True),  # type: ignore
        json_path=config.get('output.json_path', 'output/detections_jetson.json'),  # type: ignore
        bbox_color=tuple(config.get('output.bbox_color', [0, 255, 0])),  # type: ignore
        bbox_needs_help_color=tuple(config.get('output.bbox_needs_help_color', [0, 0, 255])),  # type: ignore
        bbox_thickness=config.get('output.bbox_thickness', 2)  # type: ignore
    )
    
    print("\n" + "="*60)
    print("AI Drone Rescue - Jetson Nano Mode")
    print("="*60)
    print("Press 'q' to quit, 's' to show statistics")
    print("="*60 + "\n")
    
    # Main processing loop
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Error reading frame")
                break
            
            # Process frame
            annotated_frame, results = pipeline.process_frame(frame)
            
            # Display
            key = display_frame(annotated_frame, "Drone Rescue - Jetson Nano", 1)
            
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
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        # Cleanup
        print("\nCleaning up...")
        cap.release()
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
