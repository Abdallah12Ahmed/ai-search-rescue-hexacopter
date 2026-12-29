"""
Optimized YOLOv8 Training Script for Person/Fallen Person Detection
"""
import os
import sys
from pathlib import Path
import json
from ultralytics import YOLO
import torch

def main():
    """Main training function"""
    print("Starting optimized YOLOv8 training...")
    
    # Determine model variant based on GPU memory
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
        print(f"Available GPU memory: {gpu_memory:.1f} GB")
        
        # Always use yolov8x for best accuracy, fallback only if absolutely necessary
        model_variant = "yolov8x.pt"
        batch_size = 16
        
        # Fallback logic if GPU memory is insufficient
        if gpu_memory < 8:
            print("Warning: Low GPU memory, consider using yolov8m for training")
        elif gpu_memory < 11:
            print("Note: For optimal performance with yolov8x, >=11GB GPU memory is recommended")
    else:
        print("CUDA not available, using yolov8m with CPU")
        model_variant = "yolov8m.pt"
        batch_size = 8
    
    print(f"Using model: {model_variant}")
    
    # Create artifacts directory
    artifacts_dir = Path("../artifacts/yolo_training")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if data.yaml exists
    data_yaml = "../dataset/data.yaml"
    if not os.path.exists(data_yaml):
        print(f"ERROR: {data_yaml} not found")
        sys.exit(1)
    
    # Load model
    try:
        model = YOLO(model_variant)
        print(f"Loaded model: {model_variant}")
    except Exception as e:
        print(f"ERROR: Failed to load model: {e}")
        sys.exit(1)
    
    # Training hyperparameters
    training_params = {
        'data': data_yaml,
        'imgsz': 640,
        'epochs': 150,
        'batch': batch_size,
        'lr0': 0.002,
        'lrf': 0.01,
        'warmup_epochs': 3,
        'optimizer': 'SGD',
        'momentum': 0.937,
        'dropout': 0.0,
        'augment': True,
        'mosaic': 1.0,
        'mixup': 0.2,
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'flipud': 0.0,
        'fliplr': 0.5,
        'degrees': 15.0,
        'translate': 0.1,
        'scale': 0.5,
        'shear': 0.0,
        'perspective': 0.001,
        'blur': 0.01,
        'motion_blur': 0.01,
        'patience': 8,  # Early stopping patience
        'project': str(artifacts_dir),
        'name': 'yolo_training_run',
        'exist_ok': True,
        'save_period': 10,  # Save checkpoint every 10 epochs
        'verbose': True
    }
    
    print("Training parameters:")
    for key, value in training_params.items():
        print(f"  {key}: {value}")
    
    # Train the model
    print("Starting training...")
    try:
        results = model.train(**training_params)
        print("Training completed successfully!")
    except Exception as e:
        print(f"ERROR: Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Save training history
    try:
        # Get the latest run directory
        run_dirs = list(artifacts_dir.glob("yolo_training_run*"))
        if run_dirs:
            latest_run = sorted(run_dirs, key=lambda x: x.stat().st_mtime)[-1]
            
            # Copy best model to artifacts directory
            best_model_src = latest_run / "weights" / "best.pt"
            best_model_dst = artifacts_dir / "best.pt"
            if best_model_src.exists():
                import shutil
                shutil.copy2(best_model_src, best_model_dst)
                print(f"Copied best model to: {best_model_dst}")
            
            # Save training history
            history_file = artifacts_dir / "train_history.json"
            history_data = {
                "training_params": training_params,
                "final_metrics": {}
            }
            
            # Try to extract metrics if available
            try:
                with open(latest_run / "results.csv", "r") as f:
                    lines = f.readlines()
                    if len(lines) > 1:
                        headers = lines[0].strip().split(",")
                        values = lines[-1].strip().split(",")
                        history_data["final_metrics"] = dict(zip(headers, values))
            except Exception as e:
                print(f"Could not extract training metrics: {e}")
            
            with open(history_file, "w") as f:
                json.dump(history_data, f, indent=2)
            print(f"Training history saved to: {history_file}")
    except Exception as e:
        print(f"WARNING: Could not save training artifacts: {e}")

if __name__ == "__main__":
    main()