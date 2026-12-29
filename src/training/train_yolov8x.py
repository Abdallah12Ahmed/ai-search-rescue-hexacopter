"""
YOLOv8x Training Script - Optimized for Maximum Accuracy
Person Detection on VisDrone Dataset

This script implements best practices for YOLOv8x training:
- Optimal hyperparameters for person detection
- Automatic batch size selection
- Advanced augmentation strategies
- GPU enforcement
- Comprehensive logging
"""

import os
import sys
from pathlib import Path
import torch
import yaml
from ultralytics import YOLO
from datetime import datetime
import json

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class YOLOv8xTrainer:
    """YOLOv8x Training Manager"""
    
    def __init__(self, dataset_yaml: str = "configs/visdrone.yaml", resume_from: str = None):
        """
        Initialize trainer
        
        Args:
            dataset_yaml: Path to dataset configuration file
            resume_from: Path to checkpoint to resume from (e.g., epoch 50 checkpoint)
        """
        self.dataset_yaml = dataset_yaml
        self.project_root = PROJECT_ROOT
        self.model_path = self.project_root / "models" / "yolov8x.pt"
        self.results_dir = self.project_root / "results" / "training"
        self.resume_from = resume_from
        
        # Verify GPU availability
        self._check_gpu()
        
        # Verify dataset
        self._verify_dataset()
    
    def _check_gpu(self):
        """Verify CUDA/GPU availability"""
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available! This project requires GPU for training.\n"
                "Please ensure you have:\n"
                "1. NVIDIA GPU installed\n"
                "2. CUDA toolkit installed\n"
                "3. PyTorch with CUDA support installed"
            )
        
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        
        print("="*70)
        print("GPU Configuration")
        print("="*70)
        print(f"GPU: {gpu_name}")
        print(f"Memory: {gpu_memory:.1f} GB")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"PyTorch Version: {torch.__version__}")
        print("="*70)
        
        # Warn if GPU memory is low
        if gpu_memory < 8:
            print("\n⚠️  WARNING: GPU memory < 8GB may cause training issues")
            print("   Consider reducing batch size or using a smaller model")
        elif gpu_memory < 11:
            print("\n⚠️  NOTE: For optimal YOLOv8x training, >=11GB GPU memory recommended")
    
    def _verify_dataset(self):
        """Verify dataset configuration and files"""
        dataset_path = self.project_root / self.dataset_yaml
        
        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset configuration not found: {dataset_path}\n"
                f"Please create {self.dataset_yaml} with your dataset configuration"
            )
        
        # Load and verify dataset config
        with open(dataset_path, 'r') as f:
            config = yaml.safe_load(f)
        
        required_keys = ['path', 'train', 'val', 'names', 'nc']
        missing_keys = [key for key in required_keys if key not in config]
        
        if missing_keys:
            raise ValueError(
                f"Dataset config missing required keys: {missing_keys}\n"
                f"Required keys: {required_keys}"
            )
        
        print("\n" + "="*70)
        print("Dataset Configuration")
        print("="*70)
        print(f"Dataset: {config.get('path', 'N/A')}")
        print(f"Classes: {config.get('nc', 0)}")
        print(f"Class Names: {config.get('names', [])}")
        print("="*70)
    
    def get_optimal_hyperparameters(self):
        """
        Get optimal hyperparameters for YOLOv8x training
        
        OPTIMIZED FOR MAXIMUM ACCURACY:
        - SGD optimizer with momentum (better convergence for detection)
        - Extended epochs (100 total - continuing from epoch 50)
        - Strong augmentation for aerial imagery
        - Cosine LR scheduler with warmup
        - FP16 mixed precision for speed
        - Optimized for VisDrone aerial person detection
        """
        return {
            # Model & Data
            'data': str(self.project_root / self.dataset_yaml),
            'imgsz': 640,
            'epochs': 100,  # FIXED: Total 100 epochs (continuing from 50)
            'batch': -1,  # Auto batch size based on GPU memory
            'device': 0,  # GPU 0
            
            # Optimizer - SGD performs better than AdamW for YOLO
            'optimizer': 'SGD',
            'lr0': 0.01,  # Initial learning rate (SGD optimal)
            'lrf': 0.01,  # Final learning rate (lr0 * lrf = 0.0001)
            'momentum': 0.937,  # SGD momentum
            'weight_decay': 0.0005,  # L2 regularization
            'warmup_epochs': 3.0,  # Warmup for stable start
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            
            # Loss weights (optimized for person detection)
            'box': 7.5,  # Bounding box loss weight
            'cls': 0.5,  # Classification loss weight
            'dfl': 1.5,  # Distribution focal loss weight
            
            # Augmentation (strong for aerial imagery)
            'hsv_h': 0.015,  # HSV-Hue augmentation (lighting variations)
            'hsv_s': 0.7,    # HSV-Saturation augmentation
            'hsv_v': 0.4,    # HSV-Value augmentation
            'degrees': 0.0,  # Rotation (disabled - aerial view is consistent)
            'translate': 0.1,  # Translation augmentation
            'scale': 0.5,    # Scale augmentation (important for varying altitudes)
            'shear': 0.0,    # Shear (disabled for aerial)
            'perspective': 0.0,  # Perspective (disabled for aerial)
            'flipud': 0.5,   # Vertical flip (valid for aerial)
            'fliplr': 0.5,   # Horizontal flip (valid for aerial)
            'mosaic': 1.0,   # Mosaic augmentation (strong regularization)
            'mixup': 0.15,   # Mixup augmentation (reduced for stability)
            'copy_paste': 0.0,  # Copy-paste (disabled)
            
            # Training settings
            'cos_lr': True,  # Cosine learning rate scheduler
            'close_mosaic': 10,  # Disable mosaic in last 10 epochs for fine-tuning
            'patience': 50,  # Early stopping patience
            'save': True,
            'save_period': 10,  # Save checkpoint every 10 epochs
            'cache': False,  # Don't cache (large dataset)
            'workers': 8,  # DataLoader workers
            'project': str(self.results_dir),
            'name': f'yolov8x_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
            'exist_ok': True,
            'pretrained': True,  # Use COCO pretrained weights
            'verbose': True,
            'seed': 42,  # Reproducibility
            'deterministic': True,
            'single_cls': False,
            'rect': False,  # Rectangular training (disabled for consistency)
            'resume': False,
            'amp': True,  # Automatic Mixed Precision (FP16) - 2x faster training
            'fraction': 1.0,  # Use 100% of dataset
            'plots': True,  # Generate training plots
        }
    
    def train(self, custom_params: dict = None):
        """
        Train YOLOv8x model
        
        Args:
            custom_params: Optional custom parameters to override defaults
        """
        print("\n" + "="*70)
        print("Starting YOLOv8x Training")
        print("="*70)
        
        # Get hyperparameters
        params = self.get_optimal_hyperparameters()
        
        # Override with custom parameters
        if custom_params:
            params.update(custom_params)
        
        # Print training configuration
        print("\nTraining Configuration:")
        print("-" * 70)
        for key, value in params.items():
            print(f"  {key:20s}: {value}")
        print("-" * 70)
        
        # Load model - either from checkpoint or base model
        if self.resume_from:
            print(f"\n🔄 Resuming training from checkpoint: {self.resume_from}")
            checkpoint_path = Path(self.resume_from)
            
            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found: {checkpoint_path}\n"
                    f"Please provide a valid checkpoint path (e.g., epoch50.pt)"
                )
            
            model = YOLO(str(checkpoint_path))
            print(f"✓ Loaded checkpoint from {checkpoint_path}")
            print("✓ Training will continue from this checkpoint")
            
        else:
            print(f"\nLoading YOLOv8x model from {self.model_path}...")
            
            if not self.model_path.exists():
                print("Model not found locally, downloading from Ultralytics...")
                model = YOLO('yolov8x.pt')
                # Save to models directory
                self.model_path.parent.mkdir(exist_ok=True, parents=True)
                import shutil
                if Path('yolov8x.pt').exists():
                    shutil.move('yolov8x.pt', self.model_path)
            else:
                model = YOLO(str(self.model_path))
            
            print("✓ Model loaded successfully")
        
        # Train
        print("\n" + "="*70)
        print("Training Started")
        print("="*70)
        
        try:
            results = model.train(**params)
            
            print("\n" + "="*70)
            print("Training Completed Successfully!")
            print("="*70)
            
            # Save training summary
            self._save_training_summary(params, results)
            
            return results
            
        except Exception as e:
            print("\n" + "="*70)
            print("Training Failed!")
            print("="*70)
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def _save_training_summary(self, params, results):
        """Save training summary to JSON"""
        summary_path = self.results_dir / "training_summary.json"
        
        # Extract metrics from results if available
        metrics = {}
        if hasattr(results, 'results_dict'):
            metrics = results.results_dict
        
        summary = {
            'timestamp': datetime.now().isoformat(),
            'model': 'yolov8x',
            'dataset': str(self.dataset_yaml),
            'hyperparameters': {k: str(v) for k, v in params.items()},
            'gpu': {
                'name': torch.cuda.get_device_name(0),
                'memory_gb': torch.cuda.get_device_properties(0).total_memory / (1024**3)
            },
            'metrics': metrics
        }
        
        summary_path.parent.mkdir(exist_ok=True, parents=True)
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n✓ Training summary saved to: {summary_path}")
    
    def validate_model(self, model_path: str = None):
        """
        Validate trained model on validation set
        
        Args:
            model_path: Path to model weights (default: best.pt from last training)
        """
        print("\n" + "="*70)
        print("Model Validation")
        print("="*70)
        
        if model_path is None:
            # Find latest training run
            runs = sorted(self.results_dir.glob('yolov8x_*'))
            if not runs:
                print("No training runs found!")
                return
            
            latest_run = runs[-1]
            model_path = latest_run / 'weights' / 'best.pt'
        
        if not Path(model_path).exists():
            print(f"Model not found: {model_path}")
            return
        
        print(f"Loading model: {model_path}")
        model = YOLO(str(model_path))
        
        # Run validation
        print("\nRunning validation...")
        metrics = model.val(
            data=str(self.project_root / self.dataset_yaml),
            imgsz=640,
            batch=16,
            device=0,
            plots=True,
            save_json=True,
            verbose=True
        )
        
        # Print results
        print("\n" + "="*70)
        print("Validation Results")
        print("="*70)
        print(f"mAP50: {metrics.box.map50:.4f}")
        print(f"mAP50-95: {metrics.box.map:.4f}")
        print(f"Precision: {metrics.box.mp:.4f}")
        print(f"Recall: {metrics.box.mr:.4f}")
        print("="*70)
        
        return metrics


def main():
    """Main training function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Train YOLOv8x on VisDrone dataset")
    parser.add_argument('--dataset', type=str, default='configs/visdrone.yaml',
                       help='Path to dataset YAML file')
    parser.add_argument('--resume-from', type=str, default=None,
                       help='Path to checkpoint to resume from (e.g., models/epoch50.pt)')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs (overrides default)')
    parser.add_argument('--batch', type=int, default=None,
                       help='Batch size (overrides auto)')
    parser.add_argument('--imgsz', type=int, default=None,
                       help='Image size (overrides default 640)')
    parser.add_argument('--validate', action='store_true',
                       help='Run validation after training')
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = YOLOv8xTrainer(dataset_yaml=args.dataset, resume_from=args.resume_from)
    
    # Prepare custom parameters
    custom_params = {}
    if args.epochs:
        custom_params['epochs'] = args.epochs
    if args.batch:
        custom_params['batch'] = args.batch
    if args.imgsz:
        custom_params['imgsz'] = args.imgsz
    
    # Train model
    results = trainer.train(custom_params=custom_params)
    
    print("\n" + "="*70)
    print("Training Complete!")
    print("="*70)
    
    # Run validation if requested
    if args.validate:
        trainer.validate_model()
    
    print("\nNext steps:")
    print("1. Check results in: results/training/")
    print("2. Best model saved as: results/training/<run_name>/weights/best.pt")
    print("3. Run validation: python src/training/train_yolov8x.py --validate")
    # Updated: detect_realtime.py does not exist; use the laptop pipeline.
    print("4. Run inference: python src/laptop/run_local.py --source 0")


if __name__ == "__main__":
    main()
