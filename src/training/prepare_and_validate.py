"""
Complete Dataset Preparation and Validation Pipeline

This script:
1. Checks if dataset is prepared
2. Runs preparation if needed
3. Validates dataset quality
4. Cleans corrupted files
5. Generates comprehensive report
6. Confirms readiness for training
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.prepare_visdrone import VisDroneConverter
from src.training.validate_dataset import DatasetValidator


def check_dataset_prepared(dataset_path: Path) -> dict:
    """
    Check if dataset is already prepared
    
    Returns:
        dict with status information
    """
    status = {
        'train_images': 0,
        'train_labels': 0,
        'val_images': 0,
        'val_labels': 0,
        'prepared': False
    }
    
    # Check train split
    train_images = dataset_path / 'images' / 'train'
    train_labels = dataset_path / 'labels' / 'train'
    
    if train_images.exists():
        status['train_images'] = len(list(train_images.glob('*.jpg'))) + len(list(train_images.glob('*.png')))
    
    if train_labels.exists():
        status['train_labels'] = len(list(train_labels.glob('*.txt')))
    
    # Check val split
    val_images = dataset_path / 'images' / 'val'
    val_labels = dataset_path / 'labels' / 'val'
    
    if val_images.exists():
        status['val_images'] = len(list(val_images.glob('*.jpg'))) + len(list(val_images.glob('*.png')))
    
    if val_labels.exists():
        status['val_labels'] = len(list(val_labels.glob('*.txt')))
    
    # Dataset is prepared if we have both train and val splits with data
    status['prepared'] = (
        status['train_images'] > 0 and 
        status['train_labels'] > 0 and
        status['val_images'] > 0 and 
        status['val_labels'] > 0
    )
    
    return status


def main():
    """Main preparation and validation pipeline"""
    print("="*70)
    print("YOLOv8x Training - Dataset Preparation & Validation Pipeline")
    print("="*70)
    
    dataset_path = PROJECT_ROOT / 'datasets' / 'VisDrone'
    
    # Step 1: Check if dataset is prepared
    print("\n[Step 1/4] Checking dataset status...")
    print("-" * 70)
    
    status = check_dataset_prepared(dataset_path)
    
    print(f"Train images: {status['train_images']}")
    print(f"Train labels: {status['train_labels']}")
    print(f"Val images: {status['val_images']}")
    print(f"Val labels: {status['val_labels']}")
    
    if status['prepared']:
        print("\n✓ Dataset is already prepared!")
    else:
        print("\n⚠️  Dataset not fully prepared")
        
        # Check if raw data exists
        raw_train = dataset_path / 'VisDrone2019-DET-train'
        raw_val = dataset_path / 'VisDrone2019-DET-val'
        
        if not raw_train.exists() or not raw_val.exists():
            print("\n❌ ERROR: Raw VisDrone dataset not found!")
            print("\nPlease download VisDrone dataset:")
            print("1. Visit: http://aiskyeye.com/download/object-detection-2/")
            print("2. Download: VisDrone2019-DET-train.zip")
            print("3. Download: VisDrone2019-DET-val.zip")
            print(f"4. Extract to: {dataset_path}")
            return
        
        # Step 2: Prepare dataset
        print("\n[Step 2/4] Preparing dataset...")
        print("-" * 70)
        
        converter = VisDroneConverter()
        converter.convert_all()
        
        # Recheck status
        status = check_dataset_prepared(dataset_path)
        
        if not status['prepared']:
            print("\n❌ ERROR: Dataset preparation failed!")
            return
        
        print("\n✓ Dataset preparation complete!")
    
    # Step 3: Validate dataset
    print("\n[Step 3/4] Validating dataset quality...")
    print("-" * 70)
    
    validator = DatasetValidator('configs/visdrone.yaml')
    validator.validate_all()
    validator.print_statistics()
    validator.save_report()
    
    # Step 4: Clean dataset
    print("\n[Step 4/4] Cleaning dataset...")
    print("-" * 70)
    
    if validator.stats['corrupted_images'] or validator.stats['issues']:
        print("\n⚠️  Found issues in dataset")
        
        response = input("\nRemove corrupted files? (y/n): ")
        if response.lower() == 'y':
            validator.clean_dataset(remove_corrupted=True, remove_empty=False)
            print("\n✓ Dataset cleaned!")
        else:
            print("\n⚠️  Corrupted files not removed - may cause training issues")
    else:
        print("\n✓ No issues found - dataset is clean!")
    
    # Final summary
    print("\n" + "="*70)
    print("Dataset Ready for Training!")
    print("="*70)
    
    print(f"\nDataset Statistics:")
    print(f"  Train images: {status['train_images']}")
    print(f"  Val images: {status['val_images']}")
    print(f"  Total annotations: {validator.stats['total_labels']}")
    
    print("\nNext step:")
    print("  python src/training/train_yolov8x.py")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
