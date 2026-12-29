"""
Dataset Validation and Statistics Script

This script:
1. Validates all images and labels
2. Removes corrupted files
3. Generates comprehensive statistics
4. Checks for missing/empty labels
5. Analyzes class distribution
"""

import os
import sys
from pathlib import Path
import yaml
import cv2
import numpy as np
from tqdm import tqdm
import json
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class DatasetValidator:
    """Validate and analyze YOLO dataset"""
    
    def __init__(self, dataset_yaml: str):
        """
        Initialize validator
        
        Args:
            dataset_yaml: Path to dataset YAML file
        """
        self.dataset_yaml = PROJECT_ROOT / dataset_yaml
        self.load_config()
        
        self.stats = {
            'total_images': 0,
            'valid_images': 0,
            'corrupted_images': [],
            'total_labels': 0,
            'empty_labels': [],
            'missing_labels': [],
            'class_distribution': Counter(),
            'bbox_stats': defaultdict(list),
            'image_sizes': [],
            'issues': []
        }
    
    def load_config(self):
        """Load dataset configuration"""
        if not self.dataset_yaml.exists():
            raise FileNotFoundError(f"Dataset config not found: {self.dataset_yaml}")
        
        with open(self.dataset_yaml, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.dataset_path = PROJECT_ROOT / self.config['path']
        self.class_names = self.config['names']
        self.num_classes = self.config['nc']
        
        print("="*70)
        print("Dataset Configuration")
        print("="*70)
        print(f"Path: {self.dataset_path}")
        print(f"Classes: {self.num_classes}")
        print(f"Names: {self.class_names}")
        print("="*70)
    
    def validate_image(self, image_path: Path) -> bool:
        """
        Validate single image
        
        Returns:
            True if valid, False if corrupted
        """
        try:
            img = cv2.imread(str(image_path))
            if img is None:
                return False
            
            h, w = img.shape[:2]
            if h == 0 or w == 0:
                return False
            
            self.stats['image_sizes'].append((w, h))
            return True
            
        except Exception as e:
            return False
    
    def validate_label(self, label_path: Path, image_shape: tuple) -> dict:
        """
        Validate single label file
        
        Args:
            label_path: Path to label file
            image_shape: (width, height) of corresponding image
            
        Returns:
            Dictionary with validation results
        """
        result = {
            'valid': True,
            'num_objects': 0,
            'classes': [],
            'issues': []
        }
        
        if not label_path.exists():
            result['valid'] = False
            result['issues'].append('missing')
            return result
        
        try:
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            if len(lines) == 0:
                result['issues'].append('empty')
                return result
            
            w, h = image_shape
            
            for line_num, line in enumerate(lines, 1):
                parts = line.strip().split()
                
                if len(parts) < 5:
                    result['issues'].append(f'line {line_num}: invalid format')
                    continue
                
                try:
                    cls = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    
                    # Validate class
                    if cls < 0 or cls >= self.num_classes:
                        result['issues'].append(f'line {line_num}: invalid class {cls}')
                        continue
                    
                    # Validate coordinates (should be normalized 0-1)
                    if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and
                            0 < width <= 1 and 0 < height <= 1):
                        result['issues'].append(f'line {line_num}: invalid coordinates')
                        continue
                    
                    # Valid annotation
                    result['num_objects'] += 1
                    result['classes'].append(cls)
                    
                    # Store bbox statistics
                    self.stats['bbox_stats']['width'].append(width * w)
                    self.stats['bbox_stats']['height'].append(height * h)
                    self.stats['bbox_stats']['area'].append(width * height * w * h)
                    self.stats['bbox_stats']['aspect_ratio'].append(width / height if height > 0 else 0)
                    
                except ValueError as e:
                    result['issues'].append(f'line {line_num}: parse error')
            
            return result
            
        except Exception as e:
            result['valid'] = False
            result['issues'].append(f'read error: {str(e)}')
            return result
    
    def validate_split(self, split: str):
        """
        Validate a dataset split (train/val/test)
        
        Args:
            split: 'train', 'val', or 'test'
        """
        print(f"\nValidating {split} split...")
        print("-" * 70)
        
        # Get paths
        images_dir = self.dataset_path / self.config[split].replace('images/', 'images/')
        labels_dir = self.dataset_path / self.config[split].replace('images/', 'labels/')
        
        if not images_dir.exists():
            print(f"⚠️  Images directory not found: {images_dir}")
            return
        
        if not labels_dir.exists():
            print(f"⚠️  Labels directory not found: {labels_dir}")
            return
        
        # Get all images
        image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
        
        print(f"Found {len(image_files)} images")
        
        # Validate each image and label
        for image_path in tqdm(image_files, desc=f"Validating {split}"):
            self.stats['total_images'] += 1
            
            # Validate image
            if not self.validate_image(image_path):
                self.stats['corrupted_images'].append(str(image_path))
                continue
            
            self.stats['valid_images'] += 1
            
            # Get corresponding label
            label_path = labels_dir / (image_path.stem + '.txt')
            
            # Get image shape
            img = cv2.imread(str(image_path))
            image_shape = (img.shape[1], img.shape[0])
            
            # Validate label
            label_result = self.validate_label(label_path, image_shape)
            
            if not label_result['valid']:
                if 'missing' in label_result['issues']:
                    self.stats['missing_labels'].append(str(image_path))
                else:
                    self.stats['issues'].append({
                        'image': str(image_path),
                        'issues': label_result['issues']
                    })
            
            if label_result['num_objects'] == 0:
                self.stats['empty_labels'].append(str(image_path))
            else:
                self.stats['total_labels'] += label_result['num_objects']
                self.stats['class_distribution'].update(label_result['classes'])
    
    def validate_all(self):
        """Validate all dataset splits"""
        print("\n" + "="*70)
        print("Dataset Validation")
        print("="*70)
        
        for split in ['train', 'val']:
            if split in self.config:
                self.validate_split(split)
        
        if 'test' in self.config:
            self.validate_split('test')
    
    def print_statistics(self):
        """Print dataset statistics"""
        print("\n" + "="*70)
        print("Dataset Statistics")
        print("="*70)
        
        print(f"\nImages:")
        print(f"  Total: {self.stats['total_images']}")
        print(f"  Valid: {self.stats['valid_images']}")
        print(f"  Corrupted: {len(self.stats['corrupted_images'])}")
        
        print(f"\nLabels:")
        print(f"  Total annotations: {self.stats['total_labels']}")
        print(f"  Missing labels: {len(self.stats['missing_labels'])}")
        print(f"  Empty labels: {len(self.stats['empty_labels'])}")
        
        print(f"\nClass Distribution:")
        for cls_id, count in sorted(self.stats['class_distribution'].items()):
            cls_name = self.class_names[cls_id] if cls_id < len(self.class_names) else f"class_{cls_id}"
            percentage = (count / self.stats['total_labels']) * 100
            print(f"  {cls_name:20s}: {count:6d} ({percentage:5.2f}%)")
        
        if self.stats['bbox_stats']['width']:
            print(f"\nBounding Box Statistics:")
            print(f"  Width  - Mean: {np.mean(self.stats['bbox_stats']['width']):.1f}px, "
                  f"Std: {np.std(self.stats['bbox_stats']['width']):.1f}px")
            print(f"  Height - Mean: {np.mean(self.stats['bbox_stats']['height']):.1f}px, "
                  f"Std: {np.std(self.stats['bbox_stats']['height']):.1f}px")
            print(f"  Area   - Mean: {np.mean(self.stats['bbox_stats']['area']):.1f}px², "
                  f"Std: {np.std(self.stats['bbox_stats']['area']):.1f}px²")
            print(f"  Aspect Ratio - Mean: {np.mean(self.stats['bbox_stats']['aspect_ratio']):.2f}")
        
        if self.stats['image_sizes']:
            widths = [w for w, h in self.stats['image_sizes']]
            heights = [h for w, h in self.stats['image_sizes']]
            print(f"\nImage Sizes:")
            print(f"  Width  - Mean: {np.mean(widths):.0f}px, Range: [{min(widths)}, {max(widths)}]")
            print(f"  Height - Mean: {np.mean(heights):.0f}px, Range: [{min(heights)}, {max(heights)}]")
        
        if self.stats['issues']:
            print(f"\n⚠️  Issues Found: {len(self.stats['issues'])}")
            for issue in self.stats['issues'][:10]:  # Show first 10
                print(f"  {issue['image']}: {', '.join(issue['issues'])}")
            if len(self.stats['issues']) > 10:
                print(f"  ... and {len(self.stats['issues']) - 10} more")
    
    def save_report(self, output_path: str = "results/dataset_validation_report.json"):
        """Save validation report to JSON"""
        output_path = PROJECT_ROOT / output_path
        output_path.parent.mkdir(exist_ok=True, parents=True)
        
        report = {
            'timestamp': str(Path(__file__).stat().st_mtime),
            'dataset': str(self.dataset_yaml),
            'statistics': {
                'total_images': self.stats['total_images'],
                'valid_images': self.stats['valid_images'],
                'corrupted_images': len(self.stats['corrupted_images']),
                'total_labels': self.stats['total_labels'],
                'missing_labels': len(self.stats['missing_labels']),
                'empty_labels': len(self.stats['empty_labels']),
                'class_distribution': dict(self.stats['class_distribution']),
                'issues': len(self.stats['issues'])
            },
            'corrupted_images': self.stats['corrupted_images'],
            'missing_labels': self.stats['missing_labels'],
            'empty_labels': self.stats['empty_labels'],
            'issues': self.stats['issues']
        }
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n✓ Validation report saved to: {output_path}")
    
    def clean_dataset(self, remove_corrupted: bool = True, remove_empty: bool = False):
        """
        Clean dataset by removing problematic files
        
        Args:
            remove_corrupted: Remove corrupted images
            remove_empty: Remove images with empty labels
        """
        print("\n" + "="*70)
        print("Dataset Cleaning")
        print("="*70)
        
        removed_count = 0
        
        if remove_corrupted and self.stats['corrupted_images']:
            print(f"\nRemoving {len(self.stats['corrupted_images'])} corrupted images...")
            for img_path in self.stats['corrupted_images']:
                try:
                    Path(img_path).unlink()
                    # Also remove corresponding label if exists
                    label_path = Path(img_path).parent.parent / 'labels' / (Path(img_path).stem + '.txt')
                    if label_path.exists():
                        label_path.unlink()
                    removed_count += 1
                except Exception as e:
                    print(f"  Failed to remove {img_path}: {e}")
        
        if remove_empty and self.stats['empty_labels']:
            print(f"\nRemoving {len(self.stats['empty_labels'])} images with empty labels...")
            for img_path in self.stats['empty_labels']:
                try:
                    Path(img_path).unlink()
                    label_path = Path(img_path).parent.parent / 'labels' / (Path(img_path).stem + '.txt')
                    if label_path.exists():
                        label_path.unlink()
                    removed_count += 1
                except Exception as e:
                    print(f"  Failed to remove {img_path}: {e}")
        
        print(f"\n✓ Removed {removed_count} files")


def main():
    """Main validation function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Validate YOLO dataset")
    parser.add_argument('--dataset', type=str, default='configs/visdrone.yaml',
                       help='Path to dataset YAML file')
    parser.add_argument('--clean', action='store_true',
                       help='Remove corrupted files')
    parser.add_argument('--remove-empty', action='store_true',
                       help='Remove images with empty labels')
    
    args = parser.parse_args()
    
    # Create validator
    validator = DatasetValidator(args.dataset)
    
    # Validate dataset
    validator.validate_all()
    
    # Print statistics
    validator.print_statistics()
    
    # Save report
    validator.save_report()
    
    # Clean if requested
    if args.clean:
        validator.clean_dataset(
            remove_corrupted=True,
            remove_empty=args.remove_empty
        )


if __name__ == "__main__":
    main()
