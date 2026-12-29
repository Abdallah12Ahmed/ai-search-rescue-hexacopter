"""
VisDrone Dataset Preparation Script

This script:
1. Converts VisDrone annotations to YOLO format
2. Filters for person class only
3. Organizes dataset into train/val/test splits
4. Validates all conversions
"""

import os
import sys
from pathlib import Path
import shutil
from tqdm import tqdm
import cv2

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class VisDroneConverter:
    """Convert VisDrone dataset to YOLO format"""
    
    # VisDrone class mapping
    # 0: ignored regions
    # 1: pedestrian -> person
    # 2: people -> person
    # 3: bicycle
    # 4: car
    # 5: van
    # 6: truck
    # 7: tricycle
    # 8: awning-tricycle
    # 9: bus
    # 10: motor
    # 11: others
    
    PERSON_CLASSES = [1, 2]  # pedestrian and people
    
    def __init__(self, visdrone_root: str = "datasets/VisDrone"):
        """
        Initialize converter
        
        Args:
            visdrone_root: Root directory of VisDrone dataset
        """
        self.visdrone_root = PROJECT_ROOT / visdrone_root
        self.output_root = self.visdrone_root
        
        print("="*70)
        print("VisDrone Dataset Converter")
        print("="*70)
        print(f"Input: {self.visdrone_root}")
        print(f"Output: {self.output_root}")
        print("="*70)
    
    def convert_annotation(self, ann_file: Path, img_width: int, img_height: int) -> list:
        """
        Convert VisDrone annotation to YOLO format
        
        VisDrone format: <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>
        YOLO format: <class_id> <x_center> <y_center> <width> <height> (normalized)
        
        Args:
            ann_file: Path to VisDrone annotation file
            img_width: Image width
            img_height: Image height
            
        Returns:
            List of YOLO format annotations
        """
        yolo_annotations = []
        
        if not ann_file.exists():
            return yolo_annotations
        
        with open(ann_file, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            parts = line.strip().split(',')
            
            if len(parts) < 6:
                continue
            
            try:
                bbox_left = int(parts[0])
                bbox_top = int(parts[1])
                bbox_width = int(parts[2])
                bbox_height = int(parts[3])
                score = int(parts[4])  # confidence score (0-1)
                category = int(parts[5])
                
                # Filter for person classes only
                if category not in self.PERSON_CLASSES:
                    continue
                
                # Skip if bbox is invalid
                if bbox_width <= 0 or bbox_height <= 0:
                    continue
                
                # Skip if score is 0 (ignored)
                if score == 0:
                    continue
                
                # Convert to YOLO format (normalized)
                x_center = (bbox_left + bbox_width / 2) / img_width
                y_center = (bbox_top + bbox_height / 2) / img_height
                norm_width = bbox_width / img_width
                norm_height = bbox_height / img_height
                
                # Clip to [0, 1]
                x_center = max(0, min(1, x_center))
                y_center = max(0, min(1, y_center))
                norm_width = max(0, min(1, norm_width))
                norm_height = max(0, min(1, norm_height))
                
                # YOLO format: class_id x_center y_center width height
                # class_id = 0 for person
                yolo_line = f"0 {x_center:.6f} {y_center:.6f} {norm_width:.6f} {norm_height:.6f}"
                yolo_annotations.append(yolo_line)
                
            except (ValueError, IndexError) as e:
                print(f"Warning: Failed to parse line in {ann_file}: {line.strip()}")
                continue
        
        return yolo_annotations
    
    def convert_split(self, split: str):
        """
        Convert a dataset split (train/val/test)
        
        Args:
            split: 'train', 'val', or 'test-dev'
        """
        print(f"\nConverting {split} split...")
        print("-" * 70)
        
        # Determine split name
        if split == 'test-dev':
            split_name = 'test'
            visdrone_split = 'VisDrone2019-DET-test-dev'
        else:
            split_name = split
            visdrone_split = f'VisDrone2019-DET-{split}'
        
        # Input paths
        images_input = self.visdrone_root / visdrone_split / 'images'
        annotations_input = self.visdrone_root / visdrone_split / 'annotations'
        
        if not images_input.exists():
            print(f"⚠️  Images directory not found: {images_input}")
            return
        
        if not annotations_input.exists():
            print(f"⚠️  Annotations directory not found: {annotations_input}")
            return
        
        # Output paths
        images_output = self.output_root / 'images' / split_name
        labels_output = self.output_root / 'labels' / split_name
        
        images_output.mkdir(parents=True, exist_ok=True)
        labels_output.mkdir(parents=True, exist_ok=True)
        
        # Get all images
        image_files = list(images_input.glob('*.jpg')) + list(images_input.glob('*.png'))
        
        print(f"Found {len(image_files)} images")
        
        converted_count = 0
        skipped_count = 0
        
        for img_file in tqdm(image_files, desc=f"Converting {split}"):
            # Read image to get dimensions
            img = cv2.imread(str(img_file))
            if img is None:
                print(f"Warning: Could not read image: {img_file}")
                skipped_count += 1
                continue
            
            img_height, img_width = img.shape[:2]
            
            # Get corresponding annotation file
            ann_file = annotations_input / (img_file.stem + '.txt')
            
            # Convert annotation
            yolo_annotations = self.convert_annotation(ann_file, img_width, img_height)
            
            # Skip if no person annotations
            if len(yolo_annotations) == 0:
                skipped_count += 1
                continue
            
            # Copy image
            output_img = images_output / img_file.name
            shutil.copy2(img_file, output_img)
            
            # Save YOLO annotation
            output_label = labels_output / (img_file.stem + '.txt')
            with open(output_label, 'w') as f:
                f.write('\n'.join(yolo_annotations))
            
            converted_count += 1
        
        print(f"✓ Converted: {converted_count} images")
        print(f"✓ Skipped (no persons): {skipped_count} images")
    
    def convert_all(self):
        """Convert all splits"""
        print("\n" + "="*70)
        print("Converting VisDrone Dataset to YOLO Format")
        print("="*70)
        
        # Convert train
        self.convert_split('train')
        
        # Convert val
        self.convert_split('val')
        
        # Convert test (optional)
        # self.convert_split('test-dev')
        
        print("\n" + "="*70)
        print("Conversion Complete!")
        print("="*70)
        print(f"\nDataset ready at: {self.output_root}")
        print("\nNext steps:")
        print("1. Validate dataset: python src/training/validate_dataset.py")
        print("2. Train model: python src/training/train_yolov8x.py")


def main():
    """Main conversion function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Convert VisDrone to YOLO format")
    parser.add_argument('--input', type=str, default='datasets/VisDrone',
                       help='VisDrone dataset root directory')
    
    args = parser.parse_args()
    
    # Create converter
    converter = VisDroneConverter(args.input)
    
    # Convert dataset
    converter.convert_all()


if __name__ == "__main__":
    main()
