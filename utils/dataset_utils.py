"""
Dataset Utilities for Person/Fallen Person Detection
"""
import os
import shutil
from pathlib import Path
import random
from sklearn.model_selection import train_test_split
import yaml

def create_dataset_splits(data_dir, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    """
    Create train/val/test splits for the dataset
    
    Args:
        data_dir: Path to dataset directory containing images and labels
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
        test_ratio: Ratio of test data
        seed: Random seed for reproducibility
    """
    # Set random seed for reproducibility
    random.seed(seed)
    
    # Get all image files
    data_path = Path(data_dir)
    image_extensions = ['*.jpg', '*.jpeg', '*.png']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(list(data_path.glob(f'images/{ext}')))
        image_files.extend(list(data_path.glob(f'images/**/{ext}')))
    
    # Remove duplicates and sort
    image_files = list(set(image_files))
    image_files.sort()
    
    if not image_files:
        print(f"No image files found in {data_dir}")
        return
    
    print(f"Found {len(image_files)} images")
    
    # Create splits
    train_files, temp_files = train_test_split(
        image_files, 
        train_size=train_ratio, 
        random_state=seed
    )
    
    # Split remaining into val and test
    val_size = val_ratio / (val_ratio + test_ratio)
    val_files, test_files = train_test_split(
        temp_files, 
        train_size=val_size, 
        random_state=seed
    )
    
    print(f"Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")
    
    # Move files to appropriate directories
    splits = {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }
    
    for split_name, files in splits.items():
        # Create directories if they don't exist
        img_split_dir = data_path / 'images' / split_name
        lbl_split_dir = data_path / 'labels' / split_name
        img_split_dir.mkdir(parents=True, exist_ok=True)
        lbl_split_dir.mkdir(parents=True, exist_ok=True)
        
        # Move files
        for img_file in files:
            # Move image
            dst_img = img_split_dir / img_file.name
            if not dst_img.exists():
                shutil.move(str(img_file), str(dst_img))
            
            # Move corresponding label file
            label_file = img_file.with_suffix('.txt')
            if label_file.exists():
                dst_lbl = lbl_split_dir / label_file.name
                if not dst_lbl.exists():
                    shutil.move(str(label_file), str(dst_lbl))
    
    print("Dataset splits created successfully!")

def verify_dataset_structure(data_dir):
    """
    Verify that the dataset structure is correct
    
    Args:
        data_dir: Path to dataset directory
    """
    data_path = Path(data_dir)
    
    # Check required directories
    required_dirs = [
        'images/train',
        'images/val', 
        'images/test',
        'labels/train',
        'labels/val',
        'labels/test'
    ]
    
    missing_dirs = []
    for dir_path in required_dirs:
        full_path = data_path / dir_path
        if not full_path.exists():
            missing_dirs.append(dir_path)
    
    if missing_dirs:
        print(f"Missing directories: {missing_dirs}")
        return False
    
    # Check that images and labels match
    splits = ['train', 'val', 'test']
    for split in splits:
        img_dir = data_path / 'images' / split
        lbl_dir = data_path / 'labels' / split
        
        # Get image files
        img_files = set([f.stem for f in img_dir.glob('*') if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
        lbl_files = set([f.stem for f in lbl_dir.glob('*.txt')])
        
        # Check for mismatches
        missing_labels = img_files - lbl_files
        missing_images = lbl_files - img_files
        
        if missing_labels:
            print(f"Split {split}: Missing labels for images: {list(missing_labels)[:5]}...")
        if missing_images:
            print(f"Split {split}: Missing images for labels: {list(missing_images)[:5]}...")
    
    print("Dataset structure verification completed!")
    return True

def convert_to_yolo_format(input_dir, output_dir, class_mapping=None):
    """
    Convert dataset to YOLO format
    
    Args:
        input_dir: Input directory with original format
        output_dir: Output directory for YOLO format
        class_mapping: Dictionary mapping original class names to YOLO class IDs
    """
    if class_mapping is None:
        class_mapping = {
            'person': 0,
            'fallen_person': 1
        }
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Process annotations
    for split in ['train', 'val', 'test']:
        img_src_dir = input_path / 'images' / split
        lbl_src_dir = input_path / 'labels' / split
        img_dst_dir = output_path / 'images' / split
        lbl_dst_dir = output_path / 'labels' / split
        
        img_dst_dir.mkdir(parents=True, exist_ok=True)
        lbl_dst_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy images
        for img_file in img_src_dir.glob('*'):
            if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                shutil.copy2(img_file, img_dst_dir / img_file.name)
        
        # Convert labels
        for lbl_file in lbl_src_dir.glob('*.txt'):
            with open(lbl_file, 'r') as f:
                lines = f.readlines()
            
            yolo_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    # Convert class if needed
                    orig_class = parts[0]
                    if orig_class in class_mapping:
                        yolo_class = class_mapping[orig_class]
                    else:
                        try:
                            yolo_class = int(orig_class)
                        except ValueError:
                            continue
                    
                    # Keep bounding box coordinates (assuming already in YOLO format)
                    yolo_line = f"{yolo_class} {' '.join(parts[1:])}\n"
                    yolo_lines.append(yolo_line)
            
            # Write converted labels
            with open(lbl_dst_dir / lbl_file.name, 'w') as f:
                f.writelines(yolo_lines)
    
    print("Dataset converted to YOLO format!")

if __name__ == "__main__":
    # Example usage
    print("Dataset utilities ready for use!")