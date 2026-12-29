"""
Script to create dataset splits for training, validation, and testing
"""
import os
import shutil
from pathlib import Path
import random
from sklearn.model_selection import train_test_split

def create_dataset_splits(source_dir, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    """
    Create train/val/test splits for the dataset
    
    Args:
        source_dir: Path to source dataset directory containing images and labels
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
        test_ratio: Ratio of test data
        seed: Random seed for reproducibility
    """
    # Set random seed for reproducibility
    random.seed(seed)
    
    # Get all image files
    source_path = Path(source_dir)
    image_extensions = ['*.jpg', '*.jpeg', '*.png']
    image_files = []
    
    # Look for images in the source directory
    for ext in image_extensions:
        image_files.extend(list(source_path.glob(f'**/{ext}')))
    
    # Remove duplicates and sort
    image_files = list(set(image_files))
    image_files.sort()
    
    if not image_files:
        print(f"No image files found in {source_dir}")
        return
    
    print(f"Found {len(image_files)} images")
    
    # Create destination directories
    dest_path = source_path.parent
    splits = ['train', 'val', 'test']
    
    for split in splits:
        (dest_path / 'images' / split).mkdir(parents=True, exist_ok=True)
        (dest_path / 'labels' / split).mkdir(parents=True, exist_ok=True)
    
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
    splits_dict = {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }
    
    for split_name, files in splits_dict.items():
        img_dest_dir = dest_path / 'images' / split_name
        lbl_dest_dir = dest_path / 'labels' / split_name
        
        # Move files
        for img_file in files:
            # Move image
            dst_img = img_dest_dir / img_file.name
            if not dst_img.exists():
                shutil.copy2(str(img_file), str(dst_img))
            
            # Move corresponding label file
            # Look for label file in the same directory or in a labels subdirectory
            label_file = img_file.with_suffix('.txt')
            if not label_file.exists():
                # Try looking in a labels subdirectory
                label_file = img_file.parent / 'labels' / f"{img_file.stem}.txt"
            
            if label_file.exists():
                dst_lbl = lbl_dest_dir / label_file.name
                if not dst_lbl.exists():
                    shutil.copy2(str(label_file), str(dst_lbl))
    
    print("Dataset splits created successfully!")

if __name__ == "__main__":
    # Example usage
    source_dir = "../dataset/source"  # Change this to your source dataset directory
    create_dataset_splits(source_dir)