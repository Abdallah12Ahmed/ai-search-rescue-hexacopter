"""
Dataset Migration Script
Move existing dataset files to new structured format
"""
import os
import shutil
from pathlib import Path

def migrate_existing_dataset():
    """Migrate existing dataset to new structure"""
    # Check if old dataset structure exists
    old_train_images = Path("../dataset/train/images")
    old_val_images = Path("../dataset/val/images")
    old_test_images = Path("../dataset/test/images") 
    
    old_train_labels = Path("../dataset/train/labels")
    old_val_labels = Path("../dataset/val/labels")
    old_test_labels = Path("../dataset/test/labels")
    
    new_base = Path("../dataset")
    
    # Create new structure if old structure exists
    if old_train_images.exists():
        print("Migrating existing dataset...")
        
        # Move train files
        if old_train_images.exists():
            for img_file in old_train_images.glob("*"):
                if img_file.is_file():
                    shutil.move(str(img_file), str(new_base / "images" / "train" / img_file.name))
            if old_train_labels.exists():
                for lbl_file in old_train_labels.glob("*"):
                    if lbl_file.is_file():
                        shutil.move(str(lbl_file), str(new_base / "labels" / "train" / lbl_file.name))
        
        # Move val files
        if old_val_images.exists():
            for img_file in old_val_images.glob("*"):
                if img_file.is_file():
                    shutil.move(str(img_file), str(new_base / "images" / "val" / img_file.name))
            if old_val_labels.exists():
                for lbl_file in old_val_labels.glob("*"):
                    if lbl_file.is_file():
                        shutil.move(str(lbl_file), str(new_base / "labels" / "val" / lbl_file.name))
        
        # Move test files
        if old_test_images.exists():
            for img_file in old_test_images.glob("*"):
                if img_file.is_file():
                    shutil.move(str(img_file), str(new_base / "images" / "test" / img_file.name))
            if old_test_labels.exists():
                for lbl_file in old_test_labels.glob("*"):
                    if lbl_file.is_file():
                        shutil.move(str(lbl_file), str(new_base / "labels" / "test" / lbl_file.name))
        
        print("Dataset migration completed!")
    else:
        print("No existing dataset structure found to migrate.")

if __name__ == "__main__":
    migrate_existing_dataset()