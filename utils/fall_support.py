"""
Fall Detection Support Utilities
"""
import os
import cv2
import numpy as np
from pathlib import Path
import shutil

def merge_fall_datasets(dataset_paths, output_dir):
    """
    Merge multiple fall detection datasets into a unified format
    
    Args:
        dataset_paths: List of paths to fall detection datasets
        output_dir: Output directory for merged dataset
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create directory structure
    (output_path / "images").mkdir(exist_ok=True)
    (output_path / "labels").mkdir(exist_ok=True)
    
    fall_count = 0
    normal_count = 0
    
    for dataset_path in dataset_paths:
        dataset_path = Path(dataset_path)
        print(f"Processing dataset: {dataset_path}")
        
        # Look for common fall dataset structures
        for split in ["train", "val", "test"]:
            # Check for fall/normal or fallen_person/normal directories
            fall_dirs = [
                dataset_path / split / "fall",
                dataset_path / split / "fallen_person",
                dataset_path / split / "falling",
                dataset_path / "fall",
                dataset_path / "fallen_person"
            ]
            
            normal_dirs = [
                dataset_path / split / "normal",
                dataset_path / split / "stand",
                dataset_path / split / "walking",
                dataset_path / "normal",
                dataset_path / "stand"
            ]
            
            # Process fall images
            for fall_dir in fall_dirs:
                if fall_dir.exists():
                    for img_file in fall_dir.glob("*"):
                        if img_file.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                            # Copy image
                            new_name = f"fall_{fall_count:06d}{img_file.suffix}"
                            shutil.copy2(img_file, output_path / "images" / new_name)
                            
                            # Create corresponding label (fallen_person = class 1)
                            label_content = "1 0.5 0.5 0.8 0.8\n"  # Placeholder bbox
                            with open(output_path / "labels" / f"fall_{fall_count:06d}.txt", "w") as f:
                                f.write(label_content)
                            
                            fall_count += 1
            
            # Process normal images
            for normal_dir in normal_dirs:
                if normal_dir.exists():
                    for img_file in normal_dir.glob("*"):
                        if img_file.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                            # Copy image
                            new_name = f"normal_{normal_count:06d}{img_file.suffix}"
                            shutil.copy2(img_file, output_path / "images" / new_name)
                            
                            # Create corresponding label (person = class 0)
                            label_content = "0 0.5 0.5 0.6 0.8\n"  # Placeholder bbox
                            with open(output_path / "labels" / f"normal_{normal_count:06d}.txt", "w") as f:
                                f.write(label_content)
                            
                            normal_count += 1
    
    print(f"Merged dataset: {fall_count} fall images, {normal_count} normal images")

def extract_pose_keypoints(image, bbox=None):
    """
    Extract pose keypoints from image using MediaPipe (placeholder)
    
    Args:
        image: Input image (BGR format)
        bbox: Optional bounding box [x1, y1, x2, y2] to focus on
        
    Returns:
        keypoints: Array of pose keypoints or None if not available
    """
    try:
        import mediapipe as mp
        mp_pose = mp.solutions.pose
        
        # Crop image if bbox provided
        if bbox is not None:
            x1, y1, x2, y2 = map(int, bbox)
            cropped = image[y1:y2, x1:x2]
        else:
            cropped = image
        
        # Convert to RGB
        rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        with mp_pose.Pose(static_image_mode=True, model_complexity=1) as pose:
            results = pose.process(rgb)
            
            if results.pose_landmarks:
                # Extract keypoints
                keypoints = []
                for landmark in results.pose_landmarks.landmark:
                    keypoints.append([landmark.x, landmark.y, landmark.z, landmark.visibility])
                return np.array(keypoints)
    except ImportError:
        print("MediaPipe not available, skipping pose extraction")
    except Exception as e:
        print(f"Error extracting pose keypoints: {e}")
    
    return None

def compute_pose_features(keypoints):
    """
    Compute pose-based features for fall detection
    
    Args:
        keypoints: Array of pose keypoints from MediaPipe
        
    Returns:
        features: Dictionary of computed features
    """
    if keypoints is None or len(keypoints) == 0:
        return {}
    
    features = {}
    
    try:
        # Extract key points
        nose = keypoints[0]
        left_shoulder = keypoints[11]
        right_shoulder = keypoints[12]
        left_hip = keypoints[23]
        right_hip = keypoints[24]
        left_ankle = keypoints[27]
        right_ankle = keypoints[28]
        
        # Compute features
        # 1. Height ratio (shoulder to ankle distance / nose to ankle distance)
        shoulder_mid = [(left_shoulder[0] + right_shoulder[0]) / 2, 
                       (left_shoulder[1] + right_shoulder[1]) / 2]
        hip_mid = [(left_hip[0] + right_hip[0]) / 2, 
                  (left_hip[1] + right_hip[1]) / 2]
        ankle_mid = [(left_ankle[0] + right_ankle[0]) / 2, 
                    (left_ankle[1] + right_ankle[1]) / 2]
        
        torso_height = np.sqrt((shoulder_mid[0] - hip_mid[0])**2 + (shoulder_mid[1] - hip_mid[1])**2)
        full_height = np.sqrt((shoulder_mid[0] - ankle_mid[0])**2 + (shoulder_mid[1] - ankle_mid[1])**2)
        
        if full_height > 0:
            features['height_ratio'] = torso_height / full_height
        else:
            features['height_ratio'] = 0
        
        # 2. Angle between torso and ground
        torso_vector = [hip_mid[0] - shoulder_mid[0], hip_mid[1] - shoulder_mid[1]]
        ground_vector = [1, 0]  # Horizontal line
        
        dot_product = torso_vector[0] * ground_vector[0] + torso_vector[1] * ground_vector[1]
        torso_magnitude = np.sqrt(torso_vector[0]**2 + torso_vector[1]**2)
        
        if torso_magnitude > 0:
            cos_angle = abs(dot_product) / torso_magnitude
            features['torso_angle'] = np.arccos(np.clip(cos_angle, -1, 1))  # Radians
        else:
            features['torso_angle'] = 0
        
        # 3. Y-coordinate difference between head and feet
        head_y = nose[1]
        feet_y = (left_ankle[1] + right_ankle[1]) / 2
        features['head_feet_diff'] = abs(head_y - feet_y)
        
    except Exception as e:
        print(f"Error computing pose features: {e}")
    
    return features

if __name__ == "__main__":
    print("Fall detection support utilities ready for use!")