"""
Visualization Utilities
Helper functions for drawing and displaying results
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional

try:
    import config as runtime_config
except Exception:
    runtime_config = None


def draw_bbox(frame: np.ndarray, 
              bbox: List[int], 
              label: str = "", 
              color: tuple = (0, 255, 0), 
              thickness: int = 2) -> np.ndarray:
    """
    Draw bounding box with label
    
    Args:
        frame: Input frame
        bbox: Bounding box [x1, y1, x2, y2]
        label: Text label
        color: Box color (B, G, R)
        thickness: Line thickness
        
    Returns:
        Annotated frame
    """
    x1, y1, x2, y2 = bbox
    
    # Draw rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    
    # Draw label if provided
    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        (text_width, text_height), _ = cv2.getTextSize(label, font, font_scale, 1)
        
        # Background rectangle
        cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), color, -1)
        
        # Text
        cv2.putText(frame, label, (x1, y1 - 5), font, font_scale, (255, 255, 255), 1)
    
    return frame


def create_grid_view(frames: List[np.ndarray], 
                     grid_size: Optional[tuple] = None,
                     titles: Optional[List[str]] = None) -> np.ndarray:
    """
    Create a grid view of multiple frames
    
    Args:
        frames: List of frames
        grid_size: (rows, cols), auto-calculated if None
        titles: Optional titles for each frame
        
    Returns:
        Grid image
    """
    if len(frames) == 0:
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Calculate grid size
    if grid_size is None:
        num_frames = len(frames)
        cols = int(np.ceil(np.sqrt(num_frames)))
        rows = int(np.ceil(num_frames / cols))
        grid_size = (rows, cols)
    
    rows, cols = grid_size
    
    # Get frame size
    h, w = frames[0].shape[:2]
    
    # Create grid
    grid = np.zeros((h * rows, w * cols, 3), dtype=np.uint8)
    
    for i, frame in enumerate(frames):
        row = i // cols
        col = i % cols
        
        # Resize if needed
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))
        
        # Add title if provided
        if titles and i < len(titles):
            cv2.putText(frame, titles[i], (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Place in grid
        y1, y2 = row * h, (row + 1) * h
        x1, x2 = col * w, (col + 1) * w
        grid[y1:y2, x1:x2] = frame
    
    return grid


def plot_detection_history(json_path: str, save_path: Optional[str] = None):
    """
    Plot detection statistics over time
    
    Args:
        json_path: Path to JSON detections file
        save_path: Optional path to save plot
    """
    import json
    import pandas as pd

    if runtime_config is not None:
        if getattr(runtime_config, "EXECUTION_MODE", "DESKTOP") == "JETSON":
            return
        if not bool(getattr(runtime_config, "VISUALIZE", True)):
            return
    
    # Load data
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    if len(data) == 0:
        print("No data to plot")
        return
    
    # Convert to DataFrame
    df = pd.DataFrame(data)
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Plot 1: Detections per frame
    frame_counts = df.groupby('frame_id').size()
    axes[0, 0].plot(frame_counts.index, frame_counts.values)
    axes[0, 0].set_title('Detections per Frame')
    axes[0, 0].set_xlabel('Frame ID')
    axes[0, 0].set_ylabel('Number of Persons')
    axes[0, 0].grid(True)
    
    # Plot 2: Needs help distribution
    needs_help_counts = df.groupby('frame_id')['needs_help_label'].sum()
    axes[0, 1].plot(needs_help_counts.index, needs_help_counts.values, color='red')
    axes[0, 1].set_title('Persons Needing Help per Frame')
    axes[0, 1].set_xlabel('Frame ID')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].grid(True)
    
    # Plot 3: Confidence distribution
    axes[1, 0].hist(df['confidence'], bins=20, edgecolor='black')
    axes[1, 0].set_title('Detection Confidence Distribution')
    axes[1, 0].set_xlabel('Confidence')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].grid(True)
    
    # Plot 4: Needs help probability distribution
    axes[1, 1].hist(df['needs_help_prob'], bins=20, edgecolor='black', color='orange')
    axes[1, 1].set_title('Needs Help Probability Distribution')
    axes[1, 1].set_xlabel('Probability')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()


def display_frame(frame: np.ndarray, window_name: str = "Drone Rescue", wait_key: int = 1) -> int:
    """
    Display frame in window
    
    Args:
        frame: Frame to display
        window_name: Window title
        wait_key: Wait time in ms
        
    Returns:
        Key pressed
    """
    if runtime_config is not None:
        execution_mode = getattr(runtime_config, "EXECUTION_MODE", "DESKTOP")
        if execution_mode == "JETSON":
            return -1
        if not bool(getattr(runtime_config, "VISUALIZE", True)):
            return -1
    cv2.imshow(window_name, frame)
    return cv2.waitKey(wait_key) & 0xFF
