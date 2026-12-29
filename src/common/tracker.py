"""
Simple Object Tracking Module
Implements basic centroid-based tracking for person IDs
"""

import numpy as np
from typing import List, Dict, Tuple
from scipy.spatial import distance as dist


class CentroidTracker:
    """Simple centroid-based object tracker"""
    
    def __init__(self, max_disappeared: int = 30):
        """
        Initialize centroid tracker
        
        Args:
            max_disappeared: Maximum frames an object can disappear before removal
        """
        self.next_object_id = 0
        self.objects = {}  # {object_id: centroid}
        self.disappeared = {}  # {object_id: frame_count}
        self.max_disappeared = max_disappeared
    
    def register(self, centroid: Tuple[float, float]) -> int:
        """Register a new object"""
        object_id = self.next_object_id
        self.objects[object_id] = centroid
        self.disappeared[object_id] = 0
        self.next_object_id += 1
        return object_id
    
    def deregister(self, object_id: int):
        """Deregister an object"""
        if object_id in self.objects:
            del self.objects[object_id]
        if object_id in self.disappeared:
            del self.disappeared[object_id]
    
    def update(self, detections: List[Dict]) -> Dict[int, Dict]:
        """
        Update tracker with new detections
        
        Args:
            detections: List of detection dictionaries with 'bbox' key
            
        Returns:
            Dictionary mapping object_id to detection
        """
        # If no detections, increment disappeared counter
        if len(detections) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            
            return {}
        
        # Calculate centroids for current detections
        input_centroids = []
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            input_centroids.append((cx, cy))
        
        # If no existing objects, register all as new
        if len(self.objects) == 0:
            tracked_objects = {}
            for i, centroid in enumerate(input_centroids):
                object_id = self.register(centroid)
                tracked_objects[object_id] = detections[i]
            return tracked_objects
        
        # Match existing objects to new detections
        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())
        
        # Compute distance matrix
        D = dist.cdist(np.array(object_centroids), np.array(input_centroids))
        
        # Find minimum distances
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]
        
        used_rows = set()
        used_cols = set()
        tracked_objects = {}
        
        # Match detections to existing objects
        for (row, col) in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            
            # Distance threshold (100 pixels)
            if D[row, col] > 100:
                continue
            
            object_id = object_ids[row]
            self.objects[object_id] = input_centroids[col]
            self.disappeared[object_id] = 0
            tracked_objects[object_id] = detections[col]
            
            used_rows.add(row)
            used_cols.add(col)
        
        # Handle disappeared objects
        unused_rows = set(range(D.shape[0])) - used_rows
        for row in unused_rows:
            object_id = object_ids[row]
            self.disappeared[object_id] += 1
            
            if self.disappeared[object_id] > self.max_disappeared:
                self.deregister(object_id)
        
        # Register new objects
        unused_cols = set(range(D.shape[1])) - used_cols
        for col in unused_cols:
            object_id = self.register(input_centroids[col])
            tracked_objects[object_id] = detections[col]
        
        return tracked_objects
    
    def get_object_count(self) -> int:
        """Get current number of tracked objects"""
        return len(self.objects)
