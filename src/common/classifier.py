"""
Needs-Help Classification Module
Implements both learned classifier and heuristic-based classification
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional
from collections import deque


class NeedsHelpClassifierMLP(nn.Module):
    """Simple MLP classifier for needs-help prediction"""
    
    def __init__(self, input_size: Tuple[int, int] = (128, 128)):
        super(NeedsHelpClassifierMLP, self).__init__()
        
        self.input_size = input_size
        flattened_size = input_size[0] * input_size[1] * 3  # RGB channels
        
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.network(x)


class NeedsHelpClassifierCNN(nn.Module):
    """CNN-based classifier for needs-help prediction"""
    
    def __init__(self, input_size: Tuple[int, int] = (128, 128)):
        super(NeedsHelpClassifierCNN, self).__init__()
        
        self.input_size = input_size
        
        self.features = nn.Sequential(
            # Conv Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Conv Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Conv Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        
        # Calculate flattened size
        flat_size = 128 * (input_size[0] // 8) * (input_size[1] // 8)
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class NeedsHelpClassifier:
    """Unified classifier supporting learned and heuristic approaches"""
    
    def __init__(self,
                 classifier_type: str = "learned",
                 model_path: Optional[str] = None,
                 input_size: Tuple[int, int] = (128, 128),
                 threshold: float = 0.6,
                 device: str = "cuda",
                 # Heuristic parameters
                 aspect_ratio_threshold: float = 1.5,
                 stationary_frames: int = 8,
                 movement_threshold: float = 0.05,
                 enable_posture_check: bool = True,
                 enable_movement_check: bool = True):
        """
        Initialize needs-help classifier
        
        Args:
            classifier_type: Type of classifier ('learned', 'heuristic', 'hybrid')
            model_path: Path to trained model weights
            input_size: Input image size for learned classifier
            threshold: Classification threshold
            device: Device to run inference on
            aspect_ratio_threshold: Threshold for lying posture detection
            stationary_frames: Number of frames to consider stationary
            movement_threshold: Movement threshold for stationary detection
            enable_posture_check: Enable posture-based heuristic
            enable_movement_check: Enable movement-based heuristic
        """
        self.classifier_type = classifier_type
        self.input_size = input_size
        self.threshold = threshold
        self.device = device if torch.cuda.is_available() else "cpu"
        
        # Heuristic parameters
        self.aspect_ratio_threshold = aspect_ratio_threshold
        self.stationary_frames = stationary_frames
        self.movement_threshold = movement_threshold
        self.enable_posture_check = enable_posture_check
        self.enable_movement_check = enable_movement_check
        
        # Track person positions for movement detection
        self.person_history = {}  # {person_id: deque of (center_x, center_y)}
        
        # Load learned model if needed
        self.model = None
        if classifier_type in ["learned", "hybrid"]:
            self.model = self._load_model(model_path)
    
    def _load_model(self, model_path: Optional[str]) -> Optional[nn.Module]:
        """Load trained classifier model"""
        # Create model architecture (CNN by default)
        model = NeedsHelpClassifierCNN(self.input_size)
        
        # Load weights if available
        if model_path and torch.cuda.is_available():
            try:
                state_dict = torch.load(model_path, map_location=self.device)
                model.load_state_dict(state_dict)
                print(f"Loaded classifier weights from {model_path}")
            except FileNotFoundError:
                print(f"Model weights not found at {model_path}, using untrained model")
                print("Note: Train the classifier using train_classifier.py")
        
        model.to(self.device)
        model.eval()
        return model
    
    def _preprocess_crop(self, crop: np.ndarray) -> torch.Tensor:
        """Preprocess cropped image for learned classifier"""
        if crop.size == 0:
            # Return dummy tensor for empty crops
            return torch.zeros(1, 3, *self.input_size).to(self.device)
        
        # Resize
        resized = cv2.resize(crop, self.input_size)
        
        # Convert to RGB and normalize
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        normalized = rgb.astype(np.float32) / 255.0
        
        # Convert to tensor [C, H, W]
        tensor = torch.from_numpy(normalized).permute(2, 0, 1).unsqueeze(0)
        
        return tensor.to(self.device)
    
    def _learned_classify(self, crop: np.ndarray) -> float:
        """Classify using learned model"""
        if self.model is None or crop.size == 0:
            return 0.0
        
        # Preprocess
        input_tensor = self._preprocess_crop(crop)
        
        # Inference
        with torch.no_grad():
            output = self.model(input_tensor)
            prob = float(output.squeeze().cpu().numpy())
        
        return prob
    
    def _heuristic_classify(self, detection: Dict, person_id: int) -> Tuple[float, Dict]:
        """
        Classify using heuristic rules
        
        Returns:
            Tuple of (probability, debug_info)
        """
        debug_info = {
            'is_lying': False,
            'is_stationary': False,
            'aspect_ratio': 0.0,
            'movement': 0.0
        }
        
        width = detection['width']
        height = detection['height']
        x1, y1, x2, y2 = detection['bbox']
        
        # Calculate center
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        
        # 1. Posture check (lying down = wider than tall)
        is_lying = False
        if self.enable_posture_check and height > 0:
            aspect_ratio = width / height
            debug_info['aspect_ratio'] = aspect_ratio
            is_lying = aspect_ratio > self.aspect_ratio_threshold
            debug_info['is_lying'] = is_lying
        
        # 2. Movement check
        is_stationary = False
        if self.enable_movement_check:
            # Initialize history for new person
            if person_id not in self.person_history:
                self.person_history[person_id] = deque(maxlen=self.stationary_frames)
            
            # Add current position
            self.person_history[person_id].append((center_x, center_y))
            
            # Check if enough frames
            if len(self.person_history[person_id]) >= self.stationary_frames:
                positions = list(self.person_history[person_id])
                
                # Calculate max movement relative to bbox size
                max_movement = 0
                for i in range(1, len(positions)):
                    dx = abs(positions[i][0] - positions[i-1][0])
                    dy = abs(positions[i][1] - positions[i-1][1])
                    movement = np.sqrt(dx**2 + dy**2) / max(width, height)
                    max_movement = max(max_movement, movement)
                
                debug_info['movement'] = max_movement
                is_stationary = max_movement < self.movement_threshold
                debug_info['is_stationary'] = is_stationary
        
        # Combine heuristics
        needs_help = False
        if self.enable_posture_check and self.enable_movement_check:
            needs_help = is_lying and is_stationary
        elif self.enable_posture_check:
            needs_help = is_lying
        elif self.enable_movement_check:
            needs_help = is_stationary
        
        prob = 0.9 if needs_help else 0.1
        
        return prob, debug_info
    
    def classify(self, detection: Dict, person_id: int = 0) -> Dict:
        """
        Classify if person needs help
        
        Args:
            detection: Detection dictionary from PersonDetector
            person_id: Unique identifier for tracking
            
        Returns:
            Dictionary containing:
                - needs_help_prob: Probability [0, 1]
                - needs_help_label: Boolean label
                - method: Classification method used
                - debug_info: Additional debug information
        """
        crop = detection.get('crop', np.array([]))
        
        result = {
            'needs_help_prob': 0.0,
            'needs_help_label': False,
            'method': self.classifier_type,
            'debug_info': {}
        }
        
        # Classify based on type
        if self.classifier_type == "learned":
            prob = self._learned_classify(crop)
            result['needs_help_prob'] = prob
            
        elif self.classifier_type == "heuristic":
            prob, debug_info = self._heuristic_classify(detection, person_id)
            result['needs_help_prob'] = prob
            result['debug_info'] = debug_info
            
        elif self.classifier_type == "hybrid":
            # Combine both methods (weighted average)
            learned_prob = self._learned_classify(crop)
            heuristic_prob, debug_info = self._heuristic_classify(detection, person_id)
            
            # Weight: 60% learned, 40% heuristic
            prob = 0.6 * learned_prob + 0.4 * heuristic_prob
            result['needs_help_prob'] = prob
            result['debug_info'] = debug_info
            result['debug_info']['learned_prob'] = learned_prob
            result['debug_info']['heuristic_prob'] = heuristic_prob
        
        # Apply threshold
        result['needs_help_label'] = result['needs_help_prob'] >= self.threshold
        
        return result
    
    def reset_tracking(self, person_id: Optional[int] = None):
        """Reset tracking history for a person or all persons"""
        if person_id is not None:
            if person_id in self.person_history:
                del self.person_history[person_id]
        else:
            self.person_history.clear()
