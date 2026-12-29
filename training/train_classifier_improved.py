"""
Improved Classifier Training Script for Fall Detection
"""
import argparse
import os
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
import json
import cv2

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.common.classifier import NeedsHelpClassifierCNN, NeedsHelpClassifierMLP

class FallDetectionDataset(Dataset):
    """Dataset for fall detection classification"""
    
    def __init__(self, data_dir: str, split: str = 'train', transform=None, balance_classes=True):
        """
        Initialize dataset
        
        Args:
            data_dir: Root directory with structure:
                data_dir/
                    images/
                        train/
                        val/
                        test/
                    labels/
                        train/
                        val/
                        test/
            split: 'train', 'val', or 'test'
            transform: Optional transforms
            balance_classes: Whether to balance classes in the dataset
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.balance_classes = balance_classes
        
        # Load image paths and labels
        self.samples = []
        self._load_samples()
        
        print(f"{split} dataset: {len(self.samples)} samples")
        self._print_class_distribution()
    
    def _load_samples(self):
        """Load samples from dataset directory"""
        images_dir = self.data_dir / "images" / self.split
        labels_dir = self.data_dir / "labels" / self.split
        
        if not images_dir.exists():
            print(f"Warning: Images directory not found: {images_dir}")
            return
        
        # Load all image files
        image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
        
        for img_path in image_files:
            # Look for corresponding label file
            label_path = labels_dir / f"{img_path.stem}.txt"
            
            if label_path.exists():
                # Read label file to determine class
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                
                # Use first annotation (assume one person per image for simplicity)
                if lines:
                    parts = lines[0].strip().split()
                    if len(parts) >= 1:
                        class_id = int(parts[0])
                        self.samples.append((str(img_path), class_id))
    
    def _print_class_distribution(self):
        """Print class distribution"""
        if not self.samples:
            return
            
        class_counts = {}
        for _, label in self.samples:
            class_counts[label] = class_counts.get(label, 0) + 1
        
        print("Class distribution:")
        for class_id, count in class_counts.items():
            class_name = "fallen_person" if class_id == 1 else "person"
            print(f"  {class_name} ({class_id}): {count}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a blank image as fallback
            image = Image.new('RGB', (224, 224), color='black')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(label, dtype=torch.long)

def get_balanced_sampler(dataset):
    """Create a weighted sampler to balance classes"""
    # Count class frequencies
    class_counts = {}
    for _, label in dataset.samples:
        class_counts[label] = class_counts.get(label, 0) + 1
    
    # Calculate weights
    total_samples = len(dataset.samples)
    class_weights = {}
    for class_id, count in class_counts.items():
        class_weights[class_id] = total_samples / count
    
    # Assign weights to each sample
    sample_weights = []
    for _, label in dataset.samples:
        sample_weights.append(class_weights[label])
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    return sampler

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            'loss': loss.item(), 
            'acc': 100.*correct/total
        })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100.*correct/total
    
    return epoch_loss, epoch_acc

def validate(model, dataloader, criterion, device):
    """Validate model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='Validation'):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100.*correct/total
    
    return epoch_loss, epoch_acc

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Train Improved Fall Detection Classifier")
    
    parser.add_argument(
        '--data-dir',
        type=str,
        default='../dataset',
        help='Path to dataset directory'
    )
    
    parser.add_argument(
        '--model-type',
        type=str,
        choices=['cnn', 'resnet50'],
        default='resnet50',
        help='Model architecture'
    )
    
    parser.add_argument(
        '--input-size',
        type=int,
        default=224,
        help='Input image size'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Number of training epochs'
    )
    
    parser.add_argument(
        '--lr',
        type=float,
        default=0.001,
        help='Learning rate'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device to use (cuda/cpu)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='../artifacts/classifier/best.h5',
        help='Output model path'
    )
    
    return parser.parse_args()

def main():
    """Main training function"""
    args = parse_args()
    
    # Create output directory
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    
    # Set device
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Define transforms
    train_transform = transforms.Compose([
        transforms.Resize((args.input_size, args.input_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((args.input_size, args.input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = FallDetectionDataset(args.data_dir, 'train', train_transform)
    val_dataset = FallDetectionDataset(args.data_dir, 'val', val_transform)
    
    # Create samplers for balanced training
    train_sampler = get_balanced_sampler(train_dataset)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        sampler=train_sampler,
        num_workers=2
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=2
    )
    
    # Create model
    if args.model_type == 'cnn':
        model = NeedsHelpClassifierCNN(input_size=(args.input_size, args.input_size))
        # Modify final layer for 2 classes
        model.classifier[-2] = nn.Linear(128, 2)  # Change from 1 to 2 outputs
        model.classifier[-1] = nn.LogSoftmax(dim=1)  # Change from Sigmoid to LogSoftmax
    else:  # resnet50
        from torchvision.models import resnet50, ResNet50_Weights
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        # Freeze early layers
        for param in list(model.parameters())[:-20]:
            param.requires_grad = False
        # Replace final classifier
        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(model.fc.in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2),  # 2 classes: person, fallen_person
            nn.LogSoftmax(dim=1)
        )
    
    model = model.to(device)
    print(f"Model: {args.model_type}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Loss and optimizer
    criterion = nn.NLLLoss()  # Negative Log-Likelihood Loss for LogSoftmax
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5)
    
    # Training loop
    best_loss = float('inf')
    history = {
        'train_loss': [], 
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    print("\nStarting training...")
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Save best model
        if val_loss < best_loss:
            best_loss = val_loss
            # Save model in H5 format
            torch.save(model.state_dict(), args.output.replace('.h5', '.pth'))
            print(f"Saved best model to {args.output.replace('.h5', '.pth')}")
            # Also save in H5 format if needed
            try:
                import h5py
                with h5py.File(args.output, 'w') as f:
                    for name, param in model.state_dict().items():
                        f[name] = param.cpu().numpy()
                print(f"Also saved model in H5 format to {args.output}")
            except ImportError:
                print("h5py not available, saving only in PyTorch format")
    
    # Save training history
    history_path = str(Path(args.output).parent / 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\nTraining complete! Best validation loss: {best_loss:.4f}")
    print(f"Model saved to: {args.output}")

if __name__ == "__main__":
    main()