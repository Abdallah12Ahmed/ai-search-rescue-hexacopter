"""
Classifier Training Script
Train the needs-help classifier on custom dataset
"""

import argparse
import os
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.common.classifier import NeedsHelpClassifierCNN, NeedsHelpClassifierMLP


class NeedsHelpDataset(Dataset):
    """Dataset for needs-help classification"""
    
    def __init__(self, data_dir: str, split: str = 'train', transform=None):
        """
        Initialize dataset
        
        Args:
            data_dir: Root directory with structure:
                data_dir/
                    needs_help/
                        image1.jpg
                        ...
                    normal/
                        image1.jpg
                        ...
            split: 'train', 'val', or 'test'
            transform: Optional transforms
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        
        # Load image paths and labels
        self.samples = []
        
        # Class 1: Needs help
        needs_help_dir = self.data_dir / 'needs_help'
        if needs_help_dir.exists():
            for img_path in list(needs_help_dir.glob('*.jpg')) + list(needs_help_dir.glob('*.png')):
                self.samples.append((str(img_path), 1))
        
        # Class 0: Normal
        normal_dir = self.data_dir / 'normal'
        if normal_dir.exists():
            for img_path in list(normal_dir.glob('*.jpg')) + list(normal_dir.glob('*.png')):
                self.samples.append((str(img_path), 0))
        
        print(f"{split} dataset: {len(self.samples)} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(label, dtype=torch.float32)


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device).unsqueeze(1)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        predictions = (outputs > 0.5).float()
        correct += (predictions == labels).sum().item()
        total += labels.size(0)
        
        pbar.set_postfix({'loss': loss.item(), 'acc': correct / total})
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = correct / total
    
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
            labels = labels.to(device).unsqueeze(1)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item()
            predictions = (outputs > 0.5).float()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = correct / total
    
    return epoch_loss, epoch_acc


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Train Needs-Help Classifier")
    
    parser.add_argument(
        '--data-dir',
        type=str,
        required=True,
        help='Path to dataset directory'
    )
    
    parser.add_argument(
        '--model-type',
        type=str,
        choices=['cnn', 'mlp'],
        default='cnn',
        help='Model architecture'
    )
    
    parser.add_argument(
        '--input-size',
        type=int,
        default=128,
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
        default=100,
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
        default='models/needs_help_classifier.pth',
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
    transform = transforms.Compose([
        transforms.Resize((args.input_size, args.input_size)),
        transforms.RandomHorizontalFlip(),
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
    train_dataset = NeedsHelpDataset(args.data_dir, 'train', transform)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    
    # Create model
    if args.model_type == 'cnn':
        model = NeedsHelpClassifierCNN(input_size=(args.input_size, args.input_size))
    else:
        model = NeedsHelpClassifierMLP(input_size=(args.input_size, args.input_size))
    
    model = model.to(device)
    print(f"Model: {args.model_type}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5)
    
    # Training loop
    best_loss = float('inf')
    history = {'train_loss': [], 'train_acc': []}
    
    print("\nStarting training...")
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        
        # Learning rate scheduling
        scheduler.step(train_loss)
        
        # Save best model
        if train_loss < best_loss:
            best_loss = train_loss
            torch.save(model.state_dict(), args.output)
            print(f"Saved best model to {args.output}")
    
    # Save training history
    history_path = str(Path(args.output).parent / 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\nTraining complete! Best loss: {best_loss:.4f}")
    print(f"Model saved to: {args.output}")


if __name__ == "__main__":
    main()
