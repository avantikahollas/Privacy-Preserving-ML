import sys
import os

import time

import numpy as np

import sklearn
from sklearn.metrics import confusion_matrix

import torch
import torchvision.transforms as T

import utils # we need this

import torchvision
import torch.nn as nn 
from torchvision import transforms, models
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import matplotlib.pyplot as plt
import time
import os
import json
import urllib.request
import tarfile
from train_defense import DefenseStrategy, StandardTraining, DifferentialPrivacyTraining, sanitize_model

# Download ImageNette dataset
# url = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
# filename = "imagenette2-160.tgz"

# print(f"Downloading {filename}...")
# urllib.request.urlretrieve(url, filename)
# print("Download complete!")

# # Extract the tar.gz file
# print(f"Extracting {filename}...")
# with tarfile.open(filename, "r:gz") as tar:
#     tar.extractall()
# print("Extraction complete!")

# print("Dataset downloaded and extracted!")

normalize = transforms.Normalize(
    mean=[0, 0, 0],
    std=[1, 1, 1]
)

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(160),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),  # Added for regularization
    transforms.ToTensor(),
    normalize
])

# Validation transforms (no augmentation)
val_transform = transforms.Compose([
    transforms.Resize(176),
    transforms.CenterCrop(160),
    transforms.ToTensor(),
    normalize
])

# Load datasets
train_dataset = ImageFolder('imagenette2-160/train', transform=train_transform)
val_dataset = ImageFolder('imagenette2-160/val', transform=val_transform)

# Create data loaders
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=2, pin_memory=True)

print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")
print(f"\nImageNette Classes (WordNet IDs):")
for i, class_name in enumerate(train_dataset.classes):
    print(f"  {i}: {class_name}")


def get_model(model_name='resnet18', num_classes=10):
    print(f"Creating {model_name} from scratch (random initialization)...")
    
    if model_name == 'resnet18':
        model = models.resnet18(weights=None)  # NO PRETRAINED
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == 'resnet34':
        model = models.resnet34(weights=None)  # NO PRETRAINED
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == 'densenet121':
        model = models.densenet121(weights=None)  # NO PRETRAINED
        model.fc = nn.Linear(model.classifier.in_features, num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model

def train_loop(model, train_loader, val_loader, defense_strategy: DefenseStrategy,
                       model_name='model', num_epochs=20, lr=0.01, patience=5,
                       device='cuda', output_dir='./checkpoints', label_smoothing=0.1):
  
    print(f"\n{'='*80}")
    print(f"Training {model_name} with {defense_strategy.get_name()}")
    print(f"{'='*80}")
    
    os.makedirs(output_dir, exist_ok=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    
    optimizer = defense_strategy.get_optimizer(model.parameters(), lr=lr)
    
    if isinstance(defense_strategy, DifferentialPrivacyTraining):
        model, optimizer, train_loader = defense_strategy.setup_privacy_engine(
            model, optimizer, train_loader
        )
        
    model = model.to(device)

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[10, 15], gamma=0.1
    )
    
    best_val_acc = 0.0
    patience_counter = 0
    history = {
        'train_loss': [], 
        'train_acc': [], 
        'val_acc': [], 
        'lr': [],
        'privacy_epsilon': []  # For DP tracking
    }
    
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # Call hook
        defense_strategy.on_epoch_start(epoch)
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            # Defense-specific training step
            images = images.to(device)
            loss, predicted = defense_strategy.training_step(
                model, images, labels, optimizer, criterion, device
            )
            
            train_loss += loss
            labels = labels.to(device)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            if batch_idx % 30 == 0:
                print(f'Epoch [{epoch+1:2d}/{num_epochs}] '
                      f'Batch [{batch_idx:3d}/{len(train_loader)}] '
                      f'Loss: {loss:.4f} '
                      f'Acc: {100.*train_correct/train_total:5.2f}%')
        
        train_acc = 100. * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation phase
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = 100. * val_correct / val_total
        
        # Update learning rate
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()
        
        # Track privacy budget for DP
        privacy_epsilon = None
        if isinstance(defense_strategy, DifferentialPrivacyTraining):
            privacy_epsilon = defense_strategy.get_epsilon()
            if privacy_epsilon:
                print(f'Privacy ε: {privacy_epsilon:.4f}')
        
        # Save history
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)
        history['privacy_epsilon'].append(privacy_epsilon)
        
        # Calculate overfitting gap
        overfit_gap = train_acc - val_acc
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            
            checkpoint_path = os.path.join(
                output_dir, 
                f'{model_name}_{defense_strategy.get_name()}_best.pt'
            )
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_acc': train_acc,
                'val_acc': val_acc,
                'best_val_acc': best_val_acc,
                'defense_config': defense_strategy.config,
            }, checkpoint_path)
            print(f'✓ Saved best model: val_acc={val_acc:.2f}% (gap={overfit_gap:.2f}%)')
        else:
            patience_counter += 1
        
        epoch_time = time.time() - start_time
        print(f'Epoch [{epoch+1:2d}/{num_epochs}] '
              f'Train Loss: {avg_train_loss:.4f} | '
              f'Train Acc: {train_acc:5.2f}% | '
              f'Val Acc: {val_acc:5.2f}% | '
              f'Gap: {overfit_gap:5.2f}% | '
              f'LR: {current_lr:.6f} | '
              f'Time: {epoch_time:.1f}s')
        print('-' * 80)
        
        # Call hook
        defense_strategy.on_epoch_end(epoch)
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            print(f"No improvement for {patience} epochs")
            break
    
    print(f"\nTraining complete!")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    
    return history, best_val_acc


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = get_model('densenet121')
    
    print(f"Model: {model.__class__.__name__}")
    print(f"Classes: {model.fc.out_features}")
    print("Training from scratch - NO pretrained weights!")

    defense = DifferentialPrivacyTraining(
        noise_multiplier=1.0,
        max_grad_norm=1.0
    )

    history, acc = train_loop(
        model, train_loader, val_loader, defense,
        model_name='densenet121', 
        num_epochs=50, 
        lr = 1e-2, 
        device=device,
        patience = 10)

    print(f"DenseNet Best Val Acc: {best_acc_r18:.2f}%")