import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import os
import json
import time

print("🏥 TRAINING X-RAY CLASSIFIER ON REAL DATA")
print("=" * 50)

# Check device
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# Check if data exists
if not os.path.exists('sample_data'):
    print("❌ No data found! Please run download_samples.py first")
    exit()

# Data transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load dataset
print("\n📁 Loading data...")
dataset = datasets.ImageFolder('sample_data', transform=transform)
print(f"Found {len(dataset)} images in {dataset.classes}")

# Split into train and test (80-20 split)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

print(f"Training samples: {train_size}")
print(f"Testing samples: {test_size}")

# Create data loaders
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False)

# Create model
print("\n🤖 Creating model...")
model = models.resnet18(weights=None)  # No pre-trained weights
model.fc = nn.Linear(512, 2)  # 2 classes: NORMAL, PNEUMONIA
model = model.to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training function
def train_epoch():
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    return running_loss / len(train_loader), 100 * correct / total

# Testing function
def test_model():
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    return 100 * correct / total

# Train the model
print("\n🚀 Starting training...")
print("-" * 30)

num_epochs = 10
best_accuracy = 0

start_time = time.time()

for epoch in range(num_epochs):
    # Train
    train_loss, train_acc = train_epoch()
    
    # Test
    test_acc = test_model()
    
    # Print progress
    print(f"Epoch [{epoch+1}/{num_epochs}]")
    print(f"  Loss: {train_loss:.4f}")
    print(f"  Train Accuracy: {train_acc:.1f}%")
    print(f"  Test Accuracy: {test_acc:.1f}%")
    
    # Save best model
    if test_acc > best_accuracy:
        best_accuracy = test_acc
        torch.save(model.state_dict(), 'model_checkpoint.pth')
        print(f"  💾 Saved best model (accuracy: {best_accuracy:.1f}%)")
    print()

training_time = time.time() - start_time

# Save training info
info = {
    'device': str(device),
    'train_samples': train_size,
    'test_samples': test_size,
    'epochs': num_epochs,
    'best_accuracy': best_accuracy,
    'training_time': training_time,
    'classes': dataset.classes
}

with open('training_info.json', 'w') as f:
    json.dump(info, f, indent=2)

print("=" * 50)
print(f"✅ Training Complete!")
print(f"⏱️  Time: {training_time:.1f} seconds")
print(f"🎯 Best Accuracy: {best_accuracy:.1f}%")
print(f"💾 Model saved as: model_checkpoint.pth")
print(f"📊 Info saved as: training_info.json")
print("=" * 50)