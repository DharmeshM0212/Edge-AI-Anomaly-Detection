import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.preprocessing import StandardScaler

# === 1. Dataset ===
class SpectrogramDataset(Dataset):
    def __init__(self, root_dir, mode="train", labels_to_include=["normal"], scaler=None):
        self.file_paths = []
        self.labels = []
        self.scaler = scaler

        for label in labels_to_include:
            label_dir = os.path.join(root_dir, label)
            for fname in os.listdir(label_dir):
                if fname.endswith(".npy"):
                    self.file_paths.append(os.path.join(label_dir, fname))
                    self.labels.append(0 if label == "normal" else 1)

        # Fit scaler if provided
        if self.scaler is not None:
            all_data = [np.load(fp).T.flatten() for fp in self.file_paths]
            self.scaler.fit(all_data)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        spectrogram = np.load(self.file_paths[idx])
        spectrogram = spectrogram.T.flatten()  # Flatten to 1D

        if self.scaler is not None:
            spectrogram = self.scaler.transform([spectrogram])[0]

        return torch.tensor(spectrogram, dtype=torch.float32), self.labels[idx]

# === 2. Dataloader Split Helper ===
def get_dataloaders(dataset, batch_size=64, split_ratio=0.8):
    total_size = len(dataset)
    train_size = int(split_ratio * total_size)
    val_size = total_size - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader

# === 3. Enhanced Feedforward Autoencoder ===
class EnhancedAutoencoder(nn.Module):
    def __init__(self, input_dim):
        super(EnhancedAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.1),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.1),
            nn.Linear(128, input_dim),
            nn.Sigmoid()  # Use Identity() if input isn't scaled between 0 and 1
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

# === 4. Main Training Code ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 🔹 Load a sample from MFCC dataset
sample = np.load(os.path.join("features_mfcc", "normal", os.listdir("features_mfcc/normal")[0])).T.flatten()
input_dim = sample.shape[0]

# 🔹 Standardization
scaler = StandardScaler()
dataset = SpectrogramDataset(root_dir="features_mfcc", labels_to_include=["normal"], scaler=scaler)
train_loader, val_loader = get_dataloaders(dataset, batch_size=64)

model = EnhancedAutoencoder(input_dim=input_dim).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

num_epochs = 45

for epoch in range(num_epochs):
    model.train()
    total_train_loss = 0

    for spectrograms, _ in train_loader:
        spectrograms = spectrograms.to(device)
        outputs = model(spectrograms)
        loss = criterion(outputs, spectrograms)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_train_loss += loss.item()

    avg_train_loss = total_train_loss / len(train_loader)

    model.eval()
    total_val_loss = 0
    with torch.no_grad():
        for spectrograms, _ in val_loader:
            spectrograms = spectrograms.to(device)
            outputs = model(spectrograms)
            loss = criterion(outputs, spectrograms)
            total_val_loss += loss.item()

    avg_val_loss = total_val_loss / len(val_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

# === 5. Save the Model ===
os.makedirs("Model", exist_ok=True)
torch.save({
    'epoch': num_epochs,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'train_loss': avg_train_loss,
    'val_loss': avg_val_loss
}, "Model/Dense-AE_mfcc.pth")
