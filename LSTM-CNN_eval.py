import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt

# === 1. Dataset for Flattened Spectrograms ===
class SpectrogramDataset(Dataset):
    def __init__(self, root_dir, labels_to_include=["normal", "abnormal"], scaler=None):
        self.file_paths = []
        self.labels = []
        self.scaler = scaler

        for label in labels_to_include:
            label_dir = os.path.join(root_dir, label)
            for fname in os.listdir(label_dir):
                if fname.endswith(".npy"):
                    self.file_paths.append(os.path.join(label_dir, fname))
                    self.labels.append(0 if label == "normal" else 1)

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

# === 2. Model Definition ===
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
            nn.Sigmoid()  # Use Identity() if your input isn't in [0,1]
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

def get_dataloader(root_dir, batch_size=1, labels_to_include=["normal", "abnormal"], scaler=None, shuffle=False):
    dataset = SpectrogramDataset(root_dir=root_dir, labels_to_include=labels_to_include, scaler=scaler)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return loader


# === 3. Setup & Load Model ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load one sample to infer input dim
sample = np.load(os.path.join("features", "normal", os.listdir("features/normal")[0])).T.flatten()
input_dim = sample.shape[0]
scaler = StandardScaler()
test_dataset = SpectrogramDataset(root_dir="features", labels_to_include=["normal", "abnormal"], scaler=scaler)
test_loader = get_dataloader(root_dir="features", batch_size=1, labels_to_include=["normal", "abnormal"], scaler=scaler)


model = EnhancedAutoencoder(input_dim=input_dim).to(device)
checkpoint = torch.load("Model/Dense-AE.pth", map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

criterion = nn.MSELoss(reduction='mean')
reconstruction_errors = []
true_labels = []

with torch.no_grad():
    for spectrogram, label in test_loader:
        spectrogram = spectrogram.to(device)
        output = model(spectrogram)
        loss = criterion(output, spectrogram).item()
        reconstruction_errors.append(loss)
        true_labels.append(label)

errors = np.array(reconstruction_errors)
labels = np.array(true_labels).ravel()

# === 5. Plot Error Distribution ===
normal_errors = errors[labels == 0]
abnormal_errors = errors[labels == 1]

plt.figure(figsize=(8, 5))
plt.hist(normal_errors, bins=50, alpha=0.6, label='Normal', color='green')
plt.hist(abnormal_errors, bins=50, alpha=0.6, label='Abnormal', color='red')
plt.axvline(np.mean(normal_errors) + 2*np.std(normal_errors), color='black', linestyle='--', label='Mean + 2*STD')
plt.title("Reconstruction Error Distribution")
plt.xlabel("Reconstruction MSE")
plt.ylabel("Frequency")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()