import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt
from torch_lr_finder import LRFinder


class SpectrogramDataset(Dataset):
    def __init__(self, root_dir, mode="train", labels_to_include=["normal"]):
        self.file_paths = []
        self.labels = []
        for label in labels_to_include:
            label_dir = os.path.join(root_dir, label)
            for fname in os.listdir(label_dir):
                if fname.endswith(".npy"):
                    self.file_paths.append(os.path.join(label_dir, fname))
                    self.labels.append(0 if label == "normal" else 1)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        spectrogram = np.load(self.file_paths[idx])
        spectrogram = spectrogram.T
        spectrogram = torch.tensor(spectrogram, dtype=torch.float32)
        # Shape fix: ensure (time_steps, n_mels)
        if spectrogram.ndim == 2:
            return spectrogram, self.labels[idx]
        else:
            raise ValueError("Spectrogram is not 2D")

def get_dataloaders(dataset, batch_size=128, split_ratio=0.8):
    total_size = len(dataset)
    train_size = int(split_ratio * total_size)
    val_size = total_size - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader

class LSTMautoencoder(nn.Module):
    def __init__(self, input_dim=64, hidden_dim=512, latent_dim=128, num_layers=1):
        super(LSTMautoencoder, self).__init__()

        self.encoder_lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim,
                                    num_layers=num_layers, batch_first=True)
        self.fc_enc = nn.Linear(hidden_dim, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(input_size=hidden_dim, hidden_size=input_dim,
                                    num_layers=num_layers, batch_first=True)

    def forward(self, x):
        enc_out, _ = self.encoder_lstm(x)
        last_hidden = enc_out[:, -1, :]  # Last time step
        latent = self.fc_enc(last_hidden)

        dec_input = self.fc_dec(latent).unsqueeze(1).repeat(1, x.shape[1], 1)
        recon, _ = self.decoder_lstm(dec_input)
        return recon

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


dataset = SpectrogramDataset(root_dir="features", labels_to_include=["normal"])
train_loader, val_loader = get_dataloaders(dataset, batch_size=32)

model = LSTMautoencoder(input_dim=64, hidden_dim=128, latent_dim=32).to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

num_epochs = 25

for epoch in range(num_epochs):
    model.train()
    train_loss = 0

    for spectrograms, _ in train_loader:
        spectrograms = spectrograms.to(device)
        recon = model(spectrograms)
        loss = criterion(recon, spectrograms)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for spectrograms, _ in val_loader:
            spectrograms = spectrograms.to(device)
            recon = model(spectrograms)
            loss = criterion(recon, spectrograms)
            val_loss += loss.item()
    avg_val_loss = val_loss / len(val_loader)

    print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

os.makedirs("Model", exist_ok=True)
torch.save({
    'epoch': num_epochs,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'train_loss': avg_train_loss,
    'val_loss': avg_val_loss
}, "Model/LSTM-AE.pth")
