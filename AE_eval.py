import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader,random_split
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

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
    
def get_dataloader(root_dir, batch_size=1, labels_to_include=["normal", "abnormal"], shuffle=False):
    
    dataset = SpectrogramDataset(root_dir=root_dir, labels_to_include=labels_to_include)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return loader
    
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LSTMautoencoder(input_dim=64, hidden_dim=128, latent_dim=32).to(device)

checkpoint = torch.load("Model/LSTM-AE.pth", map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()      

test_dataset = SpectrogramDataset(root_dir="features", labels_to_include=["normal", "abnormal"])
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
reconstruction_errors = []
true_labels = []

with torch.no_grad():
    for spectrogram, label in test_loader:
        spectrogram = spectrogram.to(device)
        recon = model(spectrogram)
        loss = F.mse_loss(recon, spectrogram, reduction='mean').item()
        reconstruction_errors.append(loss)
        true_labels.append(label)

errors = np.array(reconstruction_errors)
labels = np.array(true_labels).ravel()  


normal_errors = errors[labels == 0]
threshold = normal_errors.mean() + 2 * normal_errors.std()

predicted_labels = (errors > threshold).astype(int)

print("Confusion Matrix:\n", confusion_matrix(labels, predicted_labels))
print("\nClassification Report:\n", classification_report(labels, predicted_labels, digits=4))


fpr, tpr, _ = roc_curve(labels, errors)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve for Anomaly Detection")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
