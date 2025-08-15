import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import shap
from sklearn.decomposition import PCA

# === 1. Dataset for Flattened MFCCs ===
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
        spectrogram = spectrogram.T.flatten()
        if self.scaler is not None:
            spectrogram = self.scaler.transform([spectrogram])[0]
        return torch.tensor(spectrogram, dtype=torch.float32), self.labels[idx]

# === 2. Autoencoder Definition (Same) ===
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
            nn.Sigmoid()  # Use Identity if input wasn't scaled to [0, 1]
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

# === 3. Load Model & Dataset ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

sample = np.load(os.path.join("features_mfcc", "normal", os.listdir("features_mfcc/normal")[0])).T.flatten()
input_dim = sample.shape[0]

scaler = StandardScaler()
test_dataset = SpectrogramDataset(root_dir="features_mfcc", labels_to_include=["normal", "abnormal"], scaler=scaler)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

model = EnhancedAutoencoder(input_dim=input_dim).to(device)
checkpoint = torch.load("Model/Dense-AE_mfcc.pth", map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# === 4. Evaluate ===
criterion = nn.MSELoss(reduction='mean')
reconstruction_errors = []
true_labels = []

with torch.no_grad():
    for spectrogram, label in test_loader:
        spectrogram = spectrogram.to(device)
        output = model(spectrogram)
        loss = criterion(output, spectrogram).item()
        reconstruction_errors.append(loss)
        true_labels.append(label.item())

errors = np.array(reconstruction_errors)
labels = np.array(true_labels)

# === 5. Error Distribution Plot ===
normal_errors = errors[labels == 0]
abnormal_errors = errors[labels == 1]

threshold = np.mean(normal_errors) + 2 * np.std(normal_errors)

plt.figure(figsize=(8, 5))
plt.hist(normal_errors, bins=50, alpha=0.6, label='Normal', color='green')
plt.hist(abnormal_errors, bins=50, alpha=0.6, label='Abnormal', color='red')
plt.axvline(threshold, color='black', linestyle='--', label='Mean + 2*STD')
plt.title("Reconstruction Error Distribution (MFCC AE)")
plt.xlabel("Reconstruction MSE")
plt.ylabel("Frequency")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# === 6. Classification Metrics ===
predicted_labels = (errors > threshold).astype(int)

print("\nClassification Report:")
print(classification_report(labels, predicted_labels, target_names=["Normal", "Abnormal"]))

print("Confusion Matrix:")
print(confusion_matrix(labels, predicted_labels))

# === 7. ROC Curve ===
fpr, tpr, _ = roc_curve(labels, errors)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}', color='darkorange')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (MFCC Autoencoder)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

from sklearn.decomposition import PCA

# === Reduce dimensionality for SHAP ===
num_shap_samples = 25
shap_inputs = []
shap_labels = []

for i, (spectrogram, label) in enumerate(test_loader):
    if i >= num_shap_samples:
        break
    shap_inputs.append(spectrogram[0].numpy())
    shap_labels.append(label.item())

shap_inputs = np.stack(shap_inputs)

# === Apply PCA to reduce dimensions (max 25 components) ===
n_components = min(10, shap_inputs.shape[0], shap_inputs.shape[1])  # safe choice
pca = PCA(n_components=n_components)
shap_inputs_reduced = pca.fit_transform(shap_inputs)

# === Define prediction function ===
def model_predict(input_array):
    input_tensor = torch.tensor(pca.inverse_transform(input_array), dtype=torch.float32).to(device)
    with torch.no_grad():
        output = model(input_tensor)
        loss_fn = nn.MSELoss(reduction="none")
        losses = loss_fn(output, input_tensor)
        return losses.mean(dim=1).cpu().numpy().reshape(-1, 1)

# === Run SHAP with reduced input ===
explainer = shap.Explainer(model_predict, shap_inputs_reduced)
shap_values = explainer(shap_inputs_reduced)

# === Plot SHAP bar chart ===
shap.plots.bar(shap_values[0], max_display=10)

# === Step 1: Get top contributing PCA component from SHAP
# Get mean absolute SHAP values across all features
mean_shap = np.abs(shap_values.values).mean(axis=0)  # shape: (10,)
top_pca_idx = np.argmax(mean_shap)

print(f"🔍 Top PCA Component (by SHAP importance): {top_pca_idx}")

# === Step 2: Map this PCA component to original MFCC feature importance
top_component_weights = np.abs(pca.components_[top_pca_idx])  # shape: (4695,)

# === Step 3: Get top 20 MFCC bins contributing to that component
top_feature_indices = np.argsort(top_component_weights)[-20:][::-1]

print("🎯 Top Contributing MFCC Feature Indices:")
for idx in top_feature_indices:
    mfcc_bin = idx % 15 # assuming 13 MFCCs per frame
    frame_num = idx // 15
    print(f"Feature {idx} → MFCC_{mfcc_bin} from Frame {frame_num}")

top_pca_idx = 0
top_pca_component = np.abs(pca.components_[top_pca_idx])  # Get absolute weights

# --- Map back to MFCC bin and frame ---
num_mfcc = 15
num_frames = len(top_pca_component) // num_mfcc

# Create 2D matrix (MFCC_bin, frame) for visualization
heatmap = np.zeros((num_mfcc, num_frames))

for feature_idx, importance in enumerate(top_pca_component):
    mfcc_bin = feature_idx % num_mfcc
    frame = feature_idx // num_mfcc
    heatmap[mfcc_bin, frame] = importance

# --- Plot Heatmap ---
plt.figure(figsize=(12, 6))
plt.imshow(heatmap, aspect='auto', origin='lower', cmap='inferno')
plt.colorbar(label='Importance')
plt.xlabel('Frame Index (Time)')
plt.ylabel('MFCC Coefficient')
plt.title('SHAP Importance Heatmap for Top PCA Component')
plt.tight_layout()
plt.show()    