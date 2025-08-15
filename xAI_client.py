# xai_evaluator.py

import torch
import shap
import numpy as np
import matplotlib.pyplot as plt
import os
import json
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

def evaluate_with_xai_client(model, dataloader, device, client_name, scaler=None, num_shap_samples=15, num_mfcc=15):
    model.eval()
    criterion = torch.nn.MSELoss(reduction='mean')
    reconstruction_errors, true_labels = [], []

    # Create output directory for this client
    output_dir = os.path.join("client_xai_outputs", client_name)
    os.makedirs(output_dir, exist_ok=True)

    # === Reconstruction error calculation
    with torch.no_grad():
        for spectrogram, label in dataloader:
            spectrogram = spectrogram.to(device)
            output = model(spectrogram)
            loss = criterion(output, spectrogram).item()
            reconstruction_errors.append(loss)
            true_labels.append(label.item())

    errors = np.array(reconstruction_errors)
    labels = np.array(true_labels)

    # === Threshold
    normal_errors = errors[labels == 0]
    threshold = np.mean(normal_errors) + 2 * np.std(normal_errors)

    # === Predict
    predicted_labels = (errors > threshold).astype(int)

    # === Save classification report
    report = classification_report(labels, predicted_labels, target_names=["Normal", "Abnormal"], output_dict=True)
    with open(os.path.join(output_dir, "classification_report.json"), "w") as f:
        json.dump(report, f, indent=4)

    # === Save confusion matrix
    cm = confusion_matrix(labels, predicted_labels)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["Normal", "Abnormal"], yticklabels=["Normal", "Abnormal"])
    plt.title(f"Confusion Matrix - {client_name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
    plt.close()

    # === Save ROC curve
    fpr, tpr, _ = roc_curve(labels, errors)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}', color='darkorange')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {client_name}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "roc_curve.png"))
    plt.close()

    # === SHAP Input sampling
    shap_inputs = []
    for i, (spectrogram, _) in enumerate(dataloader):
        if i >= num_shap_samples:
            break
        shap_inputs.append(spectrogram[0].cpu().numpy())
    shap_inputs = np.stack(shap_inputs)

    n_components = min(10, shap_inputs.shape[0], shap_inputs.shape[1])
    pca = PCA(n_components=n_components)
    shap_inputs_reduced = pca.fit_transform(shap_inputs)

    def model_predict(x):
        x = torch.tensor(pca.inverse_transform(x), dtype=torch.float32).to(device)
        with torch.no_grad():
            out = model(x)
            loss = torch.nn.functional.mse_loss(out, x, reduction="none")
            return loss.mean(dim=1).cpu().numpy().reshape(-1, 1)

    explainer = shap.Explainer(model_predict, shap_inputs_reduced)
    shap_values = explainer(shap_inputs_reduced)

    # Save SHAP bar plot
    shap.plots.bar(shap_values[0], max_display=10, show=False)
    plt.title(f"SHAP Bar - {client_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_bar_plot.png"))
    plt.close()

    # === PCA Feature Mapping
    top_idx = np.argmax(np.abs(shap_values.values).mean(axis=0))
    top_weights = np.abs(pca.components_[top_idx])
    top_feature_indices = np.argsort(top_weights)[-20:][::-1]

    mfcc_mapping = []
    for idx in top_feature_indices:
        mfcc_bin = idx % num_mfcc
        frame = idx // num_mfcc
        mfcc_mapping.append({
            "feature_index": int(idx),
            "mapped_mfcc": int(mfcc_bin),
            "frame": int(frame)
        })

    with open(os.path.join(output_dir, "top_contributing_features.json"), "w") as f:
        json.dump(mfcc_mapping, f, indent=4)

    # === SHAP Heatmap
    num_frames = len(top_weights) // num_mfcc
    heatmap = np.zeros((num_mfcc, num_frames))
    for idx, val in enumerate(top_weights):
        mfcc_bin = idx % num_mfcc
        frame = idx // num_mfcc
        heatmap[mfcc_bin, frame] = val

    plt.figure(figsize=(12, 6))
    plt.imshow(heatmap, aspect='auto', origin='lower', cmap='inferno')
    plt.colorbar(label='Importance')
    plt.xlabel('Frame Index (Time)')
    plt.ylabel('MFCC Coefficient')
    plt.title(f'SHAP Heatmap - {client_name}')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "shap_heatmap.png"))
    plt.close()
