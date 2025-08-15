import flwr as fl
import torch
import numpy as np
from model import EnhancedAutoencoder
import os
from sklearn.metrics import roc_auc_score


input_dim = 4695

normal_files = sorted(os.listdir("features_mfcc/normal"))
abnormal_files = sorted(os.listdir("features_mfcc/abnormal"))

x_val = []
y_val = []

for fname in normal_files:
    x = np.load(f"features_mfcc/normal/{fname}").T.flatten()
    x_val.append(x)
    y_val.append(0)  # Label 0 for normal

for fname in abnormal_files:
    x = np.load(f"features_mfcc/abnormal/{fname}").T.flatten()
    x_val.append(x)
    y_val.append(1)  # Label 1 for abnormal

x_val = torch.tensor(np.stack(x_val), dtype=torch.float32)
y_val = torch.tensor(np.array(y_val), dtype=torch.float32)


global_model = EnhancedAutoencoder(input_dim)

def get_evaluate_fn(model):
    """Return an evaluation function for server-side evaluation."""
    def evaluate(server_round, parameters, config):
        # 1. Set model weights
        model.set_weights(parameters)
        model.eval()
        
        with torch.no_grad():
            outputs = model(x_val)
            loss_fn = torch.nn.MSELoss(reduction="none")
            losses = loss_fn(outputs, x_val).mean(dim=1)  # Per-sample MSE

            # 2. Compute dynamic threshold from "normal" samples (label == 0)
            normal_mask = (y_val == 0)
            normal_errors = losses[normal_mask]
            threshold = normal_errors.mean() + 2 * normal_errors.std()

            # 3. Classify based on threshold
            preds = (losses > threshold).int()
            true = y_val.int()

            # 4. Accuracy
            accuracy = (preds == true).float().mean().item()

            # 5. AUC
            try:
                auc = roc_auc_score(true.cpu().numpy(), losses.cpu().numpy())
            except ValueError:
                auc = 0.0  # Fallback if only one class present in y_val

            # 6. Average loss
            avg_loss = losses.mean().item()

        return avg_loss, {"accuracy": accuracy, "auc": auc}
    return evaluate

fl.server.start_server(
    server_address="127.0.0.1:8080",
    config=fl.server.ServerConfig(num_rounds=15),
    strategy=fl.server.strategy.FedAvg(
        evaluate_fn=get_evaluate_fn(global_model),
    )
)


torch.save({
    
    'model_state_dict': global_model.state_dict(),
    
}, "Model/Dense-AE_mfcc.pth")
print("✅ Global model saved to 'Federated/global_model.pth'")

from torch.utils.data import DataLoader, TensorDataset
from xAI import evaluate_with_xai

val_dataset = TensorDataset(x_val, y_val)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
global_model.to(device)

evaluate_with_xai(global_model, val_loader, device)