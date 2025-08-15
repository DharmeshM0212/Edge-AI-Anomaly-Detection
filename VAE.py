# model_vae.py
import torch
import torch.nn as nn
from typing import List, Tuple

class VariationalAutoencoder(nn.Module):
    """
    VAE for flattened MFCC vectors.
    Default behavior:
      - model(x) returns only reconstruction (for eval/inference)
      - model(x, return_latent=True) returns (recon, mu, logvar) (for training)
    Includes get_weights/set_weights helpers for Flower.
    """
    def __init__(self, input_dim: int, latent_dim: int = 32, hidden1: int = 128, hidden2: int = 64):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Encoder: x -> h -> (mu, logvar)
        self.encoder_backbone = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.BatchNorm1d(hidden1),
            nn.Dropout(0.1),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden2),
            nn.Dropout(0.1),
        )
        self.enc_mu = nn.Linear(hidden2, latent_dim)
        self.enc_logvar = nn.Linear(hidden2, latent_dim)

        # Decoder: z -> h -> x_hat
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden2),
            nn.Dropout(0.1),
            nn.Linear(hidden2, hidden1),
            nn.ReLU(),
            nn.BatchNorm1d(hidden1),
            nn.Dropout(0.1),
            nn.Linear(hidden1, input_dim),
            nn.Sigmoid(),  # keep as in AE; if inputs not scaled to [0,1], replace with Identity
        )

    # --- VAE core ---
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder_backbone(x)
        mu = self.enc_mu(h)
        logvar = self.enc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor, return_latent: bool = False):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        if return_latent:
            return recon, mu, logvar
        return recon

    # --- Flower helpers (numpy weight exchange) ---
    def get_weights(self) -> List:
        return [p.detach().cpu().numpy() for p in self.state_dict().values()]

    def set_weights(self, weights: List) -> None:
        # map incoming numpy arrays to state_dict keys in order
        state_dict = self.state_dict()
        new_state = {}
        for (k, v), w in zip(state_dict.items(), weights):
            new_state[k] = torch.tensor(w, dtype=v.dtype)
        self.load_state_dict(new_state, strict=True)


def vae_loss(recon_x: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta: float = 1e-3):
    # Reconstruction: MSE over batch (mean); KL: analytic for diagonal Gaussians (mean per batch)
    recon = nn.functional.mse_loss(recon_x, x, reduction="mean")
    # KL per sample, average over batch
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + beta * kl, {"recon": recon.item(), "kl": kl.item()}
