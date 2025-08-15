import torch 
import torch.nn as nn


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
            nn.Sigmoid()  )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x
    def get_weights(self):
        return [val.cpu().numpy() for _, val in self.state_dict().items()]

    def set_weights(self, weights):
        state_dict = self.state_dict()
        for k, v in zip(state_dict.keys(), weights):
            state_dict[k] = torch.tensor(v)
        self.load_state_dict(state_dict, strict=True)


def get_model(input_dim):
    
    return EnhancedAutoencoder(input_dim)
