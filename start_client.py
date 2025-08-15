import sys
from FL_client import FederatedClient

import flwr as fl

if __name__ == "__main__":
    client_id = int(sys.argv[1])  
    input_dim = 4695  
    client = FederatedClient(client_id=client_id, input_dim=input_dim, device="cpu")
    fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=client)