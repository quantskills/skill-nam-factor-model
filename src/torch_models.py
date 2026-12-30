from __future__ import annotations

from typing import Any
import numpy as np


def _torch():
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise RuntimeError("PyTorch is required. Install it with: pip install torch") from exc
    return torch, nn, DataLoader, TensorDataset


torch, nn, _, _ = _torch()


class TorchRegressor:
    def __init__(self, network: Any, config: dict[str, Any], seed: int):
        torch, _, _, _ = _torch()
        self.torch = torch
        self.network = network
        self.config = config
        self.seed = seed
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and config.get("device") != "cpu" else "cpu"
        )
        self.network.to(self.device)

    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int | None = None):
        torch, nn, DataLoader, TensorDataset = _torch()
        torch.manual_seed(self.seed)
        loader = DataLoader(
            TensorDataset(
                torch.as_tensor(x, dtype=torch.float32),
                torch.as_tensor(y, dtype=torch.float32),
            ),
            batch_size=int(self.config.get("sample_batch_size", 8192)),
            shuffle=True,
        )
        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=float(self.config.get("learning_rate", 1e-3)),
            weight_decay=float(self.config.get("weight_decay", 1e-5)),
        )
        self.network.train()
        for _ in range(int(epochs or self.config.get("epochs", 80))):
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                prediction = self.network(batch_x).squeeze(-1)
                loss = nn.functional.mse_loss(prediction, batch_y)
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), 5.0)
                optimizer.step()
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        torch, _, _, _ = _torch()
        self.network.eval()
        outputs = []
        batch_size = int(self.config.get("sample_batch_size", 8192))
        with torch.no_grad():
            for start in range(0, len(x), batch_size):
                batch = torch.as_tensor(x[start : start + batch_size], dtype=torch.float32)
                outputs.append(self.network(batch.to(self.device)).squeeze(-1).cpu().numpy())
        return np.concatenate(outputs) if outputs else np.empty(0, dtype="float32")


def _mlp(nn, dimensions, dropout):
    layers = []
    for left, right in zip(dimensions[:-1], dimensions[1:]):
        layers.extend([nn.Linear(left, right), nn.LayerNorm(right), nn.GELU()])
        if dropout:
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class Net(nn.Module):
    def __init__(self, input_dim, config):
        super().__init__()
        hidden = int(config.get("nam_hidden_dim", 32))
        dropout = float(config.get("dropout", 0.1))
        self.subnetworks = nn.ModuleList([nn.Sequential(nn.Linear(1, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1)) for _ in range(input_dim)])
        self.bias = nn.Parameter(torch.zeros(1))
        self.scale = nn.Parameter(torch.ones(input_dim))

    def factor_contributions(self, x):
        contributions = [network(x[:, index:index + 1]) * self.scale[index] for index, network in enumerate(self.subnetworks)]
        return torch.cat(contributions, dim=1)

    def forward(self, x):
        return self.factor_contributions(x).sum(dim=1, keepdim=True) + self.bias



def create_nam(input_dim, config, seed):
    torch, _, _, _ = _torch()
    torch.manual_seed(seed)
    return TorchRegressor(Net(input_dim, config), config, seed)
