"""Offline end-to-end test: no MNIST download required."""
import numpy as np
import torch
from torch.utils.data import TensorDataset
from fedhand.core import DigitMLP, aggregate, evaluate, model_bytes, partition_indices, seed_everything, train_local


def test_one_federated_round_on_synthetic_digits():
    seed_everything(42)
    labels = np.tile(np.arange(10), 6)
    # Artificial easy task: label is encoded in a bright image column.
    images = torch.zeros(60, 1, 28, 28)
    for i, label in enumerate(labels):
        images[i, 0, :, label * 2] = 1.0
    dataset = TensorDataset(images, torch.tensor(labels, dtype=torch.long))
    parts = partition_indices(labels, clients=3, mode="iid", seed=42)
    model = DigitMLP()
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    local = [train_local(model, dataset, part, epochs=1, batch_size=10,
                         lr=0.1, device="cpu", seed=100 + k)
             for k, part in enumerate(parts)]
    model.load_state_dict(aggregate(local, [len(part) for part in parts]))
    metrics = evaluate(model, dataset, batch_size=20, device="cpu")
    assert 0 <= metrics["accuracy"] <= 1
    assert np.isfinite(metrics["loss"])
    assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert model_bytes(model) > 0
