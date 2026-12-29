"""Federated averaging, data partitions and communication accounting."""
import copy
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset


class DigitMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(784, 128),
                                 nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.net(x)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def partition_indices(labels, clients, mode, seed, alpha=0.3):
    """Disjoint client indices; IID or Dirichlet label-skew non-IID."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    partitions = [[] for _ in range(clients)]
    if mode == "iid":
        shuffled = rng.permutation(len(labels))
        return [part.astype(int).tolist() for part in np.array_split(shuffled, clients)]
    if mode != "dirichlet":
        raise ValueError("mode must be iid or dirichlet")
    for cls in np.unique(labels):
        ids = rng.permutation(np.flatnonzero(labels == cls))
        shares = rng.dirichlet(np.full(clients, alpha))
        cuts = (np.cumsum(shares)[:-1] * len(ids)).astype(int)
        for client, chunk in enumerate(np.split(ids, cuts)):
            partitions[client].extend(chunk.tolist())
    for part in partitions:
        rng.shuffle(part)
    if any(not part for part in partitions):
        raise ValueError("Empty client partition: try a larger alpha or different seed")
    return partitions


def aggregate(states, sizes):
    """Weighted FedAvg over floating tensors; buffers copied from largest client."""
    if not states or len(states) != len(sizes) or sum(sizes) <= 0:
        raise ValueError("Invalid aggregation inputs")
    total = float(sum(sizes))
    output = {}
    largest = int(np.argmax(sizes))
    for key in states[0]:
        tensor = states[0][key]
        if tensor.is_floating_point():
            output[key] = sum(state[key] * (size / total)
                              for state, size in zip(states, sizes))
        else:
            output[key] = states[largest][key].clone()
    return output


def train_local(global_model, dataset, indices, epochs, batch_size, lr, device, seed):
    model = copy.deepcopy(global_model).to(device)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size,
                        shuffle=True, generator=generator, num_workers=0)
    for _ in range(epochs):
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(images), targets)
            loss.backward()
            optimizer.step()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def evaluate(model, dataset, batch_size, device):
    model.to(device).eval()
    correct, total, loss_sum = 0, 0, 0.0
    for images, targets in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        loss_sum += nn.functional.cross_entropy(logits, targets, reduction="sum").item()
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += len(targets)
    return {"accuracy": correct / total, "loss": loss_sum / total}


def model_bytes(model):
    return sum(t.numel() * t.element_size() for t in model.state_dict().values())
