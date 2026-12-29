import numpy as np
import torch
from fedhand.core import DigitMLP, aggregate, model_bytes, partition_indices


def test_iid_disjoint_complete():
    labels = np.arange(103) % 10
    parts = partition_indices(labels, 5, "iid", 42)
    flat = [i for p in parts for i in p]
    assert sorted(flat) == list(range(103))
    assert max(map(len, parts)) - min(map(len, parts)) <= 1


def test_dirichlet_disjoint_complete():
    labels = np.repeat(np.arange(10), 100)
    parts = partition_indices(labels, 5, "dirichlet", 42, alpha=0.5)
    assert sorted(i for p in parts for i in p) == list(range(1000))


def test_weighted_average():
    states = [{"w": torch.tensor([1., 3.])},
              {"w": torch.tensor([5., 7.])}]
    result = aggregate(states, [1, 3])
    assert torch.allclose(result["w"], torch.tensor([4., 6.]))


def test_model_shape_and_bytes():
    model = DigitMLP()
    assert model(torch.zeros(2, 1, 28, 28)).shape == (2, 10)
    assert model_bytes(model) > 0
