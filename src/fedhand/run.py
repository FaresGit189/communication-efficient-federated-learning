"""CLI experiment runner. Saves raw results and reproducibility metadata."""
import argparse
import csv
import json
import platform
from pathlib import Path
import torch
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import Subset
from .core import (DigitMLP, aggregate, evaluate, model_bytes,
                   partition_indices, seed_everything, train_local)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--clients", type=int, default=5)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--partition", choices=["iid", "dirichlet"], default="iid")
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-limit", type=int, default=10000,
                   help="0 means all 60k MNIST training examples")
    p.add_argument("--test-limit", type=int, default=2000,
                   help="0 means all 10k MNIST test examples")
    p.add_argument("--output", default="results/iid_e1")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return p.parse_args()


def main():
    args = parse_args()
    if args.clients < 1 or args.rounds < 1 or args.local_epochs < 1:
        raise ValueError("clients, rounds, and local-epochs must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    seed_everything(args.seed)
    transform = transforms.ToTensor()
    train_full = datasets.MNIST(args.data_dir, train=True, download=True, transform=transform)
    test_full = datasets.MNIST(args.data_dir, train=False, download=True, transform=transform)
    train = Subset(train_full, range(min(args.train_limit, len(train_full)))) if args.train_limit else train_full
    test = Subset(test_full, range(min(args.test_limit, len(test_full)))) if args.test_limit else test_full
    labels = train_full.targets[:len(train)] if args.train_limit else train_full.targets
    parts = partition_indices(labels, args.clients, args.partition, args.seed, args.alpha)
    model = DigitMLP()
    bytes_per_model = model_bytes(model)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config.update({"torch_version": torch.__version__,
                   "torchvision_version": torchvision.__version__,
                   "python_version": platform.python_version(),
                   "train_samples": len(train), "test_samples": len(test),
                   "model_bytes": bytes_per_model,
                   "client_sizes": [len(x) for x in parts]})
    (out / "config.json").write_text(json.dumps(config, indent=2))
    records = []
    initial = evaluate(model, test, args.batch_size, args.device)
    records.append(dict(round=0, accuracy=initial["accuracy"],
                        loss=initial["loss"], upload_bytes=0,
                        download_bytes=0, cumulative_bytes=0))
    cumulative = 0
    for rnd in range(1, args.rounds + 1):
        states = []
        for client_id, indices in enumerate(parts):
            states.append(train_local(model, train, indices, args.local_epochs,
                                      args.batch_size, args.lr, args.device,
                                      args.seed + rnd * 1000 + client_id))
        model.load_state_dict(aggregate(states, [len(p) for p in parts]))
        metrics = evaluate(model, test, args.batch_size, args.device)
        upload = args.clients * bytes_per_model
        download = args.clients * bytes_per_model
        cumulative += upload + download
        row = dict(round=rnd, accuracy=metrics["accuracy"], loss=metrics["loss"],
                   upload_bytes=upload, download_bytes=download,
                   cumulative_bytes=cumulative)
        records.append(row)
        print(f"round={rnd} accuracy={row['accuracy']:.4f} "
              f"loss={row['loss']:.4f} cumulative_MB={cumulative / 1e6:.2f}", flush=True)
    with (out / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    torch.save(model.state_dict(), out / "model.pt")
    print(f"Saved {out / 'metrics.csv'}")


if __name__ == "__main__":
    main()
