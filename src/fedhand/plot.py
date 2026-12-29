"""Plot test accuracy against communication bytes for multiple runs."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="Directories containing metrics.csv")
    parser.add_argument("--output", default="results/comparison.png")
    args = parser.parse_args()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for directory in args.runs:
        with (Path(directory) / "metrics.csv").open() as f:
            rows = list(csv.DictReader(f))
        ax.plot([float(r["cumulative_bytes"]) / 1e6 for r in rows],
                [float(r["accuracy"]) for r in rows], marker="o",
                label=Path(directory).name)
    ax.set(xlabel="Cumulative communication (MB, uploads + downloads)",
           ylabel="MNIST test accuracy", title="Accuracy vs communication")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    print(args.output)


if __name__ == "__main__":
    main()
