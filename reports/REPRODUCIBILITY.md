# Reproducibility and interpretation guide

## What the repository actually does
This is a **simulated federated learning** experiment, not a production federated system. The MNIST training set is split into client-specific subsets. Each client starts a round with the same global model, performs local SGD, and returns model weights to a server. The server combines these weights by training-set size (FedAvg). The official MNIST test set is used for evaluation, never for local training.

## Repository navigation
- `src/fedhand/core.py`: model, deterministic seeding, client partitioning, local SGD, weighted aggregation, evaluation, and byte accounting.
- `src/fedhand/run.py`: command-line experiment configuration and output generation.
- `src/fedhand/plot.py`: accuracy-versus-communication comparison chart.
- `tests/`: offline unit and end-to-end synthetic-data tests.
- `reports/research_report.md`: research question, formulation, experimental design, and results placeholders.
- `results/`: output destination, excluded from version control until curated figures/results are deliberately added.

## Run and verify (Windows PowerShell)
Use Python 3.10+; Python 3.11 is a tested CI target.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m fedhand.run --clients 3 --rounds 1 --train-limit 600 --test-limit 200 --output results/smoke
```

The unit/integration tests use **synthetic data**, so they do not require an MNIST download. The MNIST smoke test needs internet access the first time, downloads data to `data/`, and writes `results/smoke/config.json`, `metrics.csv` and `model.pt`.

## Four-condition experiment (quick pilot)
```powershell
.\.venv\Scripts\python.exe -m fedhand.run --partition iid --local-epochs 1 --output results/iid_e1
.\.venv\Scripts\python.exe -m fedhand.run --partition iid --local-epochs 5 --output results/iid_e5
.\.venv\Scripts\python.exe -m fedhand.run --partition dirichlet --alpha 0.3 --local-epochs 1 --output results/non_iid_e1
.\.venv\Scripts\python.exe -m fedhand.run --partition dirichlet --alpha 0.3 --local-epochs 5 --output results/non_iid_e5
.\.venv\Scripts\python.exe -m fedhand.plot results/iid_e1 results/iid_e5 results/non_iid_e1 results/non_iid_e5 --output results/comparison.png
```

Defaults use 10,000 training examples, 2,000 test examples, 5 clients, 10 rounds, seed 42. For stronger evidence, rerun with `--train-limit 0 --test-limit 0` and seeds 42, 43 and 44. Ensure the output directory differs for each seed and condition.

## Reading the outputs
- `config.json`: actual settings, library versions, client sizes and model payload bytes.
- `metrics.csv`: one row per global round; round 0 is the randomly initialized baseline.
- `accuracy`: correct predictions / test examples; larger is better.
- `loss`: mean held-out cross-entropy; smaller is better.
- `upload_bytes`, `download_bytes`: modeled model-weight payload exchanged during that round.
- `cumulative_bytes`: running sum of upload and download payloads, **not** measured network bandwidth or time.
- `model.pt`: learned model parameters; use only with the corresponding model architecture.

## Scientific interpretation
Compare curves **at the same communication budget**, not only final accuracy. Report the total local optimization work too: E=5 trains more per round than E=1. For the non-IID condition, Dirichlet alpha=0.3 induces label imbalance; it does not represent every kind of real-world client heterogeneity. Multiple seeds are necessary because partitioning and SGD introduce variation.

**Critical limitations:** synthetic federation, all clients participate every round, no actual transport latency, no privacy guarantee or secure aggregation, no client failures, one small neural architecture, and a limited number of conditions. Do not claim superiority or convergence guarantees without measured results and appropriate statistical evidence.

## Verification status
Five offline tests passed in the authoring environment. MNIST download/training was **not verified there** because the environment had no access to the dataset server. GitHub Actions runs offline tests automatically; a successful Actions run verifies the hosted environment, not the user's Windows machine. The real-data smoke test above remains necessary.
