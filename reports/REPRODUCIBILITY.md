# Reproducibility and interpretation guide

## What the repository actually does
This is a **simulated federated learning** experiment, not a production federated system. The MNIST training set is split into client-specific subsets. Each client starts a round with the same global model, performs local SGD, and returns model weights to a server. The server combines these weights by training-set size (FedAvg). The official MNIST test set is used for evaluation, never for local training.

## Repository navigation
- `src/fedhand/core.py`: model, deterministic seeding, client partitioning, local SGD, weighted aggregation, evaluation, and byte accounting.
- `src/fedhand/run.py`: command-line experiment configuration and output generation.
- `src/fedhand/plot.py`: accuracy-versus-communication comparison chart.
- `tests/`: offline unit and end-to-end synthetic-data tests.
- `reports/research_report.md`: research question, formulation, experimental design, completed pilot results, and completed full-dataset results.
- `results/`: output destination; curated measured CSV results are tracked in version control, while generated model checkpoints and ad hoc run outputs are not.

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
.\.venv\Scripts\python.exe -m fedhand.run --partition iid --local-epochs 3 --output results/iid_e3
.\.venv\Scripts\python.exe -m fedhand.run --partition dirichlet --alpha 0.3 --local-epochs 1 --output results/non_iid_e1
.\.venv\Scripts\python.exe -m fedhand.run --partition dirichlet --alpha 0.3 --local-epochs 3 --output results/non_iid_e3
.\.venv\Scripts\python.exe -m fedhand.plot results/iid_e1 results/iid_e3 results/non_iid_e1 results/non_iid_e3 --output results/comparison.png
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
Compare curves **at the same communication budget**, not only final accuracy. Report the total local optimization work too: E=3 trains approximately three times as many local passes per round as E=1. For the non-IID condition, Dirichlet alpha=0.3 induces label imbalance; it does not represent every kind of real-world client heterogeneity. Multiple seeds are necessary because partitioning and SGD introduce variation.

**Critical limitations:** synthetic federation, all clients participate every round, no actual transport latency, no privacy guarantee or secure aggregation, no client failures, one small neural architecture, and a limited number of conditions. Do not claim superiority or convergence guarantees without measured results and appropriate statistical evidence.

## Verification status
Five offline tests passed in the authoring environment, and GitHub Actions CI succeeded. The local authoring environment could not download MNIST, but **both GitHub-hosted real-MNIST studies completed successfully (12 pilot jobs and 12 full-dataset jobs)**. These runs verify the hosted training path, not the user's Windows machine. The smoke test above is optional for independently verifying a local Windows setup.

## Reproduce the published full-MNIST study
The published full-data results were produced using `--train-limit 0 --test-limit 0 --clients 5 --rounds 12 --alpha 0.3`, with `--partition` set to `iid` or `dirichlet`, `--local-epochs` set to `1` or `3`, and `--seed` set to `42`, `43`, or `44`. These twelve combinations are encoded in [the full-study workflow](../.github/workflows/mnist-full.yml). Run each combination with its own output directory. The results are available in [the 144-row round-metrics CSV](../results/mnist_full_rounds.csv) and interpreted in [the research report](research_report.md#8-full-mnist-validation-measured-results-29-december-2026). The full-study results use all 60,000 official MNIST training and all 10,000 official test images. Each run includes 12 trained rounds; round-zero metrics are present in original workflow artifacts but not in the curated CSV. The CSV values were transcribed from four-decimal stdout logs and are not full-precision archival outputs.
