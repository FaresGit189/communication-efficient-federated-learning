# Communication-Efficient Federated Learning for Handwritten Digit Recognition

An independent, reproducible numerical study of how **local computation, communication frequency, and non-IID client data** influence federated learning on MNIST.



## Full MNIST results — all 60,000 training and 10,000 test images

**12/12 full-dataset jobs succeeded** ([verified GitHub Actions run](https://github.com/FaresGit189/communication-efficient-federated-learning/actions/runs/52550852552)). After 12 FedAvg rounds, mean test accuracy across three seeds was **93.39% (IID, E=1)**, **96.09% (IID, E=3)**, **91.39% (non-IID, E=1)**, and **94.40% (non-IID, E=3)**. All conditions incurred approximately **48.85 MB** of modeled model-weight communication. The higher-local-epoch conditions also performed more computation.

Read the [full-dataset critical analysis](reports/research_report.md#8-full-mnist-validation-measured-results-29-december-2026) and [144 measured round records](results/mnist_full_rounds.csv). The previous 6,000/2,000-image pilot remains below as preliminary work. **Do not conflate pilot and full-dataset results.**

## Verified real-MNIST pilot results (29 December 2026)

All **12 real-MNIST experiments** (IID/non-IID × 1/3 local epochs × 3 seeds) succeeded in [GitHub Actions](https://github.com/FaresGit189/communication-efficient-federated-learning/actions/runs/52549905472). The pilot used 6,000 training images, 2,000 test images, five clients and six global rounds. **Mean final test accuracy:** IID E=1 **77.57%**, IID E=3 **85.18%**, non-IID E=1 **70.17%**, non-IID E=3 **79.00%**. All four conditions transferred approximately **24.42 MB** of modeled model-weight payload over six rounds; E=3 required substantially more local computation.

![Measured pilot learning curves](reports/mnist_pilot_accuracy.svg)

See the [full critical analysis](reports/research_report.md) and [round-level measured data](results/mnist_pilot_rounds.csv). These are **pilot findings**, not a full-scale or statistically conclusive benchmark. Original per-run CSV and configuration artifacts are available in the workflow run for 30 days.

## Start here: reviewer navigation and verification

**[Reproducibility and interpretation guide](reports/REPRODUCIBILITY.md)** explains the repository layout, Windows setup, verification commands, experimental outputs, scientific interpretation, and limitations. **[Research report](reports/research_report.md)** contains the research question, mathematical formulation, and experimental protocol.

The project includes offline unit/integration tests run by [GitHub Actions](.github/workflows/tests.yml). The separate MNIST pilot and full-dataset workflows have each completed 12 successful real-data runs (24 total). Independent verification on the reader's Windows machine has not been performed.

## Research question
How does increasing local training between communication rounds change the relationship between test accuracy and communication volume, and does the relationship differ under heterogeneous client data?

## Method
- **Dataset:** MNIST; training data split among five simulated clients; official test data held out.
- **Model:** 784 → 128 → 10 ReLU multilayer perceptron.
- **Algorithm:** weighted Federated Averaging (FedAvg), with client-local SGD.
- **Conditions:** IID and Dirichlet label-skew non-IID client partitions; 1 vs 3 local epochs.
- **Outcomes:** held-out test accuracy, cross-entropy, number of rounds, and modeled upload/download bytes.
- **Scope:** all clients participate each round; no network latency, packet overhead, privacy guarantees, or real network transport are modeled.

### Mathematical formulation
For client datasets D_k of size n_k, with N = Σ_k n_k, minimize

    F(w) = Σ_k (n_k/N) F_k(w),
    F_k(w) = (1/n_k) Σ_(x,y)∈D_k CE(f_w(x), y).

Each round starts from common weights w_t. Each client performs E epochs of minibatch SGD locally, producing w_(t+1)^k. The server computes

    w_(t+1) = Σ_k (n_k/N) w_(t+1)^k.

We count *modeled* communication as two full model-state transfers per client per round (one download and one upload); this is an approximate payload count, not measured network traffic.

## Quick start
The commands below demonstrate a **separate quick experiment with default subset sizes**; they do not reproduce the published 60k/10k study. For the exact full-study settings, see `.github/workflows/mnist-full.yml` or the reproducibility guide.

Requires Python 3.10+ and internet access for the first MNIST download.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
python -m fedhand.run --partition iid --local-epochs 1 --output results/iid_e1
python -m fedhand.run --partition iid --local-epochs 3 --output results/iid_e3
python -m fedhand.run --partition dirichlet --alpha 0.3 --local-epochs 1 --output results/non_iid_e1
python -m fedhand.run --partition dirichlet --alpha 0.3 --local-epochs 3 --output results/non_iid_e3
python -m fedhand.plot results/iid_e1 results/iid_e3 results/non_iid_e1 results/non_iid_e3 --output results/comparison.png
```

Defaults are **10 rounds**, **10,000 train examples**, **2,000 test examples**, **5 clients**, **seed 42** for quick CPU experiments. Use `--train-limit 0 --test-limit 0` for full MNIST. Keep all other settings identical when comparing methods.

## Experimental protocol
1. Run the four conditions with the same seed, sample limits, model and optimizer.
2. Compare test accuracy **at equal modeled communication volume**, not only at equal rounds.
3. Repeat with seeds 42, 43, 44 to estimate run-to-run variation.
4. Inspect `config.json` and `metrics.csv` for every run. Generate figures using `fedhand.plot`.
5. Discuss differences without claiming causal effects beyond the controlled simulation.

## Findings
**Measured and reported.** The full-data study achieved mean test accuracies of 93.39% (IID E=1), 96.09% (IID E=3), 91.39% (non-IID E=1), and 94.40% (non-IID E=3), across three seeds. See [full data](results/mnist_full_rounds.csv), the [research report](reports/research_report.md), and [successful workflow](https://github.com/FaresGit189/communication-efficient-federated-learning/actions/runs/52550852552). These are descriptive findings, not evidence of statistical significance.

## Reproducibility and limitations
`config.json` captures parameters, library versions, partition sizes, and sample counts. `metrics.csv` stores round-level metrics. Runs use deterministic random seeds where practical, but bitwise reproducibility across hardware/library versions is not guaranteed. The first `train-limit` MNIST examples are used in the quick experiment (not a random sample). Results may not generalize to larger models, actual decentralized peer-to-peer networks, or production federated learning.

## Attribution
MNIST: LeCun, Cortes and Burges, *The MNIST Database of Handwritten Digits*.
FedAvg: McMahan et al. (2017), *Communication-Efficient Learning of Deep Networks from Decentralized Data*, AISTATS.

## License
MIT; see LICENSE.
