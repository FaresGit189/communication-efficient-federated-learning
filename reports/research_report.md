# Communication-Efficient Federated Learning for Handwritten Digit Recognition

**Status:** Real-MNIST pilot launched via GitHub Actions; results pending verification and analysis.

## Abstract
This study investigates the trade-off between communication volume and classification accuracy in federated learning. A five-client FedAvg simulation trains a handwritten-digit classifier on MNIST under IID and Dirichlet label-skew partitions. Local training epochs are varied while model architecture, optimizer and sample budget are controlled. Quantitative results will be inserted after experiments are executed.

## 1. Introduction
Federated learning trains a shared model from decentralized client datasets without transferring raw examples to a central server. Communication cost and client heterogeneity can affect convergence. This study evaluates those effects in a controlled simulation.

**Research question:** How do the number of local epochs and client label heterogeneity affect test accuracy at a given communication budget?

**Hypothesis (to test, not a result):** More local computation can reduce communication needed to achieve a target accuracy under IID data, but heterogeneity may worsen optimization instability.

## 2. Mathematical model
Let K be the number of clients, D_k each local dataset, n_k = |D_k|, N = Σ_k n_k. We minimize F(w) = Σ_k (n_k/N) F_k(w), where F_k(w) is mean cross-entropy loss on client k. At round t, each client receives w_t, performs E local epochs of SGD, and returns w_(t+1)^k. The server computes w_(t+1) = Σ_k (n_k/N) w_(t+1)^k.

Our modeled communication cost after R rounds with full participation is C(R) = 2 R K B bytes, where B is the serialized tensor payload size estimated as the sum of state tensor sizes. Transport overhead is excluded.

## 3. Experimental design
Dataset: MNIST, official held-out test split. Model: two-layer MLP (784–128–10). Five clients. Pilot conditions: IID vs Dirichlet alpha=0.3, and E=1 vs E=3 local epochs. Fixed SGD learning rate 0.05, batch size 64, seed 42 for initial run; replicate seeds 43 and 44. Automated research pilot uses the first 6,000 training examples and first 2,000 test examples, six global rounds, seeds 42/43/44 (12 runs). These are a deterministic subset of MNIST rather than a class-stratified random subsample. Full-data experiments should be run for stronger conclusions.

**Fairness caveat:** At equal communication rounds, E=3 uses approximately three times as many local training epochs as E=1. Compare both accuracy vs communication and accuracy vs total local optimization work.

## 4. Results
**Pending experiment execution.** Insert measured summary table, plots, uncertainty across seeds and configuration details. Never treat hypotheses as findings.

| Condition | Final accuracy | Cumulative MB | Notes |
|---|---:|---:|---|
| IID, E=1 | TBD | TBD | |
| IID, E=3 | TBD | TBD | |
| Non-IID, E=1 | TBD | TBD | |
| Non-IID, E=3 | TBD | TBD | |

## 5. Discussion and limitations
To complete after reviewing data: discuss whether increasing E reduces communication to target accuracy, whether non-IID clients worsen convergence, how seed variation changes conclusions, and whether results agree with the initial hypothesis. Limitations: full client participation, synthetic partitioning, one model family, no latency simulation, approximate byte counts, no privacy guarantee, and no decentralized peer-to-peer protocol.

## 6. References
1. McMahan, B. et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS.
2. LeCun, Y. et al. The MNIST Database of Handwritten Digits.

## 7. Execution provenance

The [MNIST research pilot workflow](../.github/workflows/mnist-research.yml) runs 12 independently configured real-MNIST experiments on GitHub-hosted CPU runners and uploads each run's `config.json` and `metrics.csv` as workflow artifacts. The dataset is fetched at runtime using torchvision. Artifacts are retained for 30 days; conclusions must not be written until runs succeed and the raw outputs have been inspected. CI tests and synthetic integration tests are separate from this empirical study.
