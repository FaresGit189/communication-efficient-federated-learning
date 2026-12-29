# Communication-Efficient Federated Learning for Handwritten Digit Recognition

**Status:** Real-MNIST pilot completed successfully: 12/12 GitHub-hosted runs; quantitative results below. Further full-data validation remains outstanding.

## Abstract
This study investigates the trade-off between communication volume and classification accuracy in federated learning. A five-client FedAvg simulation trains a handwritten-digit classifier on MNIST under IID and Dirichlet label-skew partitions. Local training epochs are varied while model architecture, optimizer and sample budget are controlled. A completed 12-run MNIST pilot provides measured results and a preliminary comparison; larger-scale experiments remain necessary.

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

## 4. Measured results — completed real-MNIST pilot

All **12/12** GitHub Actions jobs completed successfully on 29 December 2026 ([execution record](https://github.com/FaresGit189/communication-efficient-federated-learning/actions/runs/52549905472)). The experiment used 6,000 MNIST training examples, 2,000 official MNIST test examples, 5 simulated clients, 6 FedAvg rounds, SGD learning rate 0.05, batch size 64, and three random seeds (42, 43, 44). Dirichlet label-skew alpha was 0.3. Every job downloaded genuine MNIST through torchvision and uploaded its raw `metrics.csv` and `config.json` to GitHub Actions artifacts. The version-controlled [round-by-round dataset](../results/mnist_pilot_rounds.csv) is a four-decimal transcription of the job logs (72 measured rounds), not synthetic measurements. The original full-precision artifacts are retained temporarily by GitHub Actions.

| Client partition | Local epochs | Final accuracy, mean ± sample SD (n=3) | Final test loss, mean (approx.) | Modeled communication |
|---|---:|---:|---:|---:|
| IID | 1 | **77.57% ± 0.24 pp** | 0.979 | 24.42 MB |
| IID | 3 | **85.18% ± 0.28 pp** | 0.533 | 24.42 MB |
| Dirichlet α=0.3 | 1 | **70.17% ± 1.68 pp** | 1.065 | 24.42 MB |
| Dirichlet α=0.3 | 3 | **79.00% ± 3.85 pp** | 0.696 | 24.42 MB |

SD is the **sample standard deviation of the three final accuracies**, not a confidence interval. Accuracy and loss are evaluated on the same fixed 2,000-example MNIST test subset. Loss averages are rounded from four-decimal logged values. MB uses decimal units (10^6 bytes).

**Measured accuracy differences at six rounds:**
- Increasing local epochs from 1 to 3 improved mean final accuracy by **7.62 percentage points** for IID and **8.83 points** for non-IID, at the same *modeled* number of communication bytes.
- Holding epochs at 1, label-skew reduced mean final accuracy by **7.40 points** compared with IID; at 3 epochs the difference was **6.18 points**.
- The non-IID E=3 condition had much greater between-seed variability (3.85 pp SD) than IID E=3 (0.28 pp SD), consistent with partition sensitivity, but three seeds are insufficient for precise uncertainty estimates.

**Communication to 75% test accuracy:** IID E=3 reached 75% in round 2 for all seeds (about **8.14 MB**). IID E=1 reached it in rounds 5, 6, and 6 (about **20.35–24.42 MB**). Non-IID E=3 reached it in rounds 4, 6, and 5 (about **16.28–24.42 MB**). Non-IID E=1 **did not reach 75%** within the six-round observation window; its required communication is unknown, not zero or infinite.

## 5. Discussion, interpretation, and limitations

### Interpretation
The pilot supports the *within-six-round* claim that more local computation can improve accuracy per transmitted model byte in both tested partition settings. This is not an unqualified efficiency gain: E=3 performs roughly triple the local training passes per round compared with E=1, and CPU time, energy, memory pressure, and device heterogeneity were **not measured**. A fair system-level comparison must account for compute and communication together.

The IID–non-IID performance gap is compatible with client drift under label imbalance, but the present experiment cannot isolate drift mechanistically or prove it causes the observed gap. Dirichlet partitions also change client dataset sizes, affecting optimization and aggregation. The notably variable non-IID E=3 outcomes reinforce that a single favorable seed would give an overconfident picture.

### Communication accounting
For this full-participation simulation, cumulative payload cost is `2 × rounds × 5 clients × model_bytes`. At six rounds it was approximately **24.42 MB** for every condition. This includes uploads and downloads of uncompressed model state tensors, and excludes network protocol headers, optimizer state, transport retries, serialization overhead, latency, and setup. It is **not** a measurement of network traffic, throughput, or wall-clock communication.

### Threats to validity
1. **Limited training scale:** only the first 6,000 of 60,000 MNIST training samples, first 2,000 of 10,000 test samples, and six rounds; this is a pilot rather than a full benchmark.
2. **Statistical uncertainty:** three random seeds and one fixed test subset. Differences are descriptive, not statistically conclusive.
3. **Compute confounding:** E=3 spends more computation per round. Equal-byte comparisons are not equal-FLOP or equal-wall-time comparisons.
4. **Simulation realism:** all clients participate every round, and client updates are centrally simulated; there are no real distributed devices, bandwidth constraints, failures, privacy guarantees, or secure aggregation.
5. **Data heterogeneity:** Dirichlet alpha=0.3 models label skew only; it does not span feature shift, domain shift, or temporal drift.
6. **Model and hyperparameter scope:** one small MLP, one learning rate and batch size; results may not generalize to other models or datasets.
7. **Test reuse:** repeated inspection of the same test subset can lead to informal tuning bias. A validation split should be used for model selection in expanded studies.

### Recommended next experiment
Run all 60,000 training and 10,000 test examples, extend training to 20–50 rounds, use at least five seeds, log client label distributions, local SGD steps and wall-clock time, and compare against a centralized baseline and a no-federation baseline. Evaluate multiple Dirichlet alpha values and target-accuracy communication budgets. Treat this pilot as preliminary evidence rather than a completed generalizable claim.

## 6. References
1. McMahan, B. et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS.
2. LeCun, Y. et al. The MNIST Database of Handwritten Digits.

## 7. Execution provenance

The [MNIST research pilot workflow](../.github/workflows/mnist-research.yml) runs 12 independently configured real-MNIST experiments on GitHub-hosted CPU runners and uploads each run's `config.json` and `metrics.csv` as workflow artifacts. The dataset is fetched at runtime using torchvision. Artifacts are retained for 30 days. All 12 jobs succeeded; the reported summary was computed from their round-by-round stdout logs. The original uploaded CSV/config artifacts should also be archived outside GitHub Actions for long-term preservation. CI tests and synthetic integration tests are separate from this empirical study.

## Full-dataset validation (initiated 29 December 2026)

A separate [full-MNIST workflow](https://github.com/FaresGit189/communication-efficient-federated-learning/actions/runs/52550852552) has been launched to use **all 60,000 training images and all 10,000 test images**, with 5 clients, 12 communication rounds, IID versus Dirichlet alpha 0.3, 1 versus 3 local epochs, and seeds 42/43/44 (12 full-dataset jobs). The full study is distinct from the 6,000/2,000-image pilot above. **Results are pending; the pilot's percentages must not be described as full-dataset results.** Each full-dataset job will upload its measured configuration and per-round CSV as a GitHub Actions artifact.
