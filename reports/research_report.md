# Communication-Efficient Federated Learning for Handwritten Digit Recognition

**Status:** Full MNIST evaluation and pilot completed successfully: 24/24 GitHub-hosted experimental jobs across both stages; full-dataset results below.

## Abstract
This study investigates the trade-off between communication volume and classification accuracy in federated learning. A five-client FedAvg simulation trains a handwritten-digit classifier on MNIST under IID and Dirichlet label-skew partitions. Local training epochs are varied while model architecture, optimizer and sample budget are controlled. A completed 12-run pilot and a separate 12-run full-dataset evaluation provide measured evidence across IID and non-IID partitions. The full-dataset evaluation uses all 60,000 training and 10,000 test images; additional controls and replication remain valuable.

## 1. Introduction
Federated learning trains a shared model from decentralized client datasets without transferring raw examples to a central server. Communication cost and client heterogeneity can affect convergence. This study evaluates those effects in a controlled simulation.

**Research question:** How do the number of local epochs and client label heterogeneity affect test accuracy at a given communication budget?

**Hypothesis (to test, not a result):** More local computation can reduce communication needed to achieve a target accuracy under IID data, but heterogeneity may worsen optimization instability.

## 2. Mathematical model
Let K be the number of clients, D_k each local dataset, n_k = |D_k|, N = Σ_k n_k. We minimize F(w) = Σ_k (n_k/N) F_k(w), where F_k(w) is mean cross-entropy loss on client k. At round t, each client receives w_t, performs E local epochs of SGD, and returns w_(t+1)^k. The server computes w_(t+1) = Σ_k (n_k/N) w_(t+1)^k.

Our modeled communication cost after R rounds with full participation is C(R) = 2 R K B bytes, where B is the uncompressed state-tensor payload size, computed as the sum of tensor element counts multiplied by element sizes (not the actual serialized file or network packet size). Transport overhead is excluded.

## 3. Experimental design
Dataset: MNIST, official held-out test split. Model: two-layer MLP (784–128–10). Five clients. Pilot conditions: IID vs Dirichlet alpha=0.3, and E=1 vs E=3 local epochs. Fixed SGD learning rate 0.05, batch size 64, seed 42 for initial run; replicate seeds 43 and 44. Automated research pilot uses the first 6,000 training examples and first 2,000 test examples, six global rounds, seeds 42/43/44 (12 runs). These are a deterministic subset of MNIST rather than a class-stratified random subsample. The subsequent full-dataset evaluation, reported in Section 8, uses all 60,000 training and 10,000 test images and 12 global rounds.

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
The full-dataset study has already been completed (Section 8). For stronger evidence, extend training to 20–50 rounds, use at least five seeds, log client label distributions, local SGD steps and wall-clock time, and compare against centralized training and a no-federation baseline. Evaluate multiple Dirichlet alpha values and target-accuracy communication budgets. Treat the pilot as preliminary evidence, and the full-data study as a completed but bounded evaluation.

## 6. References
1. McMahan, B. et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS.
2. LeCun, Y. et al. The MNIST Database of Handwritten Digits.

## 7. Execution provenance

The [MNIST research pilot workflow](../.github/workflows/mnist-research.yml) runs 12 independently configured real-MNIST experiments on GitHub-hosted CPU runners and uploads each run's `config.json` and `metrics.csv` as workflow artifacts. The dataset is fetched at runtime using torchvision. Artifacts are retained for 30 days. All 12 jobs succeeded; the reported summary was computed from their round-by-round stdout logs. The original uploaded CSV/config artifacts should also be archived outside GitHub Actions for long-term preservation. CI tests and synthetic integration tests are separate from this empirical study.

## 8. Full-MNIST validation: measured results (29 December 2026)

The [full-MNIST execution](https://github.com/FaresGit189/communication-efficient-federated-learning/actions/runs/52550852552) completed **12/12 successful jobs**. Each job trained using **all 60,000 official MNIST training images**, evaluated on **all 10,000 official test images**, with 5 simulated clients, 12 FedAvg rounds, learning rate 0.05, batch size 64, and seeds 42, 43, 44. Conditions varied IID versus Dirichlet label skew (alpha 0.3), and 1 versus 3 local SGD epochs. [Round-by-round measured results](../results/mnist_full_rounds.csv) contain **144 round observations** transcribed from GitHub job logs; original `metrics.csv` and `config.json` files were uploaded as job artifacts.

| Distribution | Local epochs | Final test accuracy, mean ± sample SD (3 seeds) | Final mean test loss | Modeled total payload |
|---|---:|---:|---:|---:|
| IID | 1 | **93.39% ± 0.09 pp** | 0.2324 | 48.85 MB |
| IID | 3 | **96.09% ± 0.08 pp** | 0.1340 | 48.85 MB |
| Non-IID (Dirichlet α=0.3) | 1 | **91.39% ± 0.88 pp** | 0.2892 | 48.85 MB |
| Non-IID (Dirichlet α=0.3) | 3 | **94.40% ± 0.75 pp** | 0.1850 | 48.85 MB |

Accuracy uncertainties are sample standard deviations across only three runs, **not** confidence intervals. MB is decimal (10^6 bytes), and includes model-weight upload and download payloads only. The 48.85 MB communication figure applies to all four conditions because the model size, client count and number of rounds are identical.

### 8.1 Comparative analysis

At equal modeled communication cost after 12 rounds, three local epochs increased mean test accuracy by **2.70 percentage points** under IID partitioning (96.09% versus 93.39%) and **3.01 points** under non-IID partitioning (94.40% versus 91.39%). However, E=3 entails approximately triple the local training passes, so this is an **accuracy-per-model-byte** improvement, not demonstrated improvement in energy, compute efficiency, or wall-clock time.

At E=1, non-IID partitioning reduced mean accuracy by **2.00 percentage points** relative to IID; at E=3, the gap was **1.69 points**. Non-IID outcomes varied substantially more across seeds (0.75–0.88 pp sample SD) than IID (0.08–0.09 pp). This supports a descriptive claim that label-skew partitions can make outcomes less consistent, not a formal causal attribution to any particular mechanism.

The earlier pilot's lower accuracies should not be confused with the full-dataset results: the pilot used one tenth of the training data and half the rounds. Differences between stages therefore **cannot isolate the effect of dataset size**, because training duration changed simultaneously.

### 8.2 Validity and next steps

These experiments use a complete standard benchmark, multiple random seeds, and independently logged runs. Remaining limits are important: only three seeds; a single MLP architecture; one optimizer and learning rate; no real client/network deployment; full client participation; label skew as the sole heterogeneity model; and no direct timing, bandwidth, energy or device-level measurements. Communication costs are calculated model payloads, not observed network traffic. The shared official test set is not used for local training.

For publication-level robustness, add centralized training and random-baseline comparisons, multiple Dirichlet alpha values, 5–10 seeds, client-level class histograms, wall-clock and optimizer-step accounting, and uncertainty estimates appropriate to the experimental design. Do not claim statistical significance from three seeds alone.
