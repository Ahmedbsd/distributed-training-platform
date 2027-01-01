# Phase 9 results (generated)

Generated 2026-12-31T03:43:58 by `scripts/evaluation_report.py` from real runs only. Analysis: [README.md](README.md).

## Experiment 1: distributed training scalability

CPU-only runs on Intel(R) Core(TM) i7-10610U CPU @ 1.80GHz (4 physical cores, 8 logical CPUs, 15.8 GB RAM), PyTorch 2.15.0+cpu, `gloo` backend, no GPU. The workers share the same 4 cores (threads per worker = 4 / N), so N workers do not add compute; the global batch stays 16, so every run performs the same 300 optimizer steps.
Target accuracy (fixed before the runs): 0.75.

| Workers   | Threads x batch per worker   | Training time (min)   | Wall time (min)   | Throughput (img/s)   | Speedup T1/TN   | Efficiency   | Final val acc   | Best val acc   | Time to target (min)   | Epochs to target   | CPU avg / peak   | Peak RSS GB (per worker)   |
|-----------|------------------------------|-----------------------|-------------------|----------------------|-----------------|--------------|-----------------|----------------|------------------------|--------------------|------------------|----------------------------|
| 1         | 4 x 16                       | 7.80                  | 9.24              | 10.26                | 1.00            | 100%         | 0.807           | 0.807          | 2.68                   | 1.0                | 48% / 56%        | 1.19 (1.19)                |
| 2         | 2 x 8                        | 8.74                  | 10.06             | 9.16                 | 0.89            | 45%          | 0.775           | 0.775          | 5.90                   | 2.0                | 50% / 58%        | 2.12 (1.09)                |
| 4         | 1 x 4                        | 9.14                  | 10.36             | 8.75                 | 0.85            | 21%          | 0.760           | 0.760          | 6.10                   | 2.0                | 54% / 65%        | 3.72 (0.97)                |

Training time excludes validation passes and process start-up; wall time is the whole launch. CPU use is a percentage of all 8 logical CPUs (100% = every hyper-thread busy).

| Workers   | Compute (s)   | Validation (s)   | Checkpoint saves (s)   | Start-up + shutdown (s)   | Speedup (wall)   | Speedup (time to target)   |
|-----------|---------------|------------------|------------------------|---------------------------|------------------|----------------------------|
| 1         | 469.5         | 71.1             | 3.8 (0.42 each)        | 9.9                       | 1.00             | 1.00                       |
| 2         | 522.8         | 66.8             | 4.0 (0.44 each)        | 10.3                      | 0.92             | 0.45                       |
| 4         | 547.1         | 58.1             | 3.4 (0.38 each)        | 12.9                      | 0.89             | 0.44                       |

![Scaling](scaling.png)
![Accuracy over time](accuracy_vs_time.png)
![Time breakdown](time_breakdown.png)
![Resources](resources.png)

## Experiment 2: fault tolerance

Two workers, same protocol as Experiment 1; the uninterrupted reference is `scale-2w`. Rank 1 is killed (`os._exit`) at a chosen step; the launcher detects the dead process, stops the survivor, relaunches both and they resume from the newest valid checkpoint (saved every 50 steps).

| Run               | Crash at step   | Resumed from                | Steps lost   | Detection (s)   | Restart + load (s)   | Recompute (s)   | Recovery (s)   | Total min (recovered vs uninterrupted)   | Final val acc (recovered vs uninterrupted)   | Final weights identical   |
|-------------------|-----------------|-----------------------------|--------------|-----------------|----------------------|-----------------|----------------|------------------------------------------|----------------------------------------------|---------------------------|
| fault-after-ckpt  | 160             | step_00000150.pt (step 150) | 10           | 0               | 9                    | 19              | 28             | 10.46 vs 10.06                           | 0.775 vs 0.775                               | yes                       |
| fault-before-ckpt | 199             | step_00000150.pt (step 150) | 49           | 0               | 9                    | 92              | 101            | 12.12 vs 10.06                           | 0.775 vs 0.775                               | yes                       |

Timestamps come from the training log (1 s resolution).

![Recovery](fault_recovery.png)

## Experiment 3: hyperparameter optimization

Measured with Katib on minikube in Phase 6 (2026-12-17) and re-analysed here, not re-run. Same search space, budget (10 trials, 2 in parallel) and early-stopping rule for every strategy; CPU-minutes are the CPU time the trial pods actually used. Details: [reports/hpo/README.md](../hpo/README.md).

| Strategy             | Trials   | Early-stopped   | Best val acc   | Duration (min)   | CPU-min used   | Min to 0.70   | Min to 0.538 (90% of best)   | Trials to 90%   | CPU-min to 90%   |
|----------------------|----------|-----------------|----------------|------------------|----------------|---------------|------------------------------|-----------------|------------------|
| random               | 10       | 5               | 0.440          | 26.6             | 55.7           | not reached   | not reached                  | not reached     | not reached      |
| bayesianoptimization | 10       | 1               | 0.598          | 42.6             | 94.1           | not reached   | 14.7                         | 4               | 36.3             |
| tpe                  | 10       | 6               | 0.325          | 22.9             | 44.9           | not reached   | not reached                  | not reached     | not reached      |

![HPO comparison](../hpo/comparison.png)
![HPO convergence](../hpo/convergence.png)

## Experiment 4: infrastructure evaluation

Each row says where it comes from: measured during Phase 9, or re-analysed from the Phase 6 Katib trials. Missing components are not performed.

| Component      | Measurement                                                            | Value                | Unit     | Source                      |
|----------------|------------------------------------------------------------------------|----------------------|----------|-----------------------------|
| Kueue          | Job A: submit to admission                                             | 0.0                  | s        | measured 2026-12-27         |
| Kueue          | Job B: queue wait while A held the quota                               | 159.3                | s        | measured 2026-12-27         |
| Kueue          | Job B admitted after A finished                                        | 1.0                  | s        | measured 2026-12-27         |
| Resource quota | Oversized job (6 CPU > 4 CPU quota) admitted                           | no                   |          | measured 2026-12-27         |
| Resource quota | Oversized job pods created                                             | 0                    | pods     | measured 2026-12-27         |
| Resource quota | Peak CPU reserved in the 4-CPU ClusterQueue                            | 4.0                  | CPU      | measured 2026-12-27         |
| Resource quota | Most workloads admitted at once                                        | 1                    | jobs     | measured 2026-12-27         |
| TrainJob       | Admission to containers running                                        | 1.0                  | s        | measured 2026-12-27         |
| TrainJob       | Containers running (data sync + 2 epochs x 25 steps + MLflow upload)   | 155.0                | s        | measured 2026-12-27         |
| TrainJob       | Job A: submit to finished                                              | 158.7                | s        | measured 2026-12-27         |
| TrainJob       | Throughput in pods (2 pods x 2 CPU, batch 8 per rank)                  | 8.6                  | img/s    | measured 2026-12-27         |
| TrainJob       | Same per-rank setup run locally (scale-2w)                             | 9.16                 | img/s    | measured 2026-12-27         |
| KServe         | Cold start 1: pod deleted to new pod Ready                             | 58.1                 | s        | measured 2026-12-31         |
| KServe         | Cold start 1: storage initializer (model download from MinIO)          | 36.0                 | s        | measured 2026-12-31         |
| KServe         | Cold start 1: server start to Ready (model load + warm-up)             | 21.0                 | s        | measured 2026-12-31         |
| KServe         | Cold start 2: pod deleted to new pod Ready                             | 25.2                 | s        | measured 2026-12-31         |
| KServe         | Cold start 2: storage initializer (model download from MinIO)          | 12.0                 | s        | measured 2026-12-31         |
| KServe         | Cold start 2: server start to Ready (model load + warm-up)             | 10.0                 | s        | measured 2026-12-31         |
| KServe         | 1 client: throughput                                                   | 12.87                | req/s    | measured 2026-12-31         |
| KServe         | 1 client: latency p50                                                  | 74.8                 | ms       | measured 2026-12-31         |
| KServe         | 1 client: latency p95                                                  | 93.3                 | ms       | measured 2026-12-31         |
| KServe         | 1 client: errors                                                       | 0                    | requests | measured 2026-12-31         |
| KServe         | 2 clients: throughput                                                  | 13.61                | req/s    | measured 2026-12-31         |
| KServe         | 2 clients: latency p50                                                 | 141.9                | ms       | measured 2026-12-31         |
| KServe         | 2 clients: latency p95                                                 | 178.6                | ms       | measured 2026-12-31         |
| KServe         | 2 clients: errors                                                      | 0                    | requests | measured 2026-12-31         |
| KServe         | 4 clients: throughput                                                  | 13.03                | req/s    | measured 2026-12-31         |
| KServe         | 4 clients: latency p50                                                 | 292.4                | ms       | measured 2026-12-31         |
| KServe         | 4 clients: latency p95                                                 | 398.4                | ms       | measured 2026-12-31         |
| KServe         | 4 clients: errors                                                      | 0                    | requests | measured 2026-12-31         |
| KServe         | 8 clients: throughput                                                  | 13.74                | req/s    | measured 2026-12-31         |
| KServe         | 8 clients: latency p50                                                 | 565.2                | ms       | measured 2026-12-31         |
| KServe         | 8 clients: latency p95                                                 | 675.2                | ms       | measured 2026-12-31         |
| KServe         | 8 clients: errors                                                      | 0                    | requests | measured 2026-12-31         |
| MLflow         | SQLite file store: log_metric latency p50 / p95                        | 15.97 / 26.41        | ms       | measured 2026-12-31         |
| MLflow         | SQLite file store: log_metrics (50 values) p50                         | 39.54                | ms       | measured 2026-12-31         |
| MLflow         | SQLite file store: search_runs p50                                     | 12.78                | ms       | measured 2026-12-31         |
| MLflow         | SQLite file store: upload 90.1 MB artifact                             | 465.3                | MB/s     | measured 2026-12-31         |
| MLflow         | SQLite file store: download 90.1 MB artifact                           | 722.1                | MB/s     | measured 2026-12-31         |
| MLflow         | tracking server: log_metric latency p50 / p95                          | 39.0 / 64.4          | ms       | measured 2026-12-31         |
| MLflow         | tracking server: log_metrics (50 values) p50                           | 61.23                | ms       | measured 2026-12-31         |
| MLflow         | tracking server: search_runs p50                                       | 73.95                | ms       | measured 2026-12-31         |
| MLflow         | tracking server: upload 90.1 MB artifact                               | 558.6                | MB/s     | measured 2026-12-31         |
| MLflow         | tracking server: download 90.1 MB artifact                             | 433.2                | MB/s     | measured 2026-12-31         |
| MLflow         | Registry: resolve alias hpo-best (p50)                                 | 30.91                | ms       | measured 2026-12-31         |
| MLflow         | Phase 9 training runs recorded (finished)                              | 8 (8)                | runs     | measured 2026-12-31         |
| Katib          | bayesianoptimization: parallel slot utilisation                        | 86.6                 | %        | Phase 6 trials (2026-12-17) |
| Katib          | bayesianoptimization: mean gap before a queued trial starts            | 71.6                 | s        | Phase 6 trials (2026-12-17) |
| Katib          | bayesianoptimization: experiment span (laptop sleep excluded)          | 42.1 (36.1 excluded) | min      | Phase 6 trials (2026-12-17) |
| Katib          | bayesianoptimization: early-stopped trials (mean minutes vs completed) | 1 (4.45 vs 7.61)     |          | Phase 6 trials (2026-12-17) |
| Katib          | random: parallel slot utilisation                                      | 88.3                 | %        | Phase 6 trials (2026-12-17) |
| Katib          | random: mean gap before a queued trial starts                          | 26.8                 | s        | Phase 6 trials (2026-12-17) |
| Katib          | random: experiment span (laptop sleep excluded)                        | 26.1 (0.0 excluded)  | min      | Phase 6 trials (2026-12-17) |
| Katib          | random: early-stopped trials (mean minutes vs completed)               | 5 (3.56 vs 5.65)     |          | Phase 6 trials (2026-12-17) |
| Katib          | tpe: parallel slot utilisation                                         | 88.8                 | %        | Phase 6 trials (2026-12-17) |
| Katib          | tpe: mean gap before a queued trial starts                             | 32.6                 | s        | Phase 6 trials (2026-12-17) |
| Katib          | tpe: experiment span (laptop sleep excluded)                           | 22.4 (0.0 excluded)  | min      | Phase 6 trials (2026-12-17) |
| Katib          | tpe: early-stopped trials (mean minutes vs completed)                  | 6 (2.64 vs 6.01)     |          | Phase 6 trials (2026-12-17) |

![kserve_latency.png](kserve_latency.png)
