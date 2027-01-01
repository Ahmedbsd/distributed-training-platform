# Phase 9: experiments, benchmarking and evaluation

This folder evaluates the platform, not just its infrastructure: how training scales, how it
recovers from a crash, how the three search strategies compare and how each infrastructure
component behaves. Every number comes from a real run on the laptop described below.
Anything that was not run is labelled **not performed**.

- [results.md](results.md): the generated tables and charts (`scripts/evaluation_report.py`).
- CSV files: [scalability.csv](scalability.csv), [scalability_accuracy_curve.csv](scalability_accuracy_curve.csv),
  [fault_tolerance.csv](fault_tolerance.csv), [hpo_strategies.csv](hpo_strategies.csv),
  [infrastructure.csv](infrastructure.csv).
- [raw/](raw/): one run report (`.json`), training log (`.log`) and machine snapshot
  (`.env.json`) per run, the infrastructure measurements (`infra_*.json`) and
  [raw/background-load/](raw/background-load/), the first Experiment 1 set (see below).

## Test machine: CPU only

| | |
|---|---|
| CPU | Intel Core i7-10610U, 4 physical cores / 8 logical CPUs, **no GPU** (integrated Intel UHD only) |
| RAM | 15.8 GB, shared with Docker Desktop's WSL2 VM |
| Software | Windows 11, Python 3.11.7, PyTorch 2.15.0+cpu, `gloo` backend |
| Cluster | minikube (docker driver) with 6 CPUs and 5.5 GiB, on the same laptop |
| Dataset | 10-class Food-101 subset: 1,600 training / 400 validation images, streamed from tar shards |
| Model | ResNet-50, ImageNet weights, whole network fine-tuned (23.5 M trainable parameters) |

All "workers" are processes on the same 4 cores. Adding workers adds no compute, so these
experiments measure the cost of distribution and the correctness of the distributed code, not
the speedup a real multi-node or GPU cluster would give.

## Summary

| Experiment | Main result |
|---|---|
| 1. Scalability | 1 / 2 / 4 workers: 10.26 / 9.16 / 8.75 img/s; speedup 1.00 / 0.89 / 0.85, efficiency 100 / 45 / 21 %. Final accuracy 0.808 / 0.775 / 0.760. 0.75 reached after 2.7 / 5.9 / 6.1 training minutes |
| 2. Fault tolerance | Worker killed at step 160 and at step 199: both runs resumed from the step-150 checkpoint. Recovery took 28 s and 101 s; final weights are identical to the uninterrupted run |
| 3. HPO (Phase 6 data) | Bayesian optimization is best (0.598) but uses the most CPU (94.1 CPU-min). Random 0.440, TPE 0.325. No strategy reached 0.70 |
| 4. Infrastructure | Kueue admits within 1 s and queues jobs that do not fit (159 s wait). The 6-CPU job is never admitted. A TrainJob runs at 94 % of local throughput. KServe peaks at about 13.5 req/s on one pod; cold start 25-58 s. MLflow server: 39 ms per metric |

## Experiment 1: distributed training scalability

**Protocol.** 1, 2 and 4 DDP workers (`gloo`). Every run has the same global batch: 16 images,
split as 16 / 8 / 4 per worker. Every run does the same 300 optimizer steps (3 epochs of 100),
at 128 px, with 4 / N threads per worker, so all 4 cores are busy in every run. Validation runs
every 50 steps and a checkpoint is saved every 50 steps. Speedup = T1 / TN on training time,
which excludes validation and process start-up. Efficiency = speedup / N × 100. The target
accuracy, 0.75, was fixed before the runs.

| Workers | Training time | Throughput | Speedup | Efficiency | Final val acc | Time to 0.75 | CPU avg | Peak RSS (per worker) |
|---|---|---|---|---|---|---|---|---|
| 1 | 7.80 min | 10.26 img/s | 1.00 | 100 % | 0.808 | 2.68 min (epoch 1.0) | 48 % | 1.19 GB |
| 2 | 8.74 min | 9.16 img/s | 0.89 | 45 % | 0.775 | 5.90 min (epoch 2.0) | 50 % | 2.12 GB (1.09) |
| 4 | 9.14 min | 8.75 img/s | 0.85 | 21 % | 0.760 | 6.10 min (epoch 2.0) | 54 % | 3.72 GB (0.97) |

CPU % is a share of all 8 logical CPUs. About 50 % means the 4 physical cores were busy.

**Findings.**

- **No speedup, as expected on one CPU.** Every configuration uses the same 4 cores with 4
  threads in total. A step costs 1.56 s with 1 worker, 1.75 s with 2 and 1.83 s with 4. The extra
  0.19 s and 0.27 s are the gradient all-reduce (23.5 M fp32 parameters, about 94 MB per step,
  through `gloo` over loopback) plus less efficient kernels on smaller per-worker batches. These
  runs do not separate the two.
- **Accuracy drops as workers are added, although the global batch is the same.** Final accuracy
  is 0.808, then 0.775, then 0.760. After the first half epoch it is 0.618, 0.438 and 0.608. The
  likely cause is BatchNorm. Each worker normalises with the statistics of its own micro-batch
  (16, 8 or 4 images), because the model uses plain `BatchNorm2d`, not `SyncBatchNorm`. Small
  micro-batches give noisy statistics. This explanation was not tested separately. The runs are
  deterministic: the first set of runs and this set gave the same accuracy at every evaluation.
- **Time to target is the clearest measure.** 1 worker reached 0.75 after one epoch. 2 and 4
  workers needed two. Time-to-target speedup is 0.45 and 0.44.
- **Validation is the largest overhead.** It takes 58-71 s, 9-13 % of the wall time, for 6
  passes over 400 images. With more workers each rank evaluates fewer images, so it is a little
  shorter. Checkpoints cost 0.38-0.44 s each (3.4-4.0 s per run). Process start-up and shutdown
  take 10-13 s.
- **Memory grows with workers.** Each process holds its own copy of the model, optimizer and data
  pipeline (about 1 GB). 4 workers need 3.7 GB, and the smallest free RAM seen was 4.9 GB.

**Background load.** The first set of runs was made with the Opera browser open. CPU load before
the runs was 4.2 %, 25.1 % and 27.5 %. That set is kept in `raw/background-load/` and was
replaced by runs on a quiet machine:

| Workers | Throughput, browser open | Throughput, quiet machine | Difference |
|---|---|---|---|
| 1 | 8.70 img/s | 10.26 img/s | -15 % |
| 2 | 6.65 img/s | 9.16 img/s | -27 % |
| 4 | 6.37 img/s | 8.75 img/s | -27 % |

Multi-worker runs suffer more because every all-reduce waits for the slowest rank. Accuracy was
identical in both sets. The quiet-machine numbers match Phase 3's single-epoch runs (10.01 / 9.04
/ 8.53 img/s).

## Experiment 2: fault tolerance

**Protocol.** 2 workers, same settings as Experiment 1, checkpoints every 50 steps. Rank 1 calls
`os._exit` at a chosen global step. The launcher sees the process die, stops the other rank,
relaunches both (`--max-restarts 1`), and they resume from the newest valid checkpoint. The
reference is the uninterrupted 2-worker run (`scale-2w`). Two crash points were used: just after a
checkpoint (step 160) and just before one (step 199).

| Run | Crash | Resumed from | Steps lost | Detection | Restart + load | Recompute | Recovery | Total vs uninterrupted | Final acc | Weights identical |
|---|---|---|---|---|---|---|---|---|---|---|
| fault-after-ckpt | 160 | step 150 | 10 | < 1 s | 9 s | 19 s | 28 s | 10.46 vs 10.06 min (+24 s) | 0.775 = 0.775 | yes (max diff 0.0) |
| fault-before-ckpt | 199 | step 150 | 49 | < 1 s | 9 s | 92 s | 101 s | 12.12 vs 10.06 min (+123 s) | 0.775 = 0.775 | yes (max diff 0.0) |

**Findings.**

- **Recovery is exact.** Data order, RNG state, optimizer and scheduler are restored from the
  checkpoint. Both recovered runs end with bit-identical weights and the same accuracy at every
  evaluation.
- **The fixed cost is small.** Detection is under the log's 1-second resolution. Relaunching,
  joining the process group and loading the checkpoint take 9 s.
- **Lost work dominates.** Recomputation costs about 1.9 s per lost step. The worst case, losing
  49 steps, costs about 100 s. The checkpoint interval is therefore the main setting: every 50
  steps costs 0.4 s to save and at most about 95 s to recompute.

## Experiment 3: hyperparameter optimization

**Not re-run.** This experiment re-analyses the real Katib runs from Phase 6 (2026-12-17); see
[reports/hpo/README.md](../hpo/README.md). All three strategies had the same search space,
budget (10 trials, 2 in parallel) and early-stopping rule. CPU-minutes are the CPU time the trial
pods actually used.

| Strategy | Best val acc | Trials | Early-stopped | Duration | CPU-min | Time to 0.70 | Time / trials / CPU-min to 90 % of best (0.538) |
|---|---|---|---|---|---|---|---|
| Random search | 0.440 | 10 | 5 | 26.6 min | 55.7 | not reached | not reached |
| Bayesian optimization | **0.598** | 10 | 1 | 42.6 min | 94.1 | not reached | 14.7 min / 4 / 36.3 |
| TPE | 0.325 | 10 | 6 | 22.9 min | 44.9 | not reached | not reached |

**Findings.**

- Bayesian optimization found the best configuration (AdamW, learning rate about 1e-3, batch 32)
  and reached 90 % of its final best after 4 trials and 36 CPU-minutes. It cost the most because
  it stopped only 1 trial early: its suggestions were good enough to finish.
- Random search and TPE stopped half or more of their trials early, which saved CPU time. They
  did not find a configuration above 0.44.
- No strategy reached 0.70. With 10 trials of 3 short epochs at 112 px, the budget is too small
  for that. A single run would not show whether TPE's low score is the algorithm or bad luck.

## Experiment 4: infrastructure evaluation

Measured on 2026-12-27 (Kueue, TrainJob) and 2026-12-31 (KServe, MLflow). The Katib figures come
from the Phase 6 trials. Full table: [results.md](results.md#experiment-4-infrastructure-evaluation).

**Kueue scheduling and resource quotas.** Three TrainJobs were submitted together to the 4-CPU /
4 GiB ClusterQueue: A and B (2 pods × 2 CPU / 2 GiB each) and an oversized job (3 pods × 2 CPU).

| Job | Result |
|---|---|
| A | Admitted 0 s after submission, containers running 1 s later, finished after 158.7 s |
| B | Waited **159.3 s** while A held the whole quota, then was admitted 1 s after A finished |
| Oversized (6 CPU) | Never admitted, no pod created: `insufficient quota for cpu ... (6) > maximum capacity (4)` |

The quota was fully used (4 of 4 CPU reserved) and only one workload ran at a time. Kueue
added about 1 s of latency. The quota, not the node, decides what runs.

**TrainJob execution.** The 2-pod DDP TrainJob ran at 8.6 img/s. The same per-rank setup run
locally gives 9.16 img/s: running in containers costs about 6 %. Inside the 155 s container
lifetime, the run also syncs the shards from MinIO and logs to the MLflow server.

**MLflow tracking** (median latencies, 200 / 20 calls):

| Operation | Local SQLite store | Tracking server (MinIO artifacts) |
|---|---|---|
| `log_metric` | 16 ms | 39 ms |
| `log_metrics`, 50 values | 40 ms | 61 ms |
| `search_runs` | 13 ms | 74 ms |
| Upload / download of a 90 MB checkpoint | 465 / 722 MB/s | 559 / 433 MB/s |
| Resolve registry alias `hpo-best` | | 31 ms |

All 8 Phase 9 training runs were recorded with 19 metric keys and 24 parameters each. Training
logs every 25 steps (1.6-1.8 s per step), so tracking costs well under 1 % of training time.

**Katib orchestration** (Phase 6 trials). Both trial slots were busy 87-89 % of the experiment's
span. A queued trial started on average 27 s (random), 33 s (TPE) and 72 s (Bayesian) after a slot
freed. The Bayesian suggestion service refits its model before each new suggestion, which
explains its longer gap. Early-stopped trials ran 2.6-4.5 minutes, against 5.7-7.6 for completed
ones. The laptop slept for 36 minutes during the Bayesian experiment; trial end times are taken
as start + measured run time, so that pause is excluded.

**KServe inference.** One replica, 1 CPU limit, 1 inference thread, ResNet-50 at 112 px, load
from an in-cluster Job for 45 s per level:

| Clients | Throughput | Latency p50 | Latency p95 | Errors |
|---|---|---|---|---|
| 1 | 12.9 req/s | 75 ms | 93 ms | 0 |
| 2 | 13.6 req/s | 142 ms | 179 ms | 0 |
| 4 | 13.0 req/s | 292 ms | 398 ms | 0 |
| 8 | 13.7 req/s | 565 ms | 675 ms | 0 |

One client already saturates the pod's single CPU. Latency then grows in proportion to the
number of clients, about 70 ms per request in flight, as requests queue. The only ways to
serve more are the HPA's second replica (Phase 7: about 20 req/s, second pod Ready 48 s after
scale-up) or more CPU per pod. Cold start, from pod deletion to Ready, took 58 s and 25 s. The
model download from MinIO took 36 s and 12 s, and model load with warm-up took 21 s and 10 s.
The first cold start after a cluster restart is the slow one.

## Bottleneck analysis

1. **Four shared CPU cores.** This limits everything. Distributed training cannot be faster than
   one process when the workers share the cores. Each added worker only adds the all-reduce of
   94 MB of gradients per step and one more copy of the model in memory (efficiency 45 % with 2
   workers, 21 % with 4). The same code would scale across nodes. Measuring that needs more
   machines and was **not performed**.
2. **Memory, on the host and in minikube.** Training workers need about 1 GB each, and Docker
   Desktop's VM keeps about 8 GB while the cluster runs. In minikube, two 2 GiB training pods plus
   the KServe predictor and the control plane filled the 5.5 GiB node. The first Kueue attempt
   failed this way (Phase 9, 2026-12-27): the API server stopped answering, and the Kueue,
   Trainer, JobSet, Katib and KServe controllers crashed and restarted. The Kueue test was then
   run with the predictor stopped (`serving.kserve.io/stop`). Training and serving cannot run at
   the same time on this node, and Kueue's quota does not cover the KServe pod.
3. **BatchNorm with small micro-batches.** It costs accuracy (0.808 to 0.760) when the per-worker
   batch shrinks. `SyncBatchNorm` or freezing BatchNorm statistics would be the fix to test.
4. **Validation.** At 9-13 % of wall time it costs more than checkpointing (under 1 %) or
   start-up (about 2 %). Validating less often would save the most time.
5. **Checkpoint interval.** Saving is cheap (0.4 s), but a crash just before a checkpoint loses up
   to 49 steps, about 95 s of recomputation.
6. **Serving.** Single-threaded CPU inference is about 13.5 req/s per pod, whatever the
   concurrency. Cold starts depend on the MinIO download, which took 12-36 s.
7. **Background load.** A browser at about 25 % CPU cut multi-worker throughput by 27 %, because
   synchronous DDP waits for the slowest rank. Benchmarks on this laptop need an idle machine.
8. **Orchestration overheads are small.** Kueue admission takes about 1 s. Pod start after
   admission takes about 1 s. The MLflow server adds about 23 ms per metric call. Katib's queued
   trials wait 27-72 s for a slot, so suggestions and pod scheduling cost about 11-13 % of the
   slot time.

## Not performed and limitations

- **No GPU and no multi-node runs.** All results are CPU-only, on one machine.
- **One run per configuration.** There are no repeats and no error bars. The runs are
  deterministic, so accuracy repeats exactly (checked against the first set). Timing varies with
  machine load: one KServe sweep was discarded because of an unexplained slowdown during its
  1-client step.
- **Experiment 3 was not re-run.** It uses the Phase 6 Katib data.
- **Not measured in Phase 9:**
  - Kueue preemption, cohorts and fair sharing (one ClusterQueue only);
  - HPA autoscaling (Phase 7 measured it);
  - Katib with more than 2 parallel trials.

## Problems found by this evaluation and fixed

- **Load generator timing.** `src/deployment/loadgen.py` measured elapsed time at the next 15 s
  progress tick, not when the last request returned. A 45 s test was counted as 60 s. Phase 7's
  summary (14.52 req/s) used 195 s for a 180 s test; the corrected figure is about 15.7 req/s.
  The load generator now records when each worker ends.
- **Measurement scripts.**
  - `kubectl` output is now decoded as UTF-8: pod logs did not decode with the Windows codepage.
  - Workload timings use only conditions whose status is True: a job refused for lack of quota
    was first recorded as admitted.
  - The load test now waits on its own Job's pod: it matched a leftover pod from the previous
    load level.
- **Katib could not restart its own controller.** After the memory crash, `katib-controller`
  could not be recreated. Its own pod webhook (`failurePolicy: Fail`) covers the `kubeflow`
  namespace, which carries the `katib.kubeflow.org/metrics-collector-injection=enabled` label.
  Removing the label until the controller is back, then restoring it, fixes this.

## Reproduce (PowerShell, venv active)

```powershell
python scripts\benchmark.py scaling          # Experiment 1 (about 30 min, idle machine)
python scripts\benchmark.py fault            # Experiment 2 (about 23 min, needs scale-2w)
python scripts\infra_eval.py katib           # Katib analysis of the Phase 6 trials
# needs Docker Desktop, docker compose up -d, scripts\start_mlflow.ps1 -ArtifactStore minio, minikube start
kubectl annotate isvc food101-classifier -n serving serving.kserve.io/stop=true   # free memory
python scripts\infra_eval.py kueue
kubectl annotate isvc food101-classifier -n serving serving.kserve.io/stop-
python scripts\infra_eval.py kserve
python scripts\infra_eval.py mlflow
python scripts\infra_eval.py collect
python scripts\evaluation_report.py          # CSV files, charts, results.md
```
