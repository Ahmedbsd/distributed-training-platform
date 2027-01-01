# Distributed Training & HPO Platform on Kubernetes

A lightweight, CPU-first platform for distributed model training and hyperparameter
optimization. It runs locally on Windows and scales out to a local Kubernetes cluster.

- **Training**: PyTorch, distributed data parallel with the `gloo` backend (CPU)
- **Hyperparameter optimization**: Kubeflow Katib (random search, Bayesian optimization, TPE)
- **Experiment tracking**: MLflow (local SQLite store)
- **Serving**: KServe (Standard mode, custom PyTorch runtime, CPU autoscaling) and a standalone
  FastAPI server
- **Orchestration**: Minikube (Docker driver) + Kubeflow Trainer v2 + Kueue
- **CI**: GitHub Actions on CPU runners: lint, unit tests, a distributed training and inference
  smoke test, and both Docker images built and tested
- **Evaluation**: scalability, fault-tolerance, HPO and infrastructure benchmarks with CSV
  results, charts and a bottleneck analysis ([reports/evaluation/](reports/evaluation/))

No GPU and no paid cloud services are required.

## Requirements

| Tool | Version | Needed from |
|------|---------|-------------|
| Windows 10/11 + PowerShell | - | Phase 1 |
| Python | 3.11 (3.10-3.12 supported) | Phase 1 |
| Git | 2.x | Phase 1 |
| Docker Desktop (WSL2 backend) | 4.x | Docker/Kubernetes phases |
| minikube | 1.39 (Kubernetes 1.37) | Kubernetes phase |
| kubectl | 1.36+ | Kubernetes phase |

## Setup (PowerShell)

```powershell
cd distributed-training-platform
.\scripts\setup_env.ps1
```

This creates `.venv`, installs the dependencies (CPU-only PyTorch) and runs the health check.

To do it by hand:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python scripts\health_check.py
```

If PowerShell refuses to run scripts, allow local scripts for your user once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## Health check and tests

```powershell
python scripts\health_check.py
python -m pytest
python -m ruff check .
```

The health check verifies the Python version, packages, PyTorch on CPU, the `gloo`
process group, MLflow logging, an Optuna study, the project layout, system resources and
the external tools (Docker, kubectl, kind, helm).

## Project structure

```
distributed-training-platform/
├── configs/            YAML configuration (default.yaml)
├── data/               DVC-tracked: index/, raw/, processed/, shards/
├── src/
│   ├── config.py       Config and params loading helpers
│   ├── data/           Food-101 download, preprocessing, sharding, streaming dataset
│   ├── storage/        MinIO client helpers
│   ├── models/         Model definitions
│   ├── training/       Training loops
│   ├── distributed/    Distributed (DDP / gloo) utilities
│   ├── optimization/   Katib result collection, strategy summaries and charts
│   ├── deployment/     Inference: preprocessing, classifier, KServe predictor, FastAPI app
│   ├── k8s/            TrainJob submission (Kubeflow SDK) and Kueue status helpers
│   ├── evaluation/     Phase 9 metrics (speedup, recovery timeline), result tables, charts
│   └── pipelines/      Pipeline stage entry points (data_pipeline.py)
├── kubernetes/         Namespace, Kueue queues, storage config, CPU training runtime
│   ├── trainjobs/      Example TrainJobs (fits the quota / exceeds it)
│   ├── hpo/            Katib Experiments: random search, Bayesian optimization, TPE
│   └── serving/        KServe namespace, ServingRuntime and InferenceService
├── docker/             Training and inference images
├── models/serving/     Exported serving bundle (git-ignored)
├── tests/              Pytest suite
├── scripts/            Setup and utility scripts
├── mlruns/             MLflow tracking data (git-ignored)
├── checkpoints/        Model checkpoints (git-ignored)
├── reports/            Results of the experiments (committed: JSON, Markdown, charts)
├── .github/            CI workflow (workflows/ci.yml) and its setup action
├── params.yaml         Data pipeline parameters (DVC)
├── dvc.yaml / dvc.lock DVC pipeline definition and lock file
├── docker-compose.yml  MinIO + bucket initialization
├── .env.example        Credential template (copy to .env)
├── requirements.txt
└── requirements-dev.txt
```

## Data pipeline (Food-101)

The pipeline builds a small, reproducible Food-101 subset without downloading the
full 5 GB archive. It reads the Parquet copy of the dataset on the Hugging Face Hub
(`ethz/food101`, pinned to a commit). Images there are grouped by class in row groups
of about 100, so only the row groups for the selected classes are fetched.

| Stage | What it does | Output |
|-------|--------------|--------|
| `index` | Reads only the `label` column of every row group | `data/index/food101.json` |
| `download` | Picks the classes, fetches only the matching row groups, writes the original JPEGs | `data/raw/food101/<class>/*.jpg` + `manifest.csv` |
| `preprocess` | Stratified train/val split, resize (shorter side) + center crop to 224x224, train mean/std | `data/processed/food101/{train,val}/<class>/*.jpg` + `splits.csv` |
| `shard` | Packs shuffled samples into tar shards (`<key>.jpg` + `<key>.cls`), writes metadata and stats | `data/shards/food101/{train,val}/*.tar`, `metadata.json`, `reports/dataset_stats.json` |

Everything is driven by [params.yaml](params.yaml): number or list of classes, images per
class, image size, validation split, normalization (`dataset` or `imagenet`), shard size and
the seed. Shards are byte-for-byte reproducible for the same parameters.

```powershell
.\.venv\Scripts\Activate.ps1
dvc repro                 # run only the stages whose inputs changed
dvc metrics show          # dataset statistics
dvc dag                   # pipeline graph
```

Images are normalized when they're loaded: shards store compact JPEGs, and
`src.data.sharded_dataset.ShardedImageDataset` decodes them and applies the mean and std
from `metadata.json`. It streams one shard at a time, so memory use stays flat. It also
splits the shards across distributed ranks and DataLoader workers.

## Object storage (MinIO)

MinIO runs in Docker with three buckets: `datasets`, `shards` and `checkpoints`.
The upstream `minio/minio` images are no longer published, so the compose file uses the
free Chainguard builds (`cgr.dev/chainguard/minio`), which are built from source and kept
patched. Override them with `MINIO_IMAGE` / `MINIO_CLIENT_IMAGE` in `.env`.

```powershell
Copy-Item .env.example .env      # then set a strong password in .env
docker compose up -d             # API on :9000, web console on http://localhost:9001
. .\scripts\load_env.ps1         # load the credentials into this PowerShell session

python scripts\minio_sync.py buckets
python scripts\minio_sync.py upload shards data\shards\food101 --prefix food101/shards
python scripts\minio_sync.py download shards food101/shards data\restored\food101
python scripts\minio_sync.py roundtrip      # upload, download and verify SHA-256
```

Credentials come only from environment variables (`.env` is git-ignored).

### DVC remotes

| Remote | Location | Use |
|--------|----------|-----|
| `localstore` (default) | `..\dvc-storage` | Offline cache backup |
| `minio` | `s3://datasets/dvc` on `localhost:9000` | Shared object storage |

```powershell
dvc push                  # to the local remote
. .\scripts\load_env.ps1  # DVC reads AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY
dvc push -r minio
dvc pull -r minio
```

## Training (ResNet-50, CPU)

`python -m src.training.train` trains a torchvision ResNet-50 (ImageNet weights, new
`num_classes`-way head) on the shards. `num_classes: auto` takes the class count from the
shard metadata (10 for the default subset). Set `model.num_classes=101` for full Food-101.

```powershell
.\.venv\Scripts\Activate.ps1
python -m src.training.train --run-name baseline                       # 1 process
python -m src.training.train --run-name ddp2 --world-size 2 --batch-size 8
python -m src.training.train --run-name ddp4 --world-size 4 --batch-size 4
python -m src.training.train --run-name quick --set training.input_size=128 training.max_steps_per_epoch=20
python scripts\run_experiments.py                                      # every Phase 3 scenario + summary
```

Any config key can be overridden with `--set section.key=value` (see
[configs/default.yaml](configs/default.yaml)). Each run writes:

- `checkpoints/<run>/step_XXXXXXXX.pt`: model, optimizer, scheduler, epoch/step, history (last N kept)
- `checkpoints/<run>/best_model.pt`: best validation accuracy
- `reports/training/<run>.json`: per-epoch metrics, attempts, CPU and memory usage

### Distributed data parallel

- One process per worker, started with the `spawn` start method (required on Windows).
  Gloo is the backend and `USE_LIBUV=0` is set because PyTorch's Windows build lacks libuv.
- A free port is picked for every launch (`master_port: 0`). A fixed port is checked before use.
- `ResumableDistributedSampler` (a `DistributedSampler`) gives every rank a disjoint partition
  and can skip the samples already seen when resuming mid-epoch.
- DDP averages gradients across ranks. The trainer checks that parameters are identical on
  all ranks after the first step and at the end, and `tests/test_training.py` verifies that
  synced gradients equal single-process gradients for 2 and 4 workers.
- CPU and memory are configurable through `threads_per_worker` (default: physical cores /
  workers), `batch_size`, `input_size`, `num_workers` and `memory_limit_gb`. The launcher stops
  the run if the workers together go over `memory_limit_gb`.
- Under `torchrun` or in a Kubernetes pod (`RANK`/`WORLD_SIZE`/`MASTER_ADDR`/`MASTER_PORT` set),
  the same command trains as that single rank.

### Fault tolerance

- Rank 0 saves a checkpoint every `checkpoint.every_steps` steps and after every epoch.
  It writes a `.tmp` file, flushes it to disk and renames it, so an interrupted save never
  leaves a partial checkpoint. Other ranks wait at a barrier.
- On start, the run resumes from the newest checkpoint that loads cleanly and skips corrupt
  ones. Data order and augmentation are derived from the seed, epoch and step, so a resumed
  run continues exactly where it stopped.
- `fault_injection` makes one rank crash (`os._exit`) at a given step on the first attempt.
  With `distributed.max_restarts > 0`, the launcher detects the failure, stops the other
  workers, and relaunches all of them on a new port from the last valid checkpoint.

```powershell
python -m src.training.train --run-name crash --world-size 2 --max-restarts 1 `
  --set fault_injection.enabled=true fault_injection.rank=1 fault_injection.step=25
```

### FSDP (CPU)

PyTorch's FSDP2 (`torch.distributed.fsdp.fully_shard`) works on CPU with Gloo in the
installed version. [src/distributed/fsdp_experiment.py](src/distributed/fsdp_experiment.py) has:

- `--mode compat`: a small MLP checks that parameters are really sharded, that training
  matches a single process numerically, and that a `torch.distributed.checkpoint` sharded
  checkpoint saves and reloads.
- `--mode resnet50`: a few real ResNet-50 training steps with every bottleneck block sharded,
  recording time and per-rank parameter memory.

On a single 16 GB machine FSDP mainly saves parameter and optimizer memory. DDP stays the
default for training because ResNet-50 (~100 MB of weights) fits easily on every worker.

## Experiment tracking (MLflow)

Every training run is tracked in the MLflow experiment **`distributed-training-platform`**,
stored locally in `mlruns/mlflow.db` (runs, metrics, model registry) and
`mlruns/artifacts/` (files). Only rank 0 logs, so 1-, 2- and 4-worker runs look the same.

| Logged | Content |
|--------|---------|
| Parameters | learning_rate, batch_size, global_batch_size, epochs, num_workers, optimizer, model, pretrained, input_size, momentum, weight_decay, seed, threads_per_worker, dataset, dataset_revision, ... |
| Metrics per epoch | train_loss, train_accuracy, val_loss, val_accuracy, epoch_seconds, throughput_img_s |
| Metrics per step | train_loss_step, learning_rate |
| Final metrics | best_val_accuracy, training_duration_s, throughput_img_s_mean, wall_time_s, attempts, restarts, peak_rss_gb, avg_cpu_percent |
| Tags | strategy (single/ddp), data_version (DVC hash of the shards), classes, registered_model_version |
| Artifacts | `checkpoints/` (latest training checkpoint + best weights), `model/` (MLflow PyTorch model), `config/`, `reports/` |

The best weights of each run are logged as an MLflow PyTorch model (`torch.export` format,
dynamic batch size) and registered as a new version of **`food101-resnet50`**. A run that
restarts after a worker failure continues the same MLflow run: the run id is stored in every
checkpoint.

The logging code is reusable: `src.tracking.mlflow_tracker.MLflowTracker` (start or reopen a
run, log params/metrics/artifacts/models, no-op when disabled) and `src.tracking.registry`
(search, best run, aliases, checkpoint download).

### Start MLflow and open the dashboard

```powershell
.\scripts\start_mlflow.ps1          # then open http://127.0.0.1:5000  (Ctrl+C to stop)
```

In the UI: **Experiments → distributed-training-platform** lists the runs. Tick several runs
and click **Compare** for parameter and metric charts. **Models → food101-resnet50** shows the
registered versions and the `champion` alias.

### Compare runs, find the best model, retrieve a checkpoint (command line)

```powershell
python scripts\mlflow_results.py runs                          # readable table, best first
python scripts\mlflow_results.py compare sgd-lr0.01 ddp2-sgd-lr0.01 adamw-lr0.0005
python scripts\mlflow_results.py best                          # best run, model version, files
python scripts\mlflow_results.py promote                       # alias 'champion' -> best version
python scripts\mlflow_results.py fetch-checkpoint --best       # download + inspect checkpoint
python scripts\mlflow_results.py predict --n 10                # classify val images with champion
python scripts\run_experiments.py --suite mlflow               # re-create the demo runs
```

In Python, the champion model loads with
`mlflow.pyfunc.load_model("models:/food101-resnet50@champion")`.

### MinIO artifact storage

Artifacts can go to the local MinIO bucket `mlflow` instead of the disk. No paid service is
needed. An experiment's artifact location is fixed when it's created, so MinIO runs use their
own experiment:

```powershell
docker compose up -d
. .\scripts\load_env.ps1
python -m src.training.train --run-name on-minio --set tracking.artifact_store=minio `
  --set tracking.experiment_name=distributed-training-platform-minio
.\scripts\start_mlflow.ps1 -ArtifactStore minio    # the UI can then read artifacts from MinIO
```

The tracking client sets `MLFLOW_S3_ENDPOINT_URL` from `MINIO_ENDPOINT` and uses
`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` from `.env`.

## Kubernetes: Kubeflow Trainer v2 + Kueue (Minikube)

Training runs as Kubeflow **TrainJobs** on a single-node Minikube cluster, and **Kueue** admits
them against a CPU and memory quota. Only the parts the project needs are installed: the Trainer
controller with its JobSet controller, Kueue, Katib (for hyperparameter search) and KServe with
cert-manager (for serving). No other Kubeflow component (Pipelines, Notebooks, dashboard, Istio,
Knative) is deployed, and no GPU is requested anywhere.

| Component | Version | Notes |
|-----------|---------|-------|
| Minikube | v1.39.0, Docker driver, 6 CPU / 5.5 GiB | Kubernetes v1.37.0 (minikube "stable") |
| Kubeflow Trainer | v2.4.0 | `manifests/overlays/manager` only (namespace `kubeflow-system`); needs Kubernetes >= 1.31 |
| Kueue | v0.21.1 | `kueue.x-k8s.io/v1beta2` API; TrainJob integration is on by default; 1.35+ recommended |
| Kubeflow SDK | `kubeflow==0.5.0` | `TrainerClient`, `CustomTrainerContainer`, options `Name`, `Labels`, `TrainerCommand` |

### How a job runs

```
scripts\k8s_jobs.py submit  ──(Kubeflow SDK)──>  TrainJob  (label kueue.x-k8s.io/queue-name=training-queue)
                                                    │  Kueue keeps it suspended until the quota fits
                                                    ▼
LocalQueue training-queue ─> ClusterQueue training-cluster-queue (4 CPU, 4 GiB, flavor default-flavor)
                                                    │  admitted -> unsuspended
                                                    ▼
ClusterTrainingRuntime torch-distributed-cpu ─> JobSet ─> one pod per node (image dtp-trainer:0.1.0)
   each pod:  download shards from MinIO (bucket shards, food101/shards, sha256-checked)
              torchrun -m src.training.train --config configs/k8s.yaml   (one gloo rank)
   rank 0:    logs to the MLflow server on the host; artifacts and model go to MinIO
```

- **Rendezvous.** Trainer injects `PET_NNODES`, `PET_NODE_RANK`, `PET_NPROC_PER_NODE`,
  `PET_MASTER_ADDR` and `PET_MASTER_PORT`. `torchrun` turns them into `RANK`, `WORLD_SIZE` and
  so on, and `train.py` then runs a single rank (the same code path as torchrun on Windows).
- **Ranks per pod.** In Trainer v2.4, `numProcPerNode` exists only on the TrainJob. When it is
  unset, Trainer starts one rank per requested CPU. The YAML job sets it to 1. The SDK has no
  such field, so `k8s_jobs.py` asks for 1 CPU per pod by default.
- **CPU requests and limits.** These are set per pod through `resourcesPerNode`; the SDK sets
  requests equal to limits. `distributed.threads_per_worker` follows the CPU limit, because
  `psutil` inside a pod sees every core of the node.
- **Storage.** Pods reach MinIO and MLflow on the Windows host as `host.minikube.internal`. The
  ConfigMap `dtp-storage` holds the endpoints. The Secret `dtp-minio-credentials` is created from
  `.env` by the setup script and is never written to disk.
- **MLflow run name.** Each run is named after its TrainJob: the runtime exposes the JobSet name
  label as `TRAINJOB_NAME` through the downward API.

### Set up the cluster (PowerShell)

```powershell
docker compose up -d                                     # MinIO (dataset shards + artifact store)
.\scripts\start_mlflow.ps1 -ArtifactStore minio          # MLflow server, keep this window open
.\scripts\k8s_setup.ps1                                  # minikube, Trainer, Kueue, queues, runtime, secret, image
```

`k8s_setup.ps1` is idempotent. Use `-SkipInstall` to re-apply only the manifests, the Secret and
the image, and `-SkipImage` to skip the image build and load. It expects `minikube.exe` on `PATH` or in
`%LOCALAPPDATA%\Programs\minikube`. Get it from the
[minikube releases](https://github.com/kubernetes/minikube/releases) page
(`minikube-windows-amd64.exe`, verified with its `.sha256` file).

### Submit and monitor jobs

```powershell
python scripts\k8s_jobs.py submit food101-sdk-ddp2 --wait --logs   # SDK: 2 pods x (1 CPU, 2 GiB)
kubectl create -f kubernetes\trainjobs\food101-ddp2.yaml           # YAML: 2 pods x (2 CPU, 2 GiB)
kubectl create -f kubernetes\trainjobs\oversized.yaml              # 3 x 2 CPU: more than the quota
python scripts\k8s_jobs.py status                                  # quota use, admission, job status
python scripts\k8s_jobs.py logs food101-sdk-ddp2 --step node-1
kubectl get trainjob,workload -n training
kubectl delete trainjob -n training --all
```

`k8s_jobs.py submit` takes `--nodes`, `--cpu`, `--memory`, `--queue` and any number of
`--set section.key=value` training overrides.

### Demonstrated behaviour

These are three jobs submitted together. The output is saved in
[reports/k8s/](reports/k8s/).

| TrainJob | Requests | Kueue | Result |
|----------|----------|-------|--------|
| `food101-sdk-ddp2` (SDK) | 2 × (1 CPU, 2 GiB) | admitted immediately (cpu 2/4, memory 4Gi/4Gi) | Complete, val acc 0.583 after 2 epochs, 107.7 s; model `food101-resnet50-k8s` v1 registered |
| `food101-ddp2-*` (YAML) | 2 × (2 CPU, 2 GiB) | Pending: *insufficient unused quota for cpu ... 2 more needed*, then admitted automatically when the first job finished | Complete, val acc 0.655 after 2 epochs, 99.3 s (2 threads per rank); model v2 registered |
| `food101-oversized` | 3 × (2 CPU, 1 GiB) | Pending: *request (6) > maximum capacity (4)*; it can never be admitted | stays suspended (`spec.suspend: true`), no pods created |

While a job waits, Kueue keeps its TrainJob suspended, so no pods are created. The quota
matters on this laptop: the Docker driver makes the node report the whole Docker VM
(8 CPU, 7.6 GiB) even though minikube is capped at 5.5 GiB, so the Kubernetes scheduler alone
would over-commit memory.

### What does not run locally

- **Multiple machines.** All "nodes" of a TrainJob are pods on the one minikube node. They do
  use separate network namespaces and talk over the pod network through a headless Service, so
  the setup is the same as on a real multi-node cluster.
- **GPU runtimes** (DeepSpeed, MLX, TorchTune LLM fine-tuning). These need NVIDIA GPUs, so the
  stock runtimes are not installed. `torch-distributed-cpu` replaces the stock
  `torch-distributed` runtime, whose image is the 4 GB CUDA build of PyTorch.
- **Gang readiness (`waitForPodsReady`) and preemption.** These are left at Kueue's defaults:
  with one queue there is nothing to preempt.

## Hyperparameter optimization (Katib)

Kubeflow **Katib v0.19.0** (standalone install, namespace `kubeflow`) searches for the best
ResNet-50 training configuration. Each trial is a small one-pod TrainJob (2 CPU, 2 GiB) that goes
through the same Kueue queue, runtime and image as the jobs above.

**Why Katib.** Katib is deprecated and will be replaced by Trainer's `OptimizationJob`. That
replacement is still alpha, supports only random search, and has no early stopping. Katib v0.19 is
the version that provides all three required strategies today.

### Algorithms available in the installed version

These were read from the `katib-config` ConfigMap of the cluster:

| Algorithm | Suggestion service | Used here |
|-----------|--------------------|-----------|
| `random`, `tpe` | hyperopt | **yes** (random search, TPE) |
| `bayesianoptimization` | scikit-optimize | **yes** (Gaussian process, `gp_hedge` acquisition) |
| `grid`, `multivariate-tpe` | Optuna | no |
| `cmaes`, `sobol` | goptuna | no |
| `hyperband` | hyperband | no |
| `enas`, `darts`, `pbt` | neural architecture search / population training | no |

Early stopping: `medianstop`. Metrics collectors: `StdOut`, `File`, `TensorFlowEvent`.

### Experiment set-up

The three experiments are [kubernetes/hpo/](kubernetes/hpo/) `food101-random.yaml`,
`food101-bayesian.yaml` and `food101-tpe.yaml`. They are identical except for the algorithm,
and a test checks this.

| Setting | Value |
|---------|-------|
| Objective | maximize `val_accuracy` (also collected: `val_loss`, `cpu_seconds`) |
| Learning rate | 1e-4 to 0.05, log-uniform |
| Batch size | 8, 16, 32 |
| Weight decay | 1e-6 to 0.01, log-uniform |
| Optimizer | SGD (momentum 0.9) or AdamW |
| Budget | 10 trials per strategy, 2 in parallel (the Kueue quota fits exactly two 2-CPU trials) |
| Early stopping | `medianstop`: after 3 finished trials, stop a trial whose first-epoch accuracy is below the median of the finished trials |
| Failure limit | 3 failed trials end the experiment |
| Trial size | [configs/hpo.yaml](configs/hpo.yaml): 3 epochs × 192 images (same image budget for every batch size), 112 px, 400 validation images |

Each trial prints one Katib-format line per epoch (`<RFC3339 time> epoch=1 val_accuracy=… val_loss=… cpu_seconds=…`),
which Katib's StdOut collector reads. It also logs a full MLflow run in experiment `food101-hpo`,
tagged with `katib_experiment`, `katib_trial` and `search_algorithm`. `scripts/hpo.py register`
registers the best trial's logged model as `food101-resnet50-hpo` with alias `hpo-best`.

**Katib v0.19 issues and their fixes.** Early stopping did not work out of the box:

- *The trial restarted after being stopped.* The metrics collector writes its marker file as the
  container user, and the trainer ran as root, so the files' owners did not match. The CPU runtime
  now runs pods as uid 1000.
- *Trials stayed "Running" forever.* When the shell exits right after the stop, the collector quits
  before it has reported the metrics. The trial command keeps the shell alive for 70 s after an
  early stop (`trap … EXIT`). The command also must not use `exec`.
- *MLflow marked stopped runs FAILED.* MLflow's retry code catches `Exception`, so the SIGTERM
  handler raises a `BaseException`. Stopped runs now end as `KILLED`, with the tag `stopped_by=SIGTERM`.

### Run

```powershell
python scripts\hpo.py run                 # random, then Bayesian, then TPE (one at a time)
python scripts\hpo.py run --only food101-tpe --replace
python scripts\hpo.py status
python scripts\hpo.py report              # reports\hpo\: README.md, trials.csv, summary.json, 4 charts
python scripts\hpo.py register            # best trial -> MLflow model food101-resnet50-hpo@hpo-best
```

The namespace needs the label `katib.kubeflow.org/metrics-collector-injection: enabled`, which is
set in `00-namespace.yaml`. Keep the laptop awake during a run: standby freezes the cluster, and the
time would otherwise be counted as trial time.

### Results

All three strategies ran on 17 December 2026 on the same cluster, one after the other. The full
report is in [reports/hpo/README.md](reports/hpo/README.md).

| Strategy | Trials | Best val acc | Duration (min) | Trial time (min) | CPU-min used | CPU-min reserved | Min to 0.70 | Min / trials / CPU-min to 0.538 (90% of best) | Early-stopped | Unsuccessful |
|----------|-------:|-------------:|---------------:|-----------------:|-------------:|-----------------:|-------------|----------------------------------------------:|--------------:|-------------:|
| Random search | 10 | 0.440 | 26.6 | 46.1 | 55.7 | 92.2 | not reached | not reached | 5 | 0 |
| Bayesian optimization | 10 | **0.598** | 42.6 | 73.0 | 94.1 | 145.9 | not reached | 14.7 / 4 / 36.3 | 1 | 0 |
| TPE | 10 | 0.325 | 22.9 | 39.9 | 44.9 | 79.7 | not reached | not reached | 6 | 0 |

- **Best configuration.** Trial `food101-bayesian-qk2twx6f` (Bayesian optimization) used AdamW,
  learning rate 8.8e-4, batch size 32 and weight decay 3.6e-4, and reached validation accuracy
  0.598 after 3 short epochs. It is registered as `food101-resnet50-hpo` version 1, alias `hpo-best`.
- **Bayesian optimization** found its best trial among its first four. Its last four trials all stayed close to it
  (AdamW, learning rate 7e-4 to 1.2e-3) and scored 0.525 to 0.570. Only 1 of its trials was
  early-stopped, so it also spent the most CPU: finished trials cost more than stopped ones.
- **TPE** finished only SGD trials at high learning rates, and these plateaued at 0.29 to 0.33.
  Its other 6 trials, mostly at low learning rates, were cut by the median rule after the first
  epoch, which made TPE the cheapest strategy.
- **One seed.** Each strategy ran 10 trials with a single seed, so this is not a general ranking of
  the algorithms.
- **The fixed target of 0.70**, set before the runs, was not reached by any strategy in this small
  budget (3 epochs of 192 images). The relative target, 90% of the best accuracy found, is reported
  so that the time-to-target comparison still says something.
- **Host standby.** During the Bayesian run the laptop went into standby for 36 minutes. This was
  recorded by Windows Kernel-Power events 506 and 507 and is listed in `configs/hpo.yaml` under
  `hpo.host_pauses`. That interval is subtracted from all wall-clock figures. CPU-minutes did not
  need a correction. Two earlier Bayesian runs were discarded: one because the laptop slept, one
  because the host was overloaded.

**CPU only, no GPU.** The original project measures GPU-minutes. This machine has no NVIDIA GPU,
so every cost above is a CPU measurement taken on an Intel i7-10610U:

- *CPU-min used* is the CPU time the trial containers actually consumed (cgroup `cpu.stat`).
- *CPU-min reserved* is trial wall time × the 2 cores each trial reserved.

These numbers are not GPU-minutes and should not be converted into GPU cost. No GPU benchmark was
run or estimated.

![Search progress](reports/hpo/convergence.png)
![Strategy comparison](reports/hpo/comparison.png)
![Trial outcomes](reports/hpo/trial_outcomes.png)
![Search space](reports/hpo/search_space.png)

## Model serving (KServe)

The best model from the hyperparameter search (`food101-resnet50-hpo@hpo-best`) is served on the
same Minikube cluster by **KServe**. A standalone **FastAPI** server is also provided, for local
testing without Kubernetes. Both use the same preprocessing and model code
([src/deployment/](src/deployment/)) and return the same predictions.

| Component | Version | Notes |
|-----------|---------|-------|
| KServe | v0.21.0 | `kserve.yaml` + stock runtimes; **Standard** deployment mode |
| cert-manager | v1.22.0 | Certificates for the KServe webhooks |
| KServe Python SDK | `kserve==0.21.0` | Inside the inference image only (it pins older pandas/psutil than the venv) |
| Inference image | `dtp-inference:0.1.0` | python:3.11-slim, torch 2.15.0 CPU, KServe SDK; shares its torch layer with the trainer image |

### Deployment mode and runtime choice

These were checked against the installed version:

- **Deployment mode.** The default *Knative* mode needs Knative Serving and a networking layer
  (Istio or Kourier), which is too much for this laptop's 5.5 GiB node. **Standard** mode creates
  a plain Deployment, Service and HorizontalPodAutoscaler instead. `k8s_setup.ps1` makes it the
  default.
- **No Ingress.** Ingress creation is disabled because there is no ingress controller.
  - Clients reach the model through `kubectl port-forward`, or from inside the cluster at
    `http://food101-classifier-predictor.serving`.
  - The `example.com` URL in the InferenceService status is the unused external host template.
- **Unused controllers.** The LLM (`llmisvc`) and local-model-cache controllers are scaled to zero.
  Their DaemonSets need node labels this node doesn't have, so they never run.

Serving runtimes installed by v0.21.0 (`kubectl get clusterservingruntimes`):

| Runtime | Formats | Usable for this model? |
|---------|---------|------------------------|
| `kserve-torchserve` (`pytorch/torchserve-kfs:0.9.0`) | pytorch | No: torch 2.1 cannot load a torch 2.15 `torch.export` program, and it needs a `.mar` archive |
| `kserve-tritonserver` (`tritonserver:23.05`) | pytorch (TorchScript), onnx, … | No: no `pt2` support, and a GPU-oriented image of many GB |
| `kserve-mlserver` (`seldonio/mlserver:1.7.1`) | mlflow, sklearn, xgboost, lightgbm | No: brings its own MLflow and torch versions; the model needs MLflow 3.18 and torch 2.15 |
| sklearn, xgboost, lightgbm, pmml, paddle, tensorflow, autogluon | - | Other frameworks |
| huggingface, vllm, sglang | LLMs | Not applicable (and GPU-oriented) |

So the project registers its own **ServingRuntime** `food101-pytorch-export`
([kubernetes/serving/20-servingruntime.yaml](kubernetes/serving/20-servingruntime.yaml)). It
handles the model format `pytorch-export` and runs the KServe Python SDK with this project's
preprocessing on CPU torch. The InferenceService only names the model format and the storage URI.
The rest is standard KServe: the storage initializer downloads the model from MinIO, readiness
probes check the model, and the HPA scales it.

### From MLflow to a prediction

```
scripts\serve.py export
   MLflow  models:/food101-resnet50-hpo@hpo-best  (version 1 = Katib trial food101-bayesian-qk2twx6f)
     └─ model.pt2 (torch.export program, unchanged) + serving.json (classes, preprocessing, provenance)
        ├─ models\serving\                      (local copy, used by the FastAPI server)
        └─ s3://models/food101-resnet50-hpo/v1  (MinIO); the model version is tagged serving_bundle
scripts\serve.py deploy
   InferenceService food101-classifier  (namespace serving, Standard mode)
     init: storage-initializer  s3://models/... -> /mnt/models    (credentials: Secret dtp-model-storage)
     pod:  dtp-inference  python -m src.deployment.kserve_model   (1 torch thread, 0.5-1 CPU, 768Mi-1.5Gi)
     HPA:  1-2 replicas, target 60 % of the CPU request
```

- **Preparing the model.** The `pt2` file MLflow logged is loaded with `torch.export.load` in the
  server. Neither MLflow nor torchvision is needed at inference. Its outputs are identical to
  MLflow's own loader (maximum difference 0.0), and a batch size of 1 works.
- **Preprocessing** ([src/deployment/preprocess.py](src/deployment/preprocess.py)) repeats the
  training path for any uploaded image (JPEG, PNG, WebP, …):
  1. Resize the shorter side and centre-crop to 224 px.
  2. Normalize with the dataset mean and std.
  3. Resize to 112 px (bilinear, antialiased).

  A test checks that the result equals the training pipeline's output.
- **Response.** The predicted class, its confidence (softmax probability), the top-k classes,
  the model version, the server-side time and the pod that answered.

### Run it

```powershell
.\scripts\k8s_setup.ps1 -SkipInstall      # (first time: without -SkipInstall) KServe, runtime, secret, images
python scripts\serve.py export             # MLflow -> serving bundle (local + MinIO)
python scripts\serve.py deploy             # InferenceService, waits until Ready
python scripts\serve.py status             # conditions, pods, service, HPA
python scripts\fetch_test_images.py        # 3 Food-101 *test* images per class -> data\samples\
python scripts\predict.py data\samples\food101-test --repeat 3          # KServe via port-forward
python scripts\predict.py data\samples\food101-test --load 180 --concurrency 4   # autoscaling

uvicorn src.deployment.api:app --port 8080                               # standalone FastAPI
python scripts\predict.py data\samples\food101-test --target fastapi     # multipart upload
curl.exe -F "file=@data/samples/food101-test/ramen/3545.jpg" http://127.0.0.1:8080/predict
```

KServe request (v1 protocol), for example through `kubectl port-forward -n serving svc/food101-classifier-predictor 8081:80`:

```
POST /v1/models/food101-classifier:predict
{"instances": [{"image": {"b64": "<base64 image>"}}], "top_k": 3}

{"predictions": [{"label": "ramen", "confidence": 0.5732,
                  "top_k": [{"label": "ramen", "confidence": 0.5732},
                            {"label": "escargots", "confidence": 0.1179},
                            {"label": "croque_madame", "confidence": 0.0869}]}],
 "model_version": "food101-resnet50-hpo/1", "inference_ms": 75.3,
 "served_by": "<predictor pod name>"}
```

### Results

Prediction test: 30 images from Food-101's **test split** (3 per class). Training and the HPO
search used only the train split, so the model had never seen them. Each image was sent 3 times;
the outputs are saved in `reports/serving/`.

| Server | Correct | Accuracy | Round trip mean / p50 / p95 (ms) | Server-side mean (ms) |
|--------|--------:|---------:|----------------------------------|----------------------:|
| KServe (port-forward) | 19/30 | 0.633 | 79.0 / 76.1 / 96.2 | 70.4 |
| FastAPI (local) | 19/30 | 0.633 | 76.0 / 74.0 / 92.1 | 74.0 |

- **Identical predictions.** Both servers return the same class and confidence for every image.
- **Accuracy as expected.** 0.633 matches the model's 0.598 validation accuracy (3 short epochs on
  112 px images).
- **Strong and weak classes.** Cheese plate, donuts, escargots and ramen were all correct. Beef
  carpaccio and strawberry shortcake were all wrong, mostly predicted as caprese salad.
- **Timing.** Mostly the ResNet-50 forward pass on one CPU thread.

Autoscaling test: an in-cluster Job with 4 parallel clients for 3 minutes, calling the Service.
Results are in `reports/serving/kserve_load_test.json` and `autoscaling_hpa.log`.

| Time (UTC) | Event |
|------------|-------|
| 14:38:41 | CPU at 142 % of the request (target 60 %), so the HPA asks for 2 replicas |
| 14:39:29 | Second replica Ready: model downloaded from MinIO and loaded |
| 14:39:30 to 14:41:30 | The Service spreads requests over both pods; throughput rises from about 14 to about 20 requests/s |
| 14:46:32 | 5 minutes after the load ended, the HPA scales back to 1 replica |

The run sent 2,832 requests with 0 errors: 1,977 to the first pod and 855 to the second.
Latency was 263 ms at p50 and 412 ms at p95 with 4 requests in flight.
The JSON summary's 14.52 req/s divides by 195 s, but the load ran for 180 s, because the load
generator stopped its clock at the next 15 s progress tick. The real average is about
15.7 req/s. The bug was found and fixed in Phase 9.

Autoscaling limits on this setup:

- **Port-forward pins one pod.** A `kubectl port-forward` sends everything to a single pod, which
  is why the load test runs inside the cluster.
- **No scale to zero.** Standard mode does not support it.
- **Fixed scale-down delay.** KServe v0.21 builds the HPA's scaling behaviour from its own
  ConfigMap: scale up immediately, scale down after the Kubernetes default 5-minute window.
  `autoScaling.behavior` in the InferenceService is not copied over.
- **Two replicas at most.** `maxReplicas` is 2 because the minikube node has 5.5 GiB.

**Tests.** `tests/test_serving.py` covers preprocessing parity with training, the classifier, the
FastAPI endpoints (upload, bad image, empty upload), the bundle metadata and the consistency of
the manifests. `tests/test_kserve_model.py` checks KServe request parsing. It needs the KServe SDK,
so it is skipped in the venv and runs in the inference image:

```powershell
docker run --rm -v "${PWD}\tests\test_kserve_model.py:/app/tests/test_kserve_model.py:ro" --entrypoint sh dtp-inference:0.1.0 -c "pip install -q --user pytest && python -m pytest -q -p no:cacheprovider /app/tests"
```

## Evaluation (Phase 9)

Four experiments measure the platform on the laptop: CPU only, 4 physical cores, no GPU. All
numbers come from real runs. The analysis is in
[reports/evaluation/README.md](reports/evaluation/README.md), and the generated tables and charts
are in [reports/evaluation/results.md](reports/evaluation/results.md).

| Experiment | How | Main result |
|---|---|---|
| 1. Training scalability | 1 / 2 / 4 DDP workers, same global batch (16) and 300 steps | 10.26 / 9.16 / 8.75 img/s: speedup 0.89 and 0.85, efficiency 45 % and 21 %, because all workers share the same 4 cores. Final accuracy 0.808 / 0.775 / 0.760 |
| 2. Fault tolerance | Rank 1 killed at step 160 and at step 199, automatic restart from the last checkpoint | Recovery took 28 s and 101 s (9 s restart, then recomputation of the lost steps). Final weights identical to the uninterrupted run |
| 3. HPO strategies | Phase 6 Katib runs, re-analysed, not re-run | Bayesian 0.598 (94 CPU-min), random 0.440 (56), TPE 0.325 (45). No strategy reached 0.70 |
| 4. Infrastructure | Kueue, quotas, TrainJob, MLflow, Katib, KServe | Admission within 1 s. A job that does not fit waits 159 s for the quota. A 6-CPU job is never admitted. TrainJob at 94 % of local speed. KServe about 13.5 req/s per pod, cold start 25-58 s |

Main bottlenecks: the 4 shared cores, memory (minikube's 5.5 GiB cannot hold training and serving
at the same time), BatchNorm on small per-worker batches, and validation (9-13 % of wall time).

```powershell
python scripts\benchmark.py scaling          # Experiment 1 (idle machine, about 30 min)
python scripts\benchmark.py fault            # Experiment 2 (about 23 min)
python scripts\infra_eval.py katib           # Experiment 3 analysis
python scripts\infra_eval.py kueue           # Experiment 4 (cluster running; see reports/evaluation/README.md)
python scripts\infra_eval.py kserve
python scripts\infra_eval.py mlflow
python scripts\infra_eval.py collect
python scripts\evaluation_report.py          # CSV files, charts and results.md
```

Each run writes its report, training log and a machine snapshot (CPU, free RAM, CPU load before
the run) to `reports/evaluation/raw/`. Benchmark runs are logged to the MLflow experiment
`phase9-evaluation`, without registering models. `benchmark.py` keeps the laptop awake while it
runs. `tests/test_evaluation.py` covers the speedup, time-to-target and recovery-timeline
calculations and the Kueue timing parser.

## Continuous integration (GitHub Actions)

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs on every push to `main`, on every pull
request and on demand (`workflow_dispatch`). It uses GitHub-hosted Ubuntu runners: CPU only, no
GPU. It does not deploy anything. The local MinIO, MLflow server and minikube cluster are not
reachable from GitHub and the workflow does not try to reach them. It needs no repository
secrets, and it builds the images without pushing them to a registry.

```
quality ──┬── tests ───┐
          └── smoke ───┴── docker
```

| Job | What it checks | Artifacts |
|-----|----------------|-----------|
| `quality` | `ruff check`, `ruff format --check` (version pinned in `requirements-dev.txt`), every YAML file under `configs/`, `kubernetes/`, `.github/` parses | none |
| `tests` | health check, then the whole pytest suite. Tests that need MinIO, the DVC dataset or the KServe SDK skip themselves; the job summary lists them with the reason | `test-results` (JUnit XML) |
| `smoke` | `scripts/ci_smoke.py`, see below | `smoke-report` (report, metrics, `serving.json`, server log), `serving-bundle` (kept 1 day, passed to `docker`) |
| `docker` | builds `docker/trainer.Dockerfile` and `docker/inference.Dockerfile` with Buildx and the GitHub Actions layer cache; runs the trainer image (imports, CPU-only torch, CLI); starts the inference image on the smoke-test model and calls the KServe v1 `:predict` endpoint, including an invalid image that must get a 400; runs `tests/test_kserve_model.py` inside the inference image | `docker-build` (image sizes, IDs, layer history) |

Python dependencies come from `requirements.txt`, which points pip at the PyTorch CPU wheel
index, so no CUDA packages are downloaded. pip downloads are cached between runs. A newer push
to the same branch cancels a run still in progress.

**The smoke test** ([scripts/ci_smoke.py](scripts/ci_smoke.py), config
[configs/ci.yaml](configs/ci.yaml)) runs the platform's own code end to end, with a dataset small
enough for a CI runner:

1. **data**: builds a synthetic 3-class image dataset (36 JPEGs) and packs it into tar shards
   with the same `build_shards` code as the Food-101 pipeline.
2. **train**: `python -m src.training.train` with 2 DDP workers (`gloo`), ResNet-50 from random
   weights at 64 px, 2 epochs, MLflow logging to a local SQLite store. Checks the world size,
   the step count, that two step checkpoints were kept (`keep_last: 2`), and that
   `best_model.pt` loads strictly into a fresh ResNet-50.
3. **resume**: runs again with 3 epochs and checks that training continued from the last
   checkpoint's global step rather than starting over.
4. **serve**: downloads the MLflow model logged by the run, builds a serving bundle
   (`model.pt2` + `serving.json`), starts the FastAPI server and checks `/health`, `/model`, a
   prediction for each class image, and the 400 / 422 error responses.

It writes `ci-artifacts/smoke_report.json` and exits non-zero if any check fails. The model
learns very little from random weights in two epochs; the job checks that the pipeline works, not
accuracy. It takes about 2.5 minutes on the laptop.

### Reproduce the workflow locally (PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
python -m ruff check .
python -m ruff format --check .
python -m pytest -rs
python scripts\ci_smoke.py
docker build -f docker\trainer.Dockerfile -t dtp-trainer:ci .
docker build -f docker\inference.Dockerfile -t dtp-inference:ci .
docker run -d --name predictor -p 8080:8080 -v "${PWD}\ci-artifacts\bundle:/mnt/models:ro" dtp-inference:ci --model_name=food101-classifier --model_dir=/mnt/models --http_port=8080
Invoke-RestMethod http://127.0.0.1:8080/v1/models/food101-classifier
docker rm -f predictor
```

`ci-artifacts/` is git-ignored and can be deleted afterwards. To run the steps on Linux as GitHub
does, from a clean copy of the repository:

```powershell
docker run --rm -v "${PWD}:/work" -w /work python:3.11 bash -c "pip install -r requirements-dev.txt && python -m pytest -rs && python scripts/ci_smoke.py"
```

### Run it on GitHub

1. Push the repository to GitHub. The workflow starts on the push to `main`.
2. Open the **Actions** tab, then the **CI** run. Each job's page shows a summary (test counts,
   smoke-test checks, image sizes); the artifacts are at the bottom of the run page.
3. To run it again without a new commit: **Actions → CI → Run workflow**, or
   `gh workflow run ci.yml` followed by `gh run watch`.

## Configuration

All defaults live in [configs/default.yaml](configs/default.yaml): data, training,
distributed settings (`gloo`, world size, master address/port), Optuna settings and MLflow
tracking. Load it with `src.config.load_config()`.

## Notes for Windows

- PyTorch's TCP store on Windows is built without libuv, so the scripts set `USE_LIBUV=0`
  before starting a process group.
- Keep `num_workers: 0` for data loaders on Windows unless you need extra loader processes.
