"""Project health check: verifies the local environment is ready for development."""

import importlib
import os
import platform
import shutil
import socket
import sys
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("USE_LIBUV", "0")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings("ignore")

REQUIRED_PACKAGES = [
    "torch",
    "torchvision",
    "numpy",
    "pandas",
    "sklearn",
    "yaml",
    "pydantic",
    "psutil",
    "mlflow",
    "optuna",
    "fastapi",
    "uvicorn",
]
REQUIRED_DIRS = [
    "configs",
    "data",
    "src/data",
    "src/models",
    "src/training",
    "src/distributed",
    "src/optimization",
    "src/deployment",
    "src/pipelines",
    "kubernetes",
    "docker",
    "tests",
    "scripts",
    "mlruns",
    "checkpoints",
    "reports",
    ".github/workflows",
]
EXTERNAL_TOOLS = ["git", "docker", "kubectl", "minikube", "kind", "helm"]

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


def check_python() -> tuple[str, str]:
    version = platform.python_version()
    ok = (3, 10) <= sys.version_info[:2] <= (3, 12)
    in_venv = sys.prefix != sys.base_prefix
    detail = f"{version} ({'venv' if in_venv else 'system'})"
    if not ok:
        return FAIL, f"{detail} - use Python 3.10-3.12"
    return (PASS if in_venv else WARN), detail


def check_packages() -> tuple[str, str]:
    missing, versions = [], []
    for name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(name)
            versions.append(f"{name}={getattr(module, '__version__', '?')}")
        except ImportError:
            missing.append(name)
    if missing:
        return FAIL, "missing: " + ", ".join(missing)
    return PASS, ", ".join(versions)


def check_torch_cpu() -> tuple[str, str]:
    import torch

    torch.manual_seed(0)
    model = torch.nn.Linear(16, 4)
    x = torch.randn(8, 16)
    loss = model(x).pow(2).mean()
    loss.backward()
    assert model.weight.grad is not None
    detail = (
        f"torch {torch.__version__}, threads={torch.get_num_threads()}, "
        f"cuda_available={torch.cuda.is_available()}"
    )
    return PASS, detail


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def check_distributed() -> tuple[str, str]:
    import torch
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        return FAIL, "torch.distributed with gloo backend is not available"

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{_free_port()}",
        rank=0,
        world_size=1,
    )
    try:
        tensor = torch.ones(3)
        dist.all_reduce(tensor)
        assert torch.equal(tensor, torch.ones(3))
    finally:
        dist.destroy_process_group()
    return PASS, "gloo process group init + all_reduce OK"


def check_mlflow() -> tuple[str, str]:
    import mlflow

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        mlflow.set_tracking_uri("sqlite:///" + Path(tmp, "mlflow.db").as_posix())
        try:
            exp_id = mlflow.create_experiment(
                "health-check", artifact_location=Path(tmp, "artifacts").as_uri()
            )
            with mlflow.start_run(experiment_id=exp_id):
                mlflow.log_param("check", "ok")
                mlflow.log_metric("value", 1.0)
            count = len(mlflow.search_runs(experiment_ids=[exp_id]))
        finally:
            mlflow.set_tracking_uri(None)
    return PASS, f"mlflow {mlflow.__version__}, logged {count} run"


def check_optuna() -> tuple[str, str]:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(lambda t: (t.suggest_float("x", -5, 5) - 2) ** 2, n_trials=10)
    return PASS, f"optuna {optuna.__version__}, best x={study.best_params['x']:.2f}"


def check_project_layout() -> tuple[str, str]:
    from src.config import load_config

    missing = [d for d in REQUIRED_DIRS if not (PROJECT_ROOT / d).is_dir()]
    if missing:
        return FAIL, "missing dirs: " + ", ".join(missing)
    config = load_config()
    return PASS, f"{len(REQUIRED_DIRS)} dirs present, config '{config['project']['name']}' loaded"


def check_external_tools() -> tuple[str, str]:
    found = [t for t in EXTERNAL_TOOLS if shutil.which(t)]
    missing = [t for t in EXTERNAL_TOOLS if t not in found]
    detail = f"found: {', '.join(found) or 'none'}"
    if missing:
        return WARN, f"{detail}; missing: {', '.join(missing)} (needed from Phase Docker/K8s)"
    return PASS, detail


def check_resources() -> tuple[str, str]:
    import psutil

    cores = psutil.cpu_count(logical=False)
    threads = psutil.cpu_count(logical=True)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(str(PROJECT_ROOT))
    detail = (
        f"{cores} cores/{threads} threads, RAM {mem.total / 2**30:.1f} GB "
        f"({mem.available / 2**30:.1f} free), disk {disk.free / 2**30:.0f} GB free"
    )
    return (PASS if mem.total >= 8 * 2**30 else WARN), detail


CHECKS: list[tuple[str, Callable[[], tuple[str, str]]]] = [
    ("Python", check_python),
    ("Packages", check_packages),
    ("PyTorch CPU", check_torch_cpu),
    ("Distributed (gloo)", check_distributed),
    ("MLflow tracking", check_mlflow),
    ("Optuna HPO", check_optuna),
    ("Project layout", check_project_layout),
    ("System resources", check_resources),
    ("External tools", check_external_tools),
]


def run_checks() -> list[tuple[str, str, str]]:
    results = []
    for name, check in CHECKS:
        try:
            status, detail = check()
        except Exception as exc:
            status, detail = FAIL, f"{type(exc).__name__}: {exc}"
        results.append((name, status, detail))
    return results


def main() -> int:
    results = run_checks()
    width = max(len(name) for name, _, _ in results)
    print(f"\nHealth check - {PROJECT_ROOT.name}\n")
    for name, status, detail in results:
        print(f"  [{status}] {name.ljust(width)}  {detail}")
    failures = sum(status == FAIL for _, status, _ in results)
    warnings_count = sum(status == WARN for _, status, _ in results)
    print(
        f"\n{len(results) - failures - warnings_count} passed, "
        f"{warnings_count} warnings, {failures} failed\n"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
