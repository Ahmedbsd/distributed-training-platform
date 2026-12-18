from pathlib import Path

import yaml

from src.k8s.jobs import (
    QUEUE_LABEL,
    JobSpec,
    quota_usage,
    train_command,
    workload_rows,
    workload_state,
)
from src.training.config import load_run_config

ROOT = Path(__file__).resolve().parents[1]


def load_manifests(*names: str) -> list[dict]:
    docs = []
    for name in names:
        docs += [d for d in yaml.safe_load_all((ROOT / name).read_text(encoding="utf-8")) if d]
    return docs


def test_train_command_fetches_data_then_runs_torchrun():
    command, args = train_command(JobSpec(name="job-a", overrides=["training.epochs=1"]))
    assert command[:2] == ["sh", "-c"]
    script = command[2]
    assert script.index("minio_sync.py download") < script.index("exec torchrun")
    assert "-m src.training.train --config configs/k8s.yaml --run-name job-a" in script
    assert args == ["--set", "training.epochs=1"]


def test_k8s_config_loads_and_targets_cluster_services():
    cfg = load_run_config(ROOT / "configs/k8s.yaml")
    assert cfg.training.device == "cpu"
    assert cfg.distributed.backend == "gloo"
    assert cfg.tracking.tracking_uri.startswith("http://host.minikube.internal")
    assert cfg.tracking.artifact_store == "minio"


def test_manifests_link_queue_runtime_and_jobs():
    docs = load_manifests(
        "kubernetes/10-kueue-queues.yaml",
        "kubernetes/30-runtime-torch-cpu.yaml",
        "kubernetes/trainjobs/food101-ddp2.yaml",
        "kubernetes/trainjobs/oversized.yaml",
    )
    by_kind: dict[str, list[dict]] = {}
    for doc in docs:
        by_kind.setdefault(doc["kind"], []).append(doc)

    cluster_queue = by_kind["ClusterQueue"][0]
    local_queue = by_kind["LocalQueue"][0]
    runtime = by_kind["ClusterTrainingRuntime"][0]
    assert local_queue["spec"]["clusterQueue"] == cluster_queue["metadata"]["name"]
    flavor = cluster_queue["spec"]["resourceGroups"][0]["flavors"][0]
    assert flavor["name"] == by_kind["ResourceFlavor"][0]["metadata"]["name"]
    quota = {r["name"]: r["nominalQuota"] for r in flavor["resources"]}

    for job in by_kind["TrainJob"]:
        assert job["metadata"]["labels"][QUEUE_LABEL] == local_queue["metadata"]["name"]
        assert job["metadata"]["namespace"] == local_queue["metadata"]["namespace"]
        assert job["spec"]["runtimeRef"]["name"] == runtime["metadata"]["name"]
        trainer = job["spec"]["trainer"]
        assert "nvidia.com/gpu" not in trainer["resourcesPerNode"]["limits"]
        cpu_total = trainer["numNodes"] * int(trainer["resourcesPerNode"]["requests"]["cpu"])
        fits = cpu_total <= quota["cpu"]
        assert fits == (job["metadata"].get("name") != "food101-oversized")


def workload(conditions: list[dict], owner: str = "job-a") -> dict:
    return {
        "metadata": {
            "name": f"trainjob-{owner}",
            "ownerReferences": [{"kind": "TrainJob", "name": owner}],
        },
        "spec": {"queueName": "training-queue"},
        "status": {"conditions": conditions},
    }


def test_workload_state_reports_admission_and_pending_reason():
    admitted = workload(
        [
            {"type": "QuotaReserved", "status": "True", "message": "Quota reserved"},
            {"type": "Admitted", "status": "True", "message": "The workload is admitted"},
        ]
    )
    pending = workload(
        [{"type": "QuotaReserved", "status": "False", "message": "insufficient quota for cpu"}],
        owner="job-b",
    )
    finished = workload([{"type": "Finished", "status": "True", "message": "done"}], owner="job-c")
    assert workload_state(admitted) == ("Admitted", "The workload is admitted")
    assert workload_state(pending) == ("Pending", "insufficient quota for cpu")
    assert workload_state(finished)[0] == "Finished"
    rows = workload_rows([finished, pending, admitted])
    assert [row["trainjob"] for row in rows] == ["job-a", "job-b", "job-c"]


def test_quota_usage_combines_spec_and_status():
    cluster_queue = {
        "spec": {
            "resourceGroups": [
                {
                    "flavors": [
                        {
                            "name": "default-flavor",
                            "resources": [
                                {"name": "cpu", "nominalQuota": 4},
                                {"name": "memory", "nominalQuota": "4Gi"},
                            ],
                        }
                    ]
                }
            ]
        },
        "status": {
            "flavorsUsage": [
                {"name": "default-flavor", "resources": [{"name": "cpu", "total": "2"}]}
            ]
        },
    }
    assert quota_usage(cluster_queue) == {"cpu": "2/4", "memory": "0/4Gi"}
