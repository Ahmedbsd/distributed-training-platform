"""Submit training TrainJobs with the Kubeflow SDK and read their Kueue admission state.

The TrainJob runs the project's image under the `torch-distributed-cpu` runtime. Each pod
downloads the dataset shards from MinIO, then `torchrun` starts one rank of
`src.training.train`; Kubeflow Trainer provides the rendezvous settings (PET_* variables).
"""

from dataclasses import dataclass, field

QUEUE_LABEL = "kueue.x-k8s.io/queue-name"
KUEUE_GROUP = "kueue.x-k8s.io"
KUEUE_VERSION = "v1beta2"

DEFAULT_NAMESPACE = "training"
DEFAULT_QUEUE = "training-queue"
DEFAULT_CLUSTER_QUEUE = "training-cluster-queue"
DEFAULT_RUNTIME = "torch-distributed-cpu"
DEFAULT_IMAGE = "dtp-trainer:0.1.0"
DEFAULT_CONFIG = "configs/k8s.yaml"

FETCH_DATA = (
    'python scripts/minio_sync.py download "$DATA_BUCKET" "$DATA_PREFIX" data/shards/food101'
)


@dataclass
class JobSpec:
    name: str
    nodes: int = 2
    cpu: str = "1"
    memory: str = "2Gi"
    queue: str = DEFAULT_QUEUE
    runtime: str = DEFAULT_RUNTIME
    image: str = DEFAULT_IMAGE
    config: str = DEFAULT_CONFIG
    overrides: list[str] = field(default_factory=list)


def train_command(spec: JobSpec) -> tuple[list[str], list[str]]:
    """Container command and args: fetch the shards, then exec torchrun for this pod's rank."""
    script = (
        f"{FETCH_DATA} && exec torchrun -m src.training.train "
        f'--config {spec.config} --run-name {spec.name} "$@"'
    )
    args = [arg for override in spec.overrides for arg in ("--set", override)]
    return ["sh", "-c", script, "train"], args


def submit(spec: JobSpec, namespace: str = DEFAULT_NAMESPACE) -> str:
    from kubeflow.trainer import CustomTrainerContainer, KubernetesBackendConfig, TrainerClient
    from kubeflow.trainer.options import Labels, Name, TrainerArgs, TrainerCommand

    client = TrainerClient(KubernetesBackendConfig(namespace=namespace))
    command, args = train_command(spec)
    options = [Name(spec.name), Labels({QUEUE_LABEL: spec.queue}), TrainerCommand(command)]
    if args:
        options.append(TrainerArgs(args))
    return client.train(
        runtime=client.get_runtime(spec.runtime),
        trainer=CustomTrainerContainer(
            image=spec.image,
            num_nodes=spec.nodes,
            resources_per_node={"cpu": spec.cpu, "memory": spec.memory},
        ),
        options=options,
    )


def condition(obj: dict, kind: str) -> dict | None:
    for item in obj.get("status", {}).get("conditions", []):
        if item.get("type") == kind:
            return item
    return None


def workload_state(workload: dict) -> tuple[str, str]:
    """Summarize a Kueue Workload as (state, message)."""
    for kind in ("Finished", "Evicted", "Admitted", "QuotaReserved"):
        found = condition(workload, kind)
        if found and found.get("status") == "True":
            return kind, found.get("message", "")
    pending = condition(workload, "QuotaReserved")
    return "Pending", (pending or {}).get("message", "waiting for the scheduler")


def owner_trainjob(workload: dict) -> str | None:
    for ref in workload.get("metadata", {}).get("ownerReferences", []):
        if ref.get("kind") == "TrainJob":
            return ref.get("name")
    return None


def workload_rows(workloads: list[dict]) -> list[dict]:
    rows = []
    for workload in workloads:
        state, message = workload_state(workload)
        rows.append(
            {
                "trainjob": owner_trainjob(workload) or "-",
                "workload": workload["metadata"]["name"],
                "queue": workload.get("spec", {}).get("queueName", "-"),
                "state": state,
                "message": message,
            }
        )
    return sorted(rows, key=lambda row: row["trainjob"])


def quota_usage(cluster_queue: dict) -> dict[str, str]:
    """`used/nominal` per resource for the first flavor of a ClusterQueue."""
    nominal = {}
    for group in cluster_queue["spec"].get("resourceGroups", []):
        for flavor in group.get("flavors", []):
            for resource in flavor.get("resources", []):
                nominal[resource["name"]] = str(resource["nominalQuota"])
    used = {}
    for flavor in cluster_queue.get("status", {}).get("flavorsUsage", []):
        for resource in flavor.get("resources", []):
            used[resource["name"]] = str(resource.get("total", 0))
    return {name: f"{used.get(name, '0')}/{quota}" for name, quota in nominal.items()}


class KueueView:
    """Read-only access to Kueue objects through the current kubeconfig context."""

    def __init__(self, namespace: str = DEFAULT_NAMESPACE):
        from kubernetes import client, config

        config.load_kube_config()
        self.api = client.CustomObjectsApi()
        self.namespace = namespace

    def workloads(self) -> list[dict]:
        result = self.api.list_namespaced_custom_object(
            KUEUE_GROUP, KUEUE_VERSION, self.namespace, "workloads"
        )
        return result.get("items", [])

    def cluster_queue(self, name: str = DEFAULT_CLUSTER_QUEUE) -> dict:
        return self.api.get_cluster_custom_object(KUEUE_GROUP, KUEUE_VERSION, "clusterqueues", name)
