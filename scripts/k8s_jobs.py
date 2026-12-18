"""Submit and monitor Kubeflow TrainJobs queued by Kueue (current kubeconfig context).

Examples (PowerShell, venv active):
  python scripts\\k8s_jobs.py submit food101-sdk-ddp2 --wait --logs
  python scripts\\k8s_jobs.py submit food101-sdk-small --nodes 1 --set training.epochs=1
  python scripts\\k8s_jobs.py status
  python scripts\\k8s_jobs.py logs food101-sdk-ddp2 --step node-1
  python scripts\\k8s_jobs.py delete food101-sdk-ddp2
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tabulate import tabulate  # noqa: E402

from src.k8s.jobs import (  # noqa: E402
    DEFAULT_IMAGE,
    DEFAULT_NAMESPACE,
    DEFAULT_QUEUE,
    DEFAULT_RUNTIME,
    JobSpec,
    KueueView,
    quota_usage,
    submit,
    workload_rows,
)


def trainer_client(namespace: str):
    from kubeflow.trainer import KubernetesBackendConfig, TrainerClient

    return TrainerClient(KubernetesBackendConfig(namespace=namespace))


def print_status(namespace: str) -> None:
    view = KueueView(namespace)
    cluster_queue = view.cluster_queue()
    queue = cluster_queue.get("status", {})
    print(
        f"ClusterQueue {cluster_queue['metadata']['name']}: "
        f"admitted={queue.get('admittedWorkloads', 0)} pending={queue.get('pendingWorkloads', 0)} "
        + ", ".join(f"{name} {value}" for name, value in quota_usage(cluster_queue).items())
    )
    rows = workload_rows(view.workloads())
    print(tabulate(rows, headers="keys", maxcolwidths=[None, None, None, None, 70]))

    jobs = trainer_client(namespace).list_jobs()
    print()
    print(
        tabulate(
            [
                {
                    "trainjob": job.name,
                    "status": job.status,
                    "nodes": job.num_nodes,
                    "steps": ", ".join(f"{s.name}:{s.status}" for s in job.steps) or "-",
                    "created": job.creation_timestamp.strftime("%H:%M:%S"),
                }
                for job in sorted(jobs, key=lambda j: j.creation_timestamp)
            ],
            headers="keys",
        )
    )


def wait_for(name: str, namespace: str, timeout: int) -> str:
    client = trainer_client(namespace)
    last = None

    def report(job) -> None:
        nonlocal last
        state = (job.status, tuple((s.name, s.status) for s in job.steps))
        if state != last:
            steps = ", ".join(f"{s.name}:{s.status}" for s in job.steps) or "no pods yet"
            print(f"{time.strftime('%H:%M:%S')} {name}: {job.status} ({steps})", flush=True)
            last = state

    job = client.wait_for_job_status(
        name, status={"Complete", "Failed"}, timeout=timeout, polling_interval=5, callbacks=[report]
    )
    return job.status


def cmd_submit(args) -> int:
    overrides = list(args.set)
    if args.cpu.isdigit():
        overrides.insert(0, f"distributed.threads_per_worker={args.cpu}")
    spec = JobSpec(
        name=args.name,
        nodes=args.nodes,
        cpu=args.cpu,
        memory=args.memory,
        queue=args.queue,
        runtime=args.runtime,
        image=args.image,
        overrides=overrides,
    )
    name = submit(spec, args.namespace)
    print(f"Submitted TrainJob {name} to LocalQueue {args.queue}")
    if not args.wait:
        return 0
    status = wait_for(name, args.namespace, args.timeout)
    if args.logs:
        for line in trainer_client(args.namespace).get_job_logs(name, step="node-0"):
            print(line)
    return 0 if status == "Complete" else 1


def cmd_status(args) -> int:
    print_status(args.namespace)
    return 0


def cmd_logs(args) -> int:
    for line in trainer_client(args.namespace).get_job_logs(
        args.name, step=args.step, follow=args.follow
    ):
        print(line)
    return 0


def cmd_delete(args) -> int:
    trainer_client(args.namespace).delete_job(args.name)
    print(f"Deleted TrainJob {args.name}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    sub = parser.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("submit", help="submit a training TrainJob through the Kubeflow SDK")
    sp.add_argument("name", help="TrainJob name (also the MLflow run name)")
    sp.add_argument("--nodes", type=int, default=2)
    sp.add_argument(
        "--cpu", default="1", help="CPUs per pod; Trainer starts one rank per CPU (default 1)"
    )
    sp.add_argument("--memory", default="2Gi", help="memory per pod")
    sp.add_argument("--queue", default=DEFAULT_QUEUE)
    sp.add_argument("--runtime", default=DEFAULT_RUNTIME)
    sp.add_argument("--image", default=DEFAULT_IMAGE)
    sp.add_argument("--set", action="append", default=[], help="training config override")
    sp.add_argument("--wait", action="store_true", help="wait until the job completes or fails")
    sp.add_argument("--timeout", type=int, default=3600)
    sp.add_argument("--logs", action="store_true", help="print node-0 logs after waiting")
    sp.set_defaults(func=cmd_submit)

    sub.add_parser("status", help="Kueue admission and TrainJob status").set_defaults(
        func=cmd_status
    )

    lp = sub.add_parser("logs")
    lp.add_argument("name")
    lp.add_argument("--step", default="node-0")
    lp.add_argument("--follow", action="store_true")
    lp.set_defaults(func=cmd_logs)

    dp = sub.add_parser("delete")
    dp.add_argument("name")
    dp.set_defaults(func=cmd_delete)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
