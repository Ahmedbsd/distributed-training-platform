import pytest

from src.evaluation.analysis import efficiency, recovery_timeline, speedup, time_to_target
from src.evaluation.results import scalability_rows

CRASH_LOG = """\
10:00:00 [launcher] Attempt 0: starting 2 worker(s) on 127.0.0.1:5000
10:01:40 [rank 0] epoch 2 step 59/100 loss 0.5 lr 0.005 4.6 img/s per worker
10:01:42 [rank 1] Simulated failure: rank 1 crashing at global step 160
10:01:42 [rank 0] epoch 2 step 60/100 loss 0.5 lr 0.005 4.6 img/s per worker
10:01:43 [launcher] Attempt 0 failed: process 1 terminated with exit code 17
10:01:43 [launcher] Attempt 1: starting 2 worker(s) on 127.0.0.1:5001
10:01:52 [rank 0] Resumed from step_00000150.pt (epoch 1, step 50/100, global step 150)
10:02:10 [rank 0] epoch 2 step 59/100 loss 0.5 lr 0.005 4.6 img/s per worker
10:02:12 [rank 0] epoch 2 step 60/100 loss 0.5 lr 0.005 4.6 img/s per worker
"""


def test_speedup_and_efficiency():
    assert speedup(120.0, 60.0) == 2.0
    assert efficiency(2.0, 4) == 50.0
    assert efficiency(speedup(100.0, 100.0), 1) == 100.0


def test_time_to_target_takes_the_first_evaluation_that_reaches_it():
    evaluations = [
        {"val_accuracy": 0.6, "train_seconds": 50, "epoch": 0.5},
        {"val_accuracy": 0.76, "train_seconds": 100, "epoch": 1.0},
        {"val_accuracy": 0.74, "train_seconds": 150, "epoch": 1.5},
        {"val_accuracy": 0.8, "train_seconds": 200, "epoch": 2.0},
    ]
    assert time_to_target(evaluations, 0.75) == 100
    assert time_to_target(evaluations, 0.75, "epoch") == 1.0
    assert time_to_target(evaluations, 0.9) is None


def test_recovery_timeline_splits_detection_restart_and_recompute():
    result = recovery_timeline(CRASH_LOG.splitlines())
    assert result["crash_step"] == 160
    assert result["resume_step"] == 150
    assert result["lost_steps"] == 10
    assert result["resume_checkpoint"] == "step_00000150.pt"
    assert (result["detection_s"], result["restart_s"], result["recompute_s"]) == (1, 9, 20)
    assert result["recovery_s"] == 30


def test_recovery_timeline_handles_midnight():
    log = CRASH_LOG.replace("10:01:", "23:59:").replace("10:02:", "00:00:")
    assert recovery_timeline(log.splitlines())["recovery_s"] == 30


def test_recovery_timeline_rejects_a_run_without_crash():
    with pytest.raises(ValueError):
        recovery_timeline(CRASH_LOG.splitlines()[:2])


def fake_report(workers: int, train_seconds: float, reached_at: float) -> dict:
    epochs = [{"train_seconds": train_seconds / 2, "train_samples": 1600, "val_accuracy": 0.8}] * 2
    return {
        "total_seconds": train_seconds + 30,
        "attempts": [
            {
                "seconds": train_seconds + 30,
                "resources": {
                    "avg_cpu_percent_of_machine": 50.0,
                    "peak_cpu_percent_of_machine": 60.0,
                    "peak_rss_gb": 1.0 * workers,
                    "peak_worker_rss_gb": 1.0,
                    "min_system_available_gb": 4.0,
                },
            }
        ],
        "config": {"training": {"batch_size": 16 // workers}},
        "metrics": {
            "world_size": workers,
            "threads_per_worker": 4 // workers,
            "global_step": 200,
            "best_val_accuracy": 0.8,
            "wall_seconds_this_attempt": train_seconds + 20,
            "eval_seconds": 15.0,
            "checkpoint_seconds": [1.0, 1.0],
            "history": epochs,
            "evaluations": [
                {
                    "val_accuracy": 0.5,
                    "train_seconds": reached_at / 2,
                    "wall_seconds": 1,
                    "epoch": 0.5,
                },
                {"val_accuracy": 0.8, "train_seconds": reached_at, "wall_seconds": 2, "epoch": 1.0},
            ],
        },
    }


def test_scalability_rows_compare_every_run_with_one_worker():
    reports = {"a": fake_report(2, 300.0, 150.0), "b": fake_report(1, 240.0, 120.0)}
    rows = scalability_rows(reports, target=0.75)
    assert [r["workers"] for r in rows] == [1, 2]
    one, two = rows
    assert one["speedup"] == 1.0 and one["efficiency_percent"] == 100.0
    assert two["speedup"] == 0.8 and two["efficiency_percent"] == 40.0
    assert two["time_to_target_train_s"] == 150.0 and two["speedup_to_target"] == 0.8
    assert two["throughput_img_s"] == pytest.approx(3200 / 300, abs=0.01)
    assert one["compute_seconds"] == 240.0 + 20 - 15 - 2
    assert one["startup_shutdown_seconds"] == 10.0


def test_infra_timings_use_only_true_conditions():
    from scripts.infra_eval import seconds, true_since, ts

    workload = {
        "status": {
            "conditions": [
                {"type": "QuotaReserved", "status": "False",
                 "lastTransitionTime": "2026-12-27T05:20:55Z"},
                {"type": "Finished", "status": "True",
                 "lastTransitionTime": "2026-12-27T05:23:36Z"},
            ]
        }
    }  # fmt: skip
    assert true_since(workload, "QuotaReserved") is None  # an inadmissible job is never admitted
    assert true_since(workload, "Finished") == ts("2026-12-27T05:23:36Z")
    assert true_since(workload, "Admitted") is None
    # local submit time has microseconds, Kubernetes timestamps whole seconds
    assert seconds(ts("2026-12-27T05:20:54.9+00:00"), ts("2026-12-27T05:20:54Z")) == 0.0
    assert seconds(ts("2026-12-27T05:20:54Z"), ts("2026-12-27T05:23:37Z")) == 163.0
