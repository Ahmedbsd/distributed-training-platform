import json

import pytest
import torch

from src.config import resolve_path
from src.distributed.checks import check_gradient_sync, check_rank_agreement
from src.distributed.env import find_free_port, resolve_threads
from src.distributed.fsdp_experiment import fsdp_support, run_experiment
from src.distributed.launcher import pick_port
from src.distributed.sampler import EvalShardSampler, ResumableDistributedSampler
from src.models.resnet import FOOD101_NUM_CLASSES, build_resnet50, count_parameters
from src.training import train
from src.training.checkpoint import (
    list_checkpoints,
    load_latest_valid,
    save_checkpoint,
)
from src.training.config import load_run_config

SHARDS = resolve_path("data/shards/food101/metadata.json")


def _state(step: int) -> dict:
    return {
        "model": {"w": torch.full((2,), float(step))},
        "optimizer": {},
        "epoch": 0,
        "step_in_epoch": step,
        "global_step": step,
    }


def test_resnet50_head_matches_food101_classes():
    model = build_resnet50(FOOD101_NUM_CLASSES, pretrained=False)
    model.eval()
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, 101)
    frozen = build_resnet50(10, pretrained=False, freeze_backbone=True)
    total, trainable = count_parameters(frozen)
    assert trainable == 2048 * 10 + 10 < total


def test_checkpoint_retention_and_corruption_fallback(tmp_path):
    for step in (2, 4, 6, 8):
        save_checkpoint(_state(step), tmp_path, keep_last=3)
    assert [p.name for p in list_checkpoints(tmp_path)] == [
        "step_00000004.pt",
        "step_00000006.pt",
        "step_00000008.pt",
    ]
    assert not list(tmp_path.glob("*.tmp"))

    newest = list_checkpoints(tmp_path)[-1]
    newest.write_bytes(newest.read_bytes()[:100])
    path, state = load_latest_valid(tmp_path)
    assert path.name == "step_00000006.pt" and state["global_step"] == 6


def test_resumable_sampler_skips_exactly_the_seen_samples():
    data = list(range(50))
    full = ResumableDistributedSampler(data, num_replicas=2, rank=1, seed=5)
    full.set_epoch(3)
    order = list(full)
    resumed = ResumableDistributedSampler(data, num_replicas=2, rank=1, seed=5)
    resumed.set_epoch(3)
    resumed.set_start_index(10)
    assert list(resumed) == order[10:] and len(resumed) == len(order) - 10

    ranks = [set(ResumableDistributedSampler(data, num_replicas=2, rank=r, seed=5)) for r in (0, 1)]
    assert not ranks[0] & ranks[1] and ranks[0] | ranks[1] == set(data)


def test_eval_sampler_counts_each_sample_once():
    parts = [list(EvalShardSampler(11, r, 4)) for r in range(4)]
    assert sorted(i for part in parts for i in part) == list(range(11))


def test_config_overrides_and_resources():
    cfg = load_run_config(
        overrides=[
            "training.batch_size=4",
            "distributed.world_size=2",
            "fault_injection.enabled=true",
        ]
    )
    assert cfg.training.batch_size == 4 and cfg.distributed.world_size == 2
    assert cfg.fault_injection.enabled is True
    with pytest.raises(KeyError):
        load_run_config(overrides=["training.unknown=1"])
    assert resolve_threads("auto", 4) >= 1 and resolve_threads(3, 4) == 3


def test_ports_are_free_and_conflicts_detected():
    assert pick_port("127.0.0.1", 0) > 0
    import socket

    with socket.socket() as busy:
        busy.bind(("127.0.0.1", find_free_port()))
        busy.listen()
        with pytest.raises(RuntimeError, match="in use"):
            pick_port("127.0.0.1", busy.getsockname()[1])


@pytest.mark.parametrize("world_size", [2, 4])
def test_ddp_gradients_match_single_process(world_size, tmp_path):
    result = check_gradient_sync(world_size, tmp_path)
    assert result["max_diff_between_ranks"] == 0.0
    assert result["max_diff_vs_reference"] < 1e-6


@pytest.mark.skipif(not fsdp_support()["supported"], reason="FSDP2 not available")
def test_fsdp_compat_two_ranks():
    report = run_experiment("compat", world_size=2, steps=3)
    assert report["status"] == "completed"
    for rank in report["ranks"]:
        assert rank["matches_reference"]
        assert rank["local_param_bytes"] * 2 == rank["full_param_bytes"]
        assert rank["dcp_checkpoint"] == "ok"


@pytest.mark.skipif(not SHARDS.exists(), reason="run `dvc repro` first")
def test_failure_recovery_end_to_end(tmp_path):
    args = [
        "--run-name",
        "pytest-recovery",
        "--world-size",
        "2",
        "--epochs",
        "1",
        "--batch-size",
        "2",
        "--max-restarts",
        "1",
        "--fresh",
        "--set",
        f"checkpoint.dir={tmp_path.as_posix()}",
        f"reports_dir={tmp_path.as_posix()}",
        "model.pretrained=false",
        "training.input_size=32",
        "training.max_steps_per_epoch=4",
        "checkpoint.every_steps=2",
        "fault_injection.enabled=true",
        "fault_injection.rank=1",
        "fault_injection.step=3",
        f"tracking.tracking_uri=sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        f"tracking.local_artifact_dir={(tmp_path / 'artifacts').as_posix()}",
        "tracking.log_model=false",
    ]
    assert train.main(args) == 0
    report = json.loads((tmp_path / "pytest-recovery.json").read_text())
    assert [a["status"] for a in report["attempts"]] == ["failed", "completed"]
    assert report["metrics"]["resumed_from"]["global_step"] == 2
    assert report["metrics"]["global_step"] == 4
    assert all(c["max_divergence"] == 0.0 for c in report["metrics"]["sync_checks"])

    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    experiment = client.get_experiment_by_name("distributed-training-platform")
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1, "the restarted attempt must continue the same MLflow run"
    run = runs[0]
    assert run.info.status == "FINISHED"
    assert run.data.metrics["restarts"] == 1
    assert run.info.run_id == report["metrics"]["mlflow_run_id"]


def test_set_overrides_accumulate_across_flags():
    repeated = train.parse_args(["--set", "training.epochs=1", "--set", "training.lr=0.5"])
    listed = train.parse_args(["--set", "training.epochs=1", "training.lr=0.5"])
    assert repeated.set == listed.set == ["training.epochs=1", "training.lr=0.5"]
    cfg = train.build_config(
        train.parse_args(["--set", "training.epochs=1", "--set", "training.seed=3"])
    )
    assert (cfg.training.epochs, cfg.training.seed) == (1, 3)


def test_ranks_detect_different_resume_checkpoints(tmp_path):
    # The trainer compares the checkpoint step each rank resumed from before training.
    assert check_rank_agreement([6, 6], tmp_path) == [True, True]
    assert check_rank_agreement([6, 4], tmp_path) == [False, False]
