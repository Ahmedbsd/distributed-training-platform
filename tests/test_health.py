import pytest

from scripts.health_check import FAIL, run_checks
from src.config import load_config


def test_config_has_required_sections():
    config = load_config()
    for section in ("project", "paths", "data", "training", "distributed", "optimization"):
        assert section in config
    assert config["training"]["device"] == "cpu"
    assert config["distributed"]["backend"] == "gloo"


@pytest.mark.parametrize("name,status,detail", run_checks())
def test_health_check(name, status, detail):
    assert status != FAIL, f"{name}: {detail}"
