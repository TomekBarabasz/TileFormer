import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def pytest_addoption(parser):
    parser.addoption("--backend", default=os.environ.get("TILEFORMER_BACKEND", "torch"),
                     help="backend operacji: torch albo cutile")


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    """Katalog modelu do testów: TILEFORMER_MODEL_DIR albo losowy mini-model."""
    env = os.environ.get("TILEFORMER_MODEL_DIR")
    if env:
        return env
    from make_tiny import make_tiny
    return str(make_tiny(tmp_path_factory.mktemp("tiny-qwen3")))


@pytest.fixture(scope="session")
def backend_name(request):
    return request.config.getoption("--backend")
