import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cbselect import universe


@pytest.fixture(scope="session")
def market():
    return universe.make_market(n_secondary=40, n_scen=4000, seed=11)
