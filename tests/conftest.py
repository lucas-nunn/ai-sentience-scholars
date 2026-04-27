from pathlib import Path

import pytest

DEFAULT_CULTURE_CSV = (
    Path(__file__).parent.parent / "data" / "raw" / "x(t)_trn_7.csv"
)


def pytest_addoption(parser):
    parser.addoption(
        "--culture-csv",
        action="store",
        default=str(DEFAULT_CULTURE_CSV),
        help="Path to the culture CSV used by data-loading tests.",
    )


@pytest.fixture
def culture_csv(request) -> Path:
    return Path(request.config.getoption("--culture-csv"))
