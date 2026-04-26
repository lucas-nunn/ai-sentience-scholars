import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from real_data import load_isomura_csv


def test_load_isomura_epoch_csv_shapes():
    path = Path(__file__).parent.parent / "data" / "raw" / "x(t)_trn_1.csv"
    data = load_isomura_csv(path)
    assert data["u"].shape[1] == 2
    assert data["o"].shape[1] == 32
    assert data["x"].shape[1] == 64
    assert "trial" in data
    assert "epoch" in data
