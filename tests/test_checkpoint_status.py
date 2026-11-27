from pathlib import Path
from app import checkpoint_path


def test_active_checkpoint_name():
    assert checkpoint_path().name == "deepmood_color_500.pt"
