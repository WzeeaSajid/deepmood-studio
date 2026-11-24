from argparse import Namespace

import pytest

import run_full_pipeline as pipeline


@pytest.mark.parametrize("retrain", [False, True])
def test_existing_checkpoint_without_history(tmp_path, monkeypatch, retrain):
    monkeypatch.setattr(pipeline, "__file__", str(tmp_path / "run_full_pipeline.py"))
    data = tmp_path / "data" / "imagenette_500"
    data.mkdir(parents=True)
    (data / "dataset_manifest.json").write_text('{"images_total": 500}')
    checkpoint = tmp_path / "checkpoints" / "deepmood_color_500.pt"
    checkpoint.parent.mkdir()
    checkpoint.touch()
    commands = []

    def record(command, **kwargs):
        commands.append(command[1])
        if command[1] == "train.py":
            checkpoint.with_suffix(".history.csv").touch()

    monkeypatch.setattr(pipeline.subprocess, "run", record)
    args = Namespace(count=500, train=retrain, epochs=1, size=96, batch_size=16, threads=2)
    pipeline.run(args)
    assert ("train.py" in commands) == retrain
    assert ("plot_training.py" in commands) == retrain
    assert "evaluate.py" in commands and "generate_results.py" in commands
