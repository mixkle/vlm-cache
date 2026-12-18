import json
import subprocess

import pytest

from vlm_cache import gpu


def card(busy=False):
    return dict(
        index=2, uuid="GPU-test", free=23000, util=0, processes=[123] if busy else []
    )


def test_immediate_exit(monkeypatch):
    monkeypatch.setattr(gpu, "snapshot", lambda: [card(True)])
    assert gpu.launch(["unused"]) == 75


@pytest.mark.parametrize("child_rc", [0, 1, 75])
def test_wait_and_recheck(monkeypatch, tmp_path, child_rc):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gpu, "RUN", tmp_path)
    monkeypatch.setenv("STAGE", "smoke")
    # First occupied, then taken during recheck, finally available.
    states = iter([True, False, True, False, False])
    monkeypatch.setattr(gpu, "snapshot", lambda: [card(next(states))])
    delays = []
    monkeypatch.setattr(gpu.time, "sleep", delays.append)

    def child(cmd, env, pass_fds):
        assert cmd[1:] == ["run.py"]
        assert env["GPU_INDEX"] == "2" and env["CUDA_VISIBLE_DEVICES"] == "GPU-test"
        assert pass_fds
        return child_rc

    monkeypatch.setattr(subprocess, "call", child)
    assert gpu.launch(["run.py"], wait_seconds=5) == child_rc
    assert delays == [5, 5]
    assert json.loads((tmp_path / "watch_gpu.json").read_text())["stage"] == "smoke"
    assert (tmp_path / "smoke/gpu.json").exists()
