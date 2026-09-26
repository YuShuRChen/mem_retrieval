import json
import subprocess

from deploy.nautilus.ingestion import checkpoint_watchdog as worker


def test_process_birth_is_stable_for_this_process():
    import os
    import sys
    import pytest

    if sys.platform != "linux":
        pytest.skip("watchdog targets Linux Kubernetes pods")
    assert worker.process_birth(os.getpid()) is not None
    assert worker.process_birth(999999999) is None


def test_stop_checkpoint_targets_only_checkpoint_group(monkeypatch):
    signals = []

    class Process:
        pid = 123

        def poll(self):
            return None

        def wait(self, *, timeout):
            if len(signals) == 1:
                raise subprocess.TimeoutExpired("checkpoint", timeout)
            return -9

    monkeypatch.setattr(worker.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    worker.stop_checkpoint(Process())
    assert signals == [(123, worker.signal.SIGTERM), (123, worker.signal.SIGKILL)]


def test_worker_uploads_then_exits_on_supervisor_pid_reuse(tmp_path, monkeypatch):
    status = tmp_path / "status.json"
    births = iter(["original", "original", "replacement", "replacement"])
    monkeypatch.setattr(worker, "process_birth", lambda pid: next(births))
    monkeypatch.setattr(worker.signal, "signal", lambda *a: None)
    monkeypatch.setattr(worker.time, "sleep", lambda *a: None)
    monkeypatch.setattr(worker.os.sys, "argv", ["watchdog", "--supervisor-pid", "123", "--status-path", str(status)])
    launched = []

    class Process:
        pid = 456
        returncode = 0

        def poll(self):
            return 0

    monkeypatch.setattr(worker.subprocess, "Popen", lambda command, **kw: launched.append((command, kw)) or Process())
    assert worker.main() == 0
    state = json.loads(status.read_text())
    assert state["status"] == "stopped"
    assert state["last_success_at"] is not None
    assert len(launched) == 1
    assert launched[0][1]["start_new_session"] is True
