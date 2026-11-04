from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = REPOSITORY_ROOT / "deploy" / "ingestion" / "launch.sh"
DEFAULT_CONFIG = REPOSITORY_ROOT / "deploy" / "ingestion" / "run-config.yaml"


def test_portable_launcher_validates_shared_config_without_setup(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            "bash",
            str(LAUNCHER),
            "--config",
            str(DEFAULT_CONFIG),
            "--env-file",
            str(tmp_path / "empty.env"),
            "--validate-only",
        ],
        cwd=REPOSITORY_ROOT,
        env={**os.environ, "PYTHON": sys.executable},
        text=True,
        capture_output=True,
    )

    assert result.returncode == 1
    assert "Environment file does not exist" in result.stdout


def test_portable_launcher_validate_only_has_no_setup_side_effects(
    tmp_path: Path,
) -> None:
    environment_file = tmp_path / "empty.env"
    environment_file.write_text("# deliberately empty\n", encoding="utf-8")

    result = subprocess.run(
        [
            "bash",
            str(LAUNCHER),
            "--config",
            str(DEFAULT_CONFIG),
            "--env-file",
            str(environment_file),
            "--validate-only",
        ],
        cwd=REPOSITORY_ROOT,
        env={**os.environ, "PYTHON": sys.executable},
        text=True,
        capture_output=True,
        check=True,
    )

    assert "Validated 3 task(s)." in result.stdout
    assert "Installing" not in result.stdout
    assert "Preparing" not in result.stdout


def test_deployment_surface_has_one_sanitized_kubernetes_example() -> None:
    deployment_root = REPOSITORY_ROOT / "deploy" / "ingestion"
    example = deployment_root / "kubernetes-job.example.yaml"

    assert example.is_file()
    assert not list(deployment_root.glob("**/deployment*.yaml"))
    assert not list(deployment_root.glob("**/pvc*.yaml"))
