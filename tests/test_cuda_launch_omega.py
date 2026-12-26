"""LoopCD's weight follows the passes of the launch, as documented: 0.15 for T >= 3, 0.0 below.

Runs the real installer, and the entrypoint text of the Dockerfile, with a stand-in for Python.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PYTHON = '#!/bin/bash\ncase "$*" in *api_server*) echo "T=$VLLM_LOOPED_NUM_PASSES omega=$VLLM_LOOPED_CD_OMEGA" ;; esac\n'


@pytest.fixture
def box(tmp_path):
    (tmp_path / "bin").mkdir()
    for name in ("python3", "python"):
        (tmp_path / "bin" / name).write_text(PYTHON)
        (tmp_path / "bin" / name).chmod(0o755)

    def run(*cmd, **env):
        env = {"PATH": f"{tmp_path}/bin:/usr/bin:/bin", "HOME": str(tmp_path), **env}
        done = subprocess.run(["bash", *map(str, cmd)], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout.strip().splitlines()[-1]

    run.path = tmp_path
    return run


@pytest.mark.parametrize("install, launch, env, expected", [
    ([], [], {}, "T=3 omega=0.15"),
    ([], ["--passes", "2"], {}, "T=2 omega=0.0"),
    ([], [], {"VLLM_LOOPED_NUM_PASSES": "2"}, "T=2 omega=0.0"),
    ([], ["--passes=2", "--omega", "0.2"], {}, "T=2 omega=0.2"),
    (["--passes", "2"], [], {}, "T=2 omega=0.0"),
    (["--passes", "2"], ["--passes", "3"], {}, "T=3 omega=0.15"),
    (["--omega", "0.25"], ["--passes", "2"], {}, "T=2 omega=0.25"),
    (["--omega", "0.25"], [], {"VLLM_LOOPED_CD_OMEGA": "0"}, "T=3 omega=0"),
])
def test_launcher(box, install, launch, env, expected):
    box(ROOT / "install_cuda.sh", "--no-start", "--skip-models", "--fp8", *install)
    assert box(box.path / ".local/bin/looped-qwen-cuda", *launch, **env) == expected


@pytest.mark.parametrize("env, expected", [
    ({}, "T=3 omega=0.15"),
    ({"VLLM_LOOPED_NUM_PASSES": "2"}, "T=2 omega=0.0"),
    ({"VLLM_LOOPED_NUM_PASSES": "2", "VLLM_LOOPED_CD_OMEGA": "0.2"}, "T=2 omega=0.2"),
])
def test_docker_entrypoint(box, env, expected):
    text = (ROOT / "docker/vllm_looped/Dockerfile").read_text()
    image = dict(re.findall(r"\b(VLLM_LOOPED_\w+)=(\S+)", text.partition("RUN ")[0]))
    printf = re.search(r"printf '#!.*?(?= > /entrypoint_looped\.sh)", text)[0]
    entry = box.path / "entrypoint.sh"
    script = subprocess.run(["bash", "-c", printf], capture_output=True, text=True, check=True).stdout
    entry.write_text(script.replace("/var/run/sshd /root/.ssh /workspace", str(box.path / "w")).replace("chmod 700 /root/.ssh", ""))
    assert box(entry, **{**image, **env}) == expected
