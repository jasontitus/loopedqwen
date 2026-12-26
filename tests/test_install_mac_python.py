"""`install_mac.sh --python` must not build its venv from a python3 without mlx wheels.

Runs the real script in a temporary HOME with stand-ins for uname, sysctl,
curl, uv and python3; nothing is downloaded or installed.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("looped_qwen38.py", "speculative.py", "scripts/run_mlx.py", "scripts/export_mlx_serve_pack.py")

PYTHON = """#!/bin/bash
# Stand-in for Python {version} on {arch}.
case "$1" in
  -c) exec {real} -c "import sys, platform; sys.version_info = {vinfo}; platform.machine = lambda: '{arch}'
$2" ;;
  -m) echo "venv from python {version} {arch}" >> "$LOG"
      mkdir -p "$3/bin"; cp "$0" "$3/bin/python"
      printf '#!/bin/bash\\necho "pip $*" >> "$LOG"\\n' > "$3/bin/pip"; chmod +x "$3/bin/pip" ;;
  *) exec {real} "$@" ;;
esac
"""

UV = """#!/bin/bash
echo "uv $1 $2" >> "$LOG"
if [ "$1" = venv ]; then mkdir -p "$4/bin"; cp "$STANDINS/python3.12" "$4/bin/python"; fi
"""


def _exe(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


def _python(path: Path, version: str, arch: str = "arm64") -> None:
    vinfo = tuple(int(x) for x in version.split("."))
    _exe(path, PYTHON.format(version=version, arch=arch, vinfo=vinfo, real=sys.executable))


class Mac:
    def __init__(self, root: Path):
        self.root, self.home, self.bin = root, root / "home", root / "bin"
        self.venv = self.home / ".looped-qwen" / "mlx-venv"
        self.uv = self.home / ".local" / "bin" / "uv"
        self.log = root / "log"
        self.home.mkdir()
        src = root / "src"
        for f in SOURCES:
            (src / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / f, src / f)
        # The fixed Homebrew and /usr/local paths must not find a Python of this machine.
        text = (ROOT / "install_mac.sh").read_text()
        for p in ("/opt/homebrew/bin/python3", "/usr/local/bin/python3"):
            assert p in text
            text = text.replace(p, str(root) + p)
        self.script = src / "install_mac.sh"
        self.script.write_text(text)
        standins = root / "standins"
        _python(standins / "python3.12", "3.12.1")
        _exe(standins / "uv", UV)
        _exe(self.bin / "uname", '#!/bin/bash\n[ "$1" = -m ] && echo arm64 || echo Darwin\n')
        _exe(self.bin / "sysctl", "#!/bin/bash\necho 68719476736\n")
        _exe(self.bin / "xcode-select", "#!/bin/bash\nexit 0\n")
        _exe(
            self.bin / "curl",
            '#!/bin/bash\necho "curl $*" >> "$LOG"\n'
            'echo "mkdir -p $HOME/.local/bin; cp $STANDINS/uv $HOME/.local/bin/uv"\n',
        )
        self.env = {
            "PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(self.home),
            "LOG": str(self.log), "STANDINS": str(standins),
        }

    def install(self, *args: str) -> list[str]:
        self.log.write_text("")
        proc = subprocess.run(
            ["bash", str(self.script), "--python", "--skip-models", *args],
            env=self.env, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert os.access(self.home / ".local/bin/looped-qwen-mlx", os.X_OK)
        return self.log.read_text().splitlines()


@pytest.fixture
def mac(tmp_path):
    return Mac(tmp_path)


@pytest.mark.parametrize("version,arch", [("3.9.6", "arm64"), ("3.12.1", "x86_64")])
def test_unsupported_python3_brings_uv(mac, version, arch):
    _python(mac.bin / "python3", version, arch)
    log = mac.install()
    assert any("astral.sh/uv" in line for line in log)
    assert "uv venv --python" in log and "uv pip install" in log
    assert not any(line.startswith("venv from") for line in log)


def test_supported_python3_is_used(mac):
    _python(mac.bin / "python3", "3.10.4")
    log = mac.install()
    assert log[0] == "venv from python 3.10.4 arm64"
    assert not any("curl" in line for line in log)


def test_supported_python3_behind_an_old_one_is_found(mac):
    _python(Path(f"{mac.root}/usr/local/bin/python3"), "3.12.1", "x86_64")
    _python(mac.bin / "python3", "3.11.9")
    assert mac.install()[0] == "venv from python 3.11.9 arm64"


def test_unsupported_venv_is_moved_away_and_a_good_one_kept(mac):
    _python(mac.venv / "bin" / "python", "3.9.6")
    (mac.venv / "old").write_text("")
    _python(mac.bin / "python3", "3.12.1")
    assert mac.install()[0] == "venv from python 3.12.1 arm64"
    assert not (mac.venv / "old").exists()
    # It is moved away, not deleted: someone can have added packages to it.
    assert len(list(mac.venv.parent.glob("mlx-venv.old-*/old"))) == 1

    (mac.venv / "kept").write_text("")
    assert not any(line.startswith("venv from") for line in mac.install())
    assert (mac.venv / "kept").exists()


def test_second_run_finds_uv_that_is_not_on_path(mac):
    # A venv made by uv has no pip, so the second run needs uv again.
    _python(mac.bin / "python3", "3.9.6")
    mac.install()
    assert mac.uv.exists()
    assert mac.install() == ["uv pip install"]


@pytest.mark.parametrize("install, launch, expected", [
    ([], [], ["3", "0.15"]),
    ([], ["--passes", "2"], ["2", "0.0"]),
    ([], ["--prompt", "a b", "--passes=2"], ["2", "0.0"]),
    ([], ["--passes", "2", "--omega", "0.2"], ["2", "0.2"]),
    (["--passes", "2"], ["--passes", "3"], ["3", "0.15"]),
    (["--omega", "0.25"], ["--passes", "2"], ["2", "0.25"]),
])
def test_python_launcher_takes_the_loopcd_weight_from_the_passes(mac, install, launch, expected):
    _python(mac.bin / "python3", "3.12.1")
    mac.install(*install)
    installed = mac.home / ".looped-qwen/src/scripts/run_mlx.py"
    assert installed.is_file()  # replaced below: the real one would load a model
    installed.write_text(
        "import argparse\np = argparse.ArgumentParser()\np.add_argument('--passes')\np.add_argument('--omega')\n"
        "a, _ = p.parse_known_args()\nprint(a.passes, a.omega)\n")
    done = subprocess.run(["bash", str(mac.home / ".local/bin/looped-qwen-mlx"), *launch], env=mac.env,
                          capture_output=True, text=True)
    assert done.stdout.split() == expected, done.stderr


@pytest.mark.parametrize("install, launch, env, expected", [
    ([], [], {}, "- -"),  # the pack says it
    ([], ["--passes", "2"], {}, "2 0.0"),
    ([], ["chat", "--passes", "2"], {}, "2 0.0"),
    ([], ["--passes", "2", "--omega", "0.2"], {}, "2 0.2"),
    (["--passes", "2"], ["--passes", "3"], {}, "3 0.15"),
    (["--omega", "0.25"], ["--passes", "2"], {}, "2 -"),  # the pack holds the weight that was asked for
    ([], [], {"LOOPED_QWEN38_NUM_PASSES": "2"}, "2 0.0"),
    ([], [], {"LOOPED_QWEN_NUM_PASSES": "2"}, "2 0.0"),  # the plugin reads this name too
    ([], ["--passes", "3"], {"LOOPED_QWEN_NUM_PASSES": "2"}, "3 0.15"),
    ([], ["--passes", "2"], {"LOOPED_QWEN_CD_OMEGA": "0.2"}, "2 -"),  # left to the plugin, which reads it
])
def test_serve_launcher_takes_the_loopcd_weight_from_the_passes(mac, install, launch, env, expected):
    _python(mac.bin / "python3", "3.12.1")
    _exe(mac.bin / "xattr", "#!/bin/bash\n")
    _exe(mac.bin / "mlx-serve", """#!/bin/bash
[ "$1" != plugin ] || { echo "plugin install"; exit 0; }
echo "${LOOPED_QWEN38_NUM_PASSES:--} ${LOOPED_QWEN38_CD_OMEGA:--}"
""")
    (mac.root / "src/liblooped_qwen38.dylib").write_text("")
    mac.log.write_text("")
    done = subprocess.run(["bash", str(mac.script), "--skip-models", "--no-browser", *install], env=mac.env,
                          capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert done.returncode == 0, done.stdout + done.stderr
    done = subprocess.run(["bash", str(mac.home / ".local/bin/looped-qwen"), *launch], env={**mac.env, **env},
                          capture_output=True, text=True)
    assert done.stdout.strip().splitlines()[-1] == expected, done.stderr
