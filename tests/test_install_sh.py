"""Installer argument and command selection tests.

The installer is Bash by design, so these run in Linux CI and skip on Windows
where the POSIX installer is not supported.  A fake ``python`` records commands
instead of creating environments or contacting package indexes.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _find_bash() -> str | None:
    candidate = shutil.which("bash")
    if candidate is None:
        return None
    try:
        result = subprocess.run(
            [candidate, "--version"], capture_output=True, text=True, timeout=5, check=False
        )
    except OSError:
        return None
    return candidate if result.returncode == 0 else None


BASH = _find_bash()

pytestmark = pytest.mark.skipif(BASH is None, reason="install.sh requires Bash")


def _fake_python(tmp_path: Path) -> tuple[dict[str, str], Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "install.log"
    python = bin_dir / "python"
    python.write_text(
        "#!/usr/bin/env bash\n"
        'printf "%s\\n" "$*" >> "$INSTALL_LOG"\n'
        'if [ "${1:-}" = "-c" ] && [[ "${2:-}" == *"sys.version_info"* ]]; then\n'
        '  printf "3.12.13"\n'
        "fi\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    uv = bin_dir / "uv"
    uv.write_text(
        '#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$INSTALL_LOG"\n',
        encoding="utf-8",
    )
    uv.chmod(0o755)
    env = dict(os.environ)
    env["PATH"] = str(bin_dir) + os.pathsep + env["PATH"]
    env["INSTALL_LOG"] = str(log)
    return env, log


def _run(tmp_path: Path, *args: str) -> tuple[subprocess.CompletedProcess[str], str]:
    env, log = _fake_python(tmp_path)
    result = subprocess.run(
        [BASH, "install.sh", "--no-venv", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result, log.read_text(encoding="utf-8") if log.exists() else ""


def test_bare_cpu_install_remains_the_dev_install(tmp_path):
    result, log = _run(tmp_path, "--cpu")

    assert result.returncode == 0, result.stderr
    assert "install -e .[dev] --constraint constraints.txt" in log
    assert "torch==2.11.0" not in log


def test_cpu_hf_extra_installs_cpu_torch_then_the_hf_extra(tmp_path):
    result, log = _run(tmp_path, "--cpu", "--extras", "mt-hf-infer")

    assert result.returncode == 0, result.stderr
    assert "install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu" in log
    assert "install -e .[mt-hf-infer,dev] --constraint constraints.txt" in log


@pytest.mark.parametrize(
    "extra", ["all-mt", "mt-infer", "mt-serve", "mt-hf-infer,dev", "all,mt-hf-infer"]
)
def test_cpu_rejects_vllm_extras_before_running_commands(tmp_path, extra):
    result, log = _run(tmp_path, "--cpu", "--extras", extra)

    assert result.returncode == 2
    assert "--extras mt-hf-infer" in result.stderr
    assert not log


def test_gpu_extra_install_still_selects_the_requested_extra(tmp_path):
    result, log = _run(tmp_path, "--extras", "all-mt", "--no-flash-attn")

    assert result.returncode == 0, result.stderr
    assert "install vllm==0.26.0" in log
    assert "install -e .[all-mt,dev] --constraint constraints.txt" in log
