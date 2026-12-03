# sandbox.py - isolated Docker code execution for untrusted Python code.
import json
import subprocess
from pathlib import Path

SANDBOX_DIR = Path("sandbox_work").resolve()
SANDBOX_IMAGE = "python:3.12-slim"
MAX_OUTPUT_CHARS = 4000


def run_python_sandbox(code: str, timeout: int = 15) -> str:
    """Execute Python code in a no-network container mounted only to ./sandbox_work."""
    SANDBOX_DIR.mkdir(exist_ok=True)
    timeout = max(1, min(int(timeout), 30))

    cmd = [
        "docker", "run", "--rm",
        "--network", "none",
        "--read-only",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
        "--memory", "256m",
        "--cpus", "0.5",
        "--pids-limit", "64",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "-v", f"{SANDBOX_DIR}:/workspace:rw",
        "-w", "/workspace",
        SANDBOX_IMAGE,
        "python", "-I", "-c", code,
    ]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError:
        return json.dumps({
            "ok": False,
            "error_type": "sandbox",
            "message": "Docker is not installed or not on PATH. Start Docker Desktop first.",
        })
    except subprocess.TimeoutExpired:
        return json.dumps({
            "ok": False,
            "error_type": "timeout",
            "message": f"Sandbox execution timed out after {timeout}s.",
        })

    return json.dumps({
        "ok": proc.returncode == 0,
        "exit_code": proc.returncode,
        "stdout": proc.stdout[:MAX_OUTPUT_CHARS],
        "stderr": proc.stderr[:MAX_OUTPUT_CHARS],
        "workspace": "/workspace",
    }, ensure_ascii=False)