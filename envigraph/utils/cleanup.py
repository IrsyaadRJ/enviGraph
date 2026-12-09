"""
GPU Cleanup and Cross-Platform Java Gateway Lifecycle Utilities.

Provides signal handlers to release GPU memory on interruption and cross-platform
start/stop helpers for the optional Py4J enviRule Java gateway using socket
readiness polling and psutil process management.
"""
from __future__ import annotations

import atexit
import gc
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

DEFAULT_ENVIRULE_JAR_NAME = "envirule-2.6.0-jar-with-dependencies.jar"
DEFAULT_JAVA_GATEWAY_HOST = "127.0.0.1"
DEFAULT_JAVA_GATEWAY_PORT = 25333


def default_envirule_jar_path() -> Path:
    """Return the default location of the optional enviRule fat-JAR."""
    return Path(__file__).resolve().parents[1] / "java" / DEFAULT_ENVIRULE_JAR_NAME


def cleanup_gpu_memory() -> None:
    """Clean up GPU memory and force garbage collection."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception as exc:
        print(f"Warning: Error during GPU cleanup: {exc}")

    gc.collect()


def cleanup_handler(signum, frame) -> None:
    """Signal handler for SIGINT, SIGTERM, and SIGTSTP."""
    signal_names = {
        signal.SIGINT: "SIGINT (Ctrl+C)",
        signal.SIGTERM: "SIGTERM",
    }
    if hasattr(signal, "SIGTSTP"):
        signal_names[signal.SIGTSTP] = "SIGTSTP (Ctrl+Z)"

    signal_name = signal_names.get(signum, f"Signal {signum}")
    print(f"\n[cleanup] {signal_name} received, cleaning up GPU memory...")

    cleanup_gpu_memory()

    try:
        import torch.multiprocessing as mp

        for proc in mp.active_children():
            proc.terminate()
            proc.join(timeout=1)
    except Exception:
        pass

    print("[cleanup] Cleanup complete. Exiting.")
    sys.exit(0)


def setup_cleanup_handlers() -> None:
    """Register signal and exit handlers for graceful GPU cleanup."""
    signal.signal(signal.SIGINT, cleanup_handler)
    signal.signal(signal.SIGTERM, cleanup_handler)
    if hasattr(signal, "SIGTSTP"):
        signal.signal(signal.SIGTSTP, cleanup_handler)
    atexit.register(cleanup_gpu_memory)
    print("[cleanup] GPU cleanup handlers registered.")


def _terminate_psutil_tree(pid: int, timeout: float = 5.0) -> bool:
    """Terminate a process and any child processes using psutil when available."""
    try:
        import psutil
    except ImportError:
        return False

    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return True

    targets = parent.children(recursive=True) + [parent]
    for proc in targets:
        try:
            proc.terminate()
        except psutil.NoSuchProcess:
            pass

    _gone, alive = psutil.wait_procs(targets, timeout=timeout)
    for proc in alive:
        try:
            proc.kill()
        except psutil.NoSuchProcess:
            pass
    if alive:
        psutil.wait_procs(alive, timeout=2.0)
    return True


def stop_lingering_java_gateways(jar_name: str = DEFAULT_ENVIRULE_JAR_NAME, timeout: float = 5.0) -> list[int]:
    """Terminate any lingering enviRule Java gateway processes cross-platform via psutil."""
    try:
        import psutil
    except ImportError:
        return []

    stopped: list[int] = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmdline = proc.info.get("cmdline") or []
            if any(jar_name in arg for arg in cmdline):
                pid = proc.info["pid"]
                print(f"[java] Found lingering enviRule gateway process (PID {pid}); terminating...", flush=True)
                _terminate_psutil_tree(pid, timeout=timeout)
                stopped.append(pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return stopped


def start_java_gateway(
    jar_path: str | Path | None = None,
    timeout: float = 20.0,
    host: str = DEFAULT_JAVA_GATEWAY_HOST,
    port: int = DEFAULT_JAVA_GATEWAY_PORT,
    poll_interval: float = 0.2,
) -> subprocess.Popen:
    """Start the Py4J enviRule Java gateway and wait until its socket accepts connections."""
    resolved = Path(jar_path) if jar_path else default_envirule_jar_path()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"enviRule JAR not found at {resolved}. "
            "Fetch it with `python scripts/fetch_envirule_jar.py` (Java 22+ required), "
            "or run with `--preprocessor rdkit`."
        )

    stop_lingering_java_gateways(resolved.name)

    proc = subprocess.Popen(["java", "-jar", str(resolved)])
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        exit_code = proc.poll()
        if exit_code is not None:
            raise RuntimeError(
                f"enviRule Java gateway exited unexpectedly with status {exit_code}. "
                "Verify that Java 22+ is installed (`java -version`)."
            )
        try:
            with socket.create_connection((host, port), timeout=0.5):
                print(f"[java] enviRule Py4J gateway ready on {host}:{port} (PID {proc.pid})", flush=True)
                return proc
        except OSError:
            time.sleep(poll_interval)

    stop_java_gateway(proc)
    raise TimeoutError(
        f"Timed out after {timeout:.1f}s waiting for enviRule Py4J gateway on {host}:{port}."
    )


def stop_java_gateway(proc: subprocess.Popen | None, timeout: float = 5.0) -> None:
    """Stop a running Java gateway Popen handle cleanly across Windows, Linux, and macOS."""
    if proc is None:
        return
    if proc.poll() is not None:
        return
    if not _terminate_psutil_tree(proc.pid, timeout=timeout):
        try:
            proc.terminate()
            proc.wait(timeout=timeout)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass
