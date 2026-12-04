"""qwen-hermes-lora: keeps the Hermes LoRA endpoint available with zero idle VRAM.

Lazy-start + auto-stop lifecycle (no merged model, no windows, no scripts):
- The server (base Qwen3.8-27B GGUF + hermes LoRA adapter, hidden process)
  starts on the FIRST API request for model qwen3.8-hermes / host 127.0.0.1:18435
  (pre_api_request hook blocks up to ~28s while the model loads, ~20s typical).
- After IDLE_TIMEOUT (15 min) without a request for the endpoint, the watchdog
  stops the server, releasing its VRAM.
- A crash while active (recent request) is auto-respawned.
- `/lora` in chat: status. `/lora start`: spawn now AND pin (no auto-stop).
  `/lora stop`: stop and disable auto-start.
- Orphan servers from a previous gateway (or older plugin versions) are
  adopted via the port and reclaimed via netstat+taskkill when idle.
"""

import os
import socket
import subprocess
import threading
import time
from pathlib import Path

HOST = "127.0.0.1"
PORT = 18435
WATCHDOG_INTERVAL = 15.0   # seconds between ticks
MIN_RESPAWN_SECONDS = 30.0 # min gap between spawn attempts (anti-crash-loop)
LOAD_GRACE_SECONDS = 180.0 # a live proc may take this long before the port opens
IDLE_TIMEOUT = 900.0       # 15 min without requests -> stop and release VRAM
HOOK_WAIT_SECONDS = 28.0   # bounded wait inside pre_api_request (timeout budget is 30s)

BASE_NAME = "Qwen3.8-27B-UD-Q4_K_M.gguf"
ADAPTER_NAME = "Qwen3.8-27B-hermes-lora-F16.gguf"

_state = {
    "proc": None,          # Popen of a server WE spawned this gateway lifetime
    "logf": None,
    "last_spawn": 0.0,
    "up_since": None,
    "last_activity": 0.0,  # last request for this endpoint
    "stop_requested": False,
    "pinned": False,       # /lora start: suppress auto-stop
    "last_error": None,
}
_lock = threading.Lock()
_thread = None


def _home() -> Path:
    try:
        from hermes_constants import get_hermes_home
        return Path(get_hermes_home())
    except Exception:
        return Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))


def _find_server_exe():
    tools = _home() / "tools"
    try:
        cands = sorted(tools.glob("llamacpp-cuda-*-win32-x64/llama-server.exe"))
    except Exception:
        return None
    return cands[-1] if cands else None


def _port_open() -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            return s.connect_ex((HOST, PORT)) == 0
    except OSError:
        return False


def _ready() -> bool:
    """True when the endpoint is actually serving (model loaded).

    llama-server (build 12144) opens the HTTP port BEFORE the model finishes
    loading; /v1/models answers 503 until the load completes.
    """
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://{HOST}:{PORT}/v1/models", timeout=2) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def _spawn() -> bool:
    exe = _find_server_exe()
    base = _home() / "models" / BASE_NAME
    adapter = _home() / "models" / "adapters" / ADAPTER_NAME
    if not exe:
        _state["last_error"] = "llama-server.exe not found under tools/"
        return False
    if not (base.exists() and adapter.exists()):
        _state["last_error"] = f"missing model/adapter ({base.name}, {adapter.name})"
        return False
    if _port_open():
        return True
    log = _home() / "logs" / "qwen-hermes-lora.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    args = [
        str(exe),
        "-m", str(base),
        "--lora", str(adapter),
        "--alias", "qwen3.8-hermes",
        "--reasoning", "off",
        "-c", "262144",
        "--cache-ram", "65536",
        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        "--flash-attn", "on",
        "--port", str(PORT), "--host", HOST,
    ]
    flags = 0
    if os.name == "nt":
        # CREATE_NO_WINDOW | DETACHED_PROCESS — no console, fully hidden
        flags = 0x08000000 | 0x00000008
    try:
        logf = open(log, "ab", buffering=0)
        logf.write(
            f"\n=== [{time.strftime('%Y-%m-%d %H:%M:%S')}] spawned by qwen-hermes-lora plugin\n".encode())
        proc = subprocess.Popen(
            args,
            stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            creationflags=flags, close_fds=True,
            cwd=str(_home() / "logs"),
        )
        with _lock:
            _state["proc"] = proc
            _state["logf"] = logf
            _state["last_spawn"] = time.time()
            _state["last_error"] = None
        return True
    except Exception as e:  # noqa: BLE001
        _state["last_error"] = f"spawn failed: {e}"
        return False


def _kill_by_port() -> None:
    """Kill whatever is listening on PORT (orphaned servers we don't own)."""
    try:
        if os.name == "nt":
            out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True,
                                 timeout=10).stdout
            pid = None
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[1].endswith(f":{PORT}") and parts[3] == "LISTENING":
                    pid = parts[4]
                    break
            if pid:
                subprocess.run(["taskkill", "/PID", pid, "/F"], capture_output=True, timeout=15)
        else:
            import signal
            out = subprocess.run(["fuser", f"{PORT}/tcp"], capture_output=True,
                                 text=True, timeout=10).stdout
            for tok in out.split():
                try:
                    os.kill(int(tok), signal.SIGTERM)
                except Exception:  # noqa: BLE001
                    pass
    except Exception:  # noqa: BLE001
        pass


def _stop_server() -> None:
    with _lock:
        proc, logf = _state["proc"], _state["logf"]
        _state["proc"] = None
        _state["logf"] = None
        _state["up_since"] = None
    if proc is not None and proc.poll() is None:
        try:
            proc.kill()
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            pass
    if logf is not None:
        try:
            logf.close()
        except Exception:  # noqa: BLE001
            pass
    if _port_open():
        # orphan from a previous gateway / plugin version
        _kill_by_port()


def _watchdog() -> None:
    while True:
        time.sleep(WATCHDOG_INTERVAL)
        try:
            with _lock:
                if _state["stop_requested"]:
                    return
                proc, last = _state["proc"], _state["last_spawn"]
                pinned, last_act = _state["pinned"], _state["last_activity"]
                running = proc is not None and proc.poll() is None
                port_up = _port_open()

            if port_up:
                with _lock:
                    if _state["up_since"] is None:
                        _state["up_since"] = time.time()
                        up_since = _state["up_since"]
                    else:
                        up_since = _state["up_since"]
                # idle reclamation: covers both fresh starts (last request) and
                # adopted orphans (no request yet -> clock from adoption)
                if not pinned:
                    ref = max(last_act or 0.0, up_since or 0.0)
                    if ref and (time.time() - ref) > IDLE_TIMEOUT:
                        _stop_server()
                continue

            # port down
            if running:
                if time.time() - last < LOAD_GRACE_SECONDS:
                    continue
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
            # crash recovery / first start only while "active" (recent request) or pinned
            active = pinned or (last_act and time.time() - last_act < IDLE_TIMEOUT)
            if active and time.time() - last >= MIN_RESPAWN_SECONDS:
                _spawn()
        except Exception:  # noqa: BLE001
            continue


def _ensure_watchdog() -> None:
    global _thread
    with _lock:
        if _thread is not None and _thread.is_alive():
            return
        t = threading.Thread(target=_watchdog, name="qwen-hermes-lora-watchdog", daemon=True)
        t.start()
        _thread = t


def _on_api_request(**kwargs):
    """pre_api_request: lazily start the endpoint for qwen3.8-hermes requests."""
    try:
        model = str(kwargs.get("model") or "").lower()
        base_url = str(kwargs.get("base_url") or "")
    except Exception:  # noqa: BLE001
        return
    if "qwen3.8-hermes" not in model and f":{PORT}" not in base_url:
        return
    with _lock:
        _state["last_activity"] = time.time()
        stop_requested = _state["stop_requested"]
    if _ready() or stop_requested:
        return
    _spawn()
    deadline = time.time() + HOOK_WAIT_SECONDS
    while time.time() < deadline:
        if _ready():
            return
        time.sleep(0.5)


def _status() -> str:
    with _lock:
        proc = _state["proc"]
        up_since = _state["up_since"]
        last_activity = _state["last_activity"]
        last_error = _state["last_error"]
        stopped = _state["stop_requested"]
        pinned = _state["pinned"]
    up = _port_open()
    idle_min = int(IDLE_TIMEOUT) // 60
    if up:
        pid = proc.pid if (proc is not None and proc.poll() is None) else "adopted (external pid)"
        if up_since:
            age = int(time.time() - up_since)
            age_s = f"{age // 3600}h{(age % 3600) // 60:02d}m{age % 60:02d}s"
        else:
            age_s = "recently up"
        if not _ready():
            return f"qwen3.8-hermes (LoRA) starting on {HOST}:{PORT} — model still loading (~20s)."
        if pinned:
            mode = "PINNED (no auto-stop; /lora stop to release)"
        elif last_activity:
            remain = max(0, int(IDLE_TIMEOUT - (time.time() - last_activity)))
            if remain < 60:
                mode = f"auto-stops in ~{remain}s from last use"
            else:
                mode = f"auto-stops in ~{remain // 60}m from last use"
        else:
            mode = f"auto-stops after ~{idle_min} min from first request"
        return f"qwen3.8-hermes (LoRA) UP on {HOST}:{PORT} — {pid}, serving {age_s}. {mode}."
    if stopped:
        extra = f" last error: {last_error}" if last_error else ""
        return f"qwen3.8-hermes (LoRA) STOPPED (auto-start off){extra}. /lora start to bring it back."
    hint = f" last error: {last_error}" if last_error else ""
    return (f"qwen3.8-hermes (LoRA) not running (lazy start) — it starts automatically on your "
            f"next message to the LoRA model (~20s load), then auto-stops after {idle_min} min idle.{hint}")


def _cmd_lora(raw_args: str):
    args = (raw_args or "").strip().lower()
    if args.startswith("stop"):
        _stop_server()
        with _lock:
            _state["stop_requested"] = True
            _state["pinned"] = False
        return "qwen3.8-hermes (LoRA) stopped, VRAM released, auto-start disabled. /lora start to re-enable."
    if args.startswith("start"):
        with _lock:
            _state["stop_requested"] = False
            _state["pinned"] = True
            _state["last_activity"] = time.time()
            _state["last_spawn"] = 0.0
        _ensure_watchdog()
        if not _port_open():
            _spawn()
        return (f"qwen3.8-hermes (LoRA) starting on {HOST}:{PORT} (hidden, ~20s load) and PINNED — "
                f"it will not auto-stop. Check with /lora.")
    if args:
        return "Usage: /lora | /lora start (pin) | /lora stop"
    return _status()


def register(ctx):
    """Gateway-startup entry point (lazy: spawns nothing here)."""
    # Retire a stale watchdog thread left over from a PREVIOUS version of this
    # plugin (hot reload re-runs register() in the same process; the old daemon
    # thread's loop exits when it sees stop_requested=True in the module state).
    try:
        with _lock:
            _state["stop_requested"] = True
        old = _thread
        if old is not None and old.is_alive():
            old.join(timeout=WATCHDOG_INTERVAL + 5)
    except Exception:  # noqa: BLE001
        pass
    with _lock:
        _state["stop_requested"] = False
    try:
        ctx.register_command(
            "lora", _cmd_lora,
            description="qwen3.8-hermes LoRA endpoint status/control (lazy start, 15-min idle auto-stop)",
            args_hint="start|stop",
        )
        ctx.register_hook("pre_api_request", _on_api_request)
    except Exception:  # noqa: BLE001
        pass
    _ensure_watchdog()
    if hasattr(ctx, "logger"):
        ctx.logger.info("qwen-hermes-lora: lazy watchdog armed on %s:%s", HOST, PORT)
