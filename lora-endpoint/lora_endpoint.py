"""lora-endpoint: keeps a llama.cpp LoRA endpoint available with zero idle VRAM.

Generalized in v1.2 for ANY base model and ANY LoRA adapter (renamed from
qwen-hermes-lora): every setting that
used to be a hardcoded Qwen3.8-27B constant is now a plugin setting (Desktop
App > Capabilities > Plugins, or plugins.entries.lora-endpoint.settings in
config.yaml). The defaults reproduce the original setup exactly, so an
unconfigured install behaves identically to v1.1.

Settings (all optional; defaults shown):
- model_name (qwen3.8-hermes): alias served via --alias; requests whose model
  name contains this string lazily start the endpoint.
- base_model (Qwen3.8-27B-UD-Q4_K_M.gguf): base GGUF; relative paths resolve
  under <HERMES_HOME>/models, absolute paths are used as-is.
- adapter (adapters/Qwen3.8-27B-hermes-lora-F16.gguf): LoRA GGUF (same path
  rules); set to empty to serve the base model WITHOUT a LoRA.
- host (127.0.0.1) / port (18435): endpoint bind address.
- context_length (262144) / cache_ram (65536): -c and --cache-ram values.
- idle_timeout_minutes (15): stop + release VRAM after this much inactivity.
- spawn_args ([]): extra llama-server flags appended to the command (e.g.
  ["--cache-type-k", "q4_0"] overrides the built-in q8_0 KV defaults).

Lifecycle (unchanged from v1.1):
- Lazy-start: the hidden server spawns on the FIRST API request matching the
  configured model alias or port (pre_api_request hook blocks up to ~28s while
  the model loads, ~20s typical).
- Idle reclaim: after idle_timeout_minutes without a request the watchdog stops
  the server, releasing its VRAM.
- Crash recovery: a crash while active (recent request) is auto-respawned.
- Orphan adoption: servers from a previous gateway (or older plugin versions)
  are adopted via the port and reclaimed via netstat+taskkill when idle.
- `/lora` in chat: status. `/lora start`: spawn now AND pin (no auto-stop).
  `/lora stop`: stop and disable auto-start.
"""

import os
import socket
import subprocess
import threading
import time
from pathlib import Path

# Internal timing budgets (not user-configurable).
WATCHDOG_INTERVAL = 15.0    # seconds between watchdog ticks
MIN_RESPAWN_SECONDS = 30.0  # min gap between spawn attempts (anti-crash-loop)
LOAD_GRACE_SECONDS = 180.0  # a live proc may take this long before the port opens
HOOK_WAIT_SECONDS = 28.0    # bounded wait inside pre_api_request (timeout budget is 30s)

DEFAULTS = {
    "model_name": "qwen3.8-hermes",
    "base_model": "Qwen3.8-27B-UD-Q4_K_M.gguf",
    "adapter": "adapters/Qwen3.8-27B-hermes-lora-F16.gguf",
    "host": "127.0.0.1",
    "port": 18435,
    "context_length": 262144,
    "cache_ram": 65536,
    "idle_timeout_minutes": 15,
    "spawn_args": [],
}

_CFG = dict(DEFAULTS)  # refreshed by register() from the plugin's settings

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
    except Exception:  # noqa: BLE001
        return Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))


def _as_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _load_config(ctx) -> dict:
    """Read the plugin's settings through ctx.get_config, falling back to
    DEFAULTS. Never raises: a broken setting degrades to the default value."""
    cfg = dict(DEFAULTS)
    try:
        name = ctx.get_config("model_name", DEFAULTS["model_name"])
        cfg["model_name"] = str(name).strip() if name else DEFAULTS["model_name"]
        base = ctx.get_config("base_model", DEFAULTS["base_model"])
        cfg["base_model"] = str(base).strip() if base else DEFAULTS["base_model"]
        adapter = ctx.get_config("adapter", DEFAULTS["adapter"])
        # An EMPTY adapter is meaningful: serve the base model without a LoRA.
        cfg["adapter"] = "" if adapter is None else str(adapter).strip()
        host = ctx.get_config("host", DEFAULTS["host"])
        cfg["host"] = str(host).strip() if host else DEFAULTS["host"]
        cfg["port"] = _as_int(ctx.get_config("port", DEFAULTS["port"]), DEFAULTS["port"])
        cfg["context_length"] = _as_int(
            ctx.get_config("context_length", DEFAULTS["context_length"]), DEFAULTS["context_length"])
        cfg["cache_ram"] = _as_int(
            ctx.get_config("cache_ram", DEFAULTS["cache_ram"]), DEFAULTS["cache_ram"])
        idle = _as_int(
            ctx.get_config("idle_timeout_minutes", DEFAULTS["idle_timeout_minutes"]),
            DEFAULTS["idle_timeout_minutes"])
        cfg["idle_timeout_minutes"] = max(1, idle)
        spawn = ctx.get_config("spawn_args", DEFAULTS["spawn_args"])
        if isinstance(spawn, (list, tuple)):
            cfg["spawn_args"] = [str(a) for a in spawn if str(a).strip()]
        elif spawn:
            cfg["spawn_args"] = [str(spawn)]
        else:
            cfg["spawn_args"] = []
    except Exception:  # noqa: BLE001
        return dict(DEFAULTS)
    return cfg


def _resolve_model_path(value) -> Path:
    """Absolute paths are used as-is; relative paths resolve under models/."""
    p = Path(str(value))
    return p if p.is_absolute() else _home() / "models" / p


def _find_server_exe():
    tools = _home() / "tools"
    try:
        cands = sorted(tools.glob("llamacpp-cuda-*-win32-x64/llama-server.exe"))
    except Exception:  # noqa: BLE001
        return None
    return cands[-1] if cands else None


def _probe_host() -> str:
    """Address to CONNECT to for health probes (a 0.0.0.0 bind is probed on loopback)."""
    h = _CFG["host"]
    return "127.0.0.1" if h in ("", "0.0.0.0", "::", "*") else h


def _build_spawn_args(exe, cfg: dict):
    """Assemble the llama-server command line.

    Returns (args, error); error is non-None (args None) when a configured
    model/adapter file is missing. Pure — safe to unit-test.
    """
    base = _resolve_model_path(cfg["base_model"])
    if not base.exists():
        return None, f"missing base model ({base})"
    args = [str(exe), "-m", str(base)]
    if cfg.get("adapter"):
        adapter = _resolve_model_path(cfg["adapter"])
        if not adapter.exists():
            return None, f"missing LoRA adapter ({adapter})"
        args += ["--lora", str(adapter)]
    args += [
        "--alias", cfg["model_name"],
        "--reasoning", "off",
        "-c", str(cfg["context_length"]),
        "--cache-ram", str(cfg["cache_ram"]),
        "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
        "--flash-attn", "on",
        "--port", str(cfg["port"]), "--host", cfg["host"],
    ]
    args += list(cfg.get("spawn_args") or [])
    return args, None


def _port_open() -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1.0)
            return s.connect_ex((_probe_host(), _CFG["port"])) == 0
    except OSError:
        return False


def _ready() -> bool:
    """True when the endpoint is actually serving (model loaded).

    llama-server (build 12144) opens the HTTP port BEFORE the model finishes
    loading; /v1/models answers 503 until the load completes.
    """
    import urllib.request
    try:
        with urllib.request.urlopen(
                f"http://{_probe_host()}:{_CFG['port']}/v1/models", timeout=2) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def _spawn() -> bool:
    exe = _find_server_exe()
    if not exe:
        with _lock:
            _state["last_error"] = "llama-server.exe not found under tools/"
        return False
    if _port_open():
        return True
    args, err = _build_spawn_args(exe, _CFG)
    if err:
        with _lock:
            _state["last_error"] = err
        return False
    log = _home() / "logs" / "lora-endpoint.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    flags = 0
    if os.name == "nt":
        # CREATE_NO_WINDOW | DETACHED_PROCESS — no console, fully hidden
        flags = 0x08000000 | 0x00000008
    try:
        logf = open(log, "ab", buffering=0)
        logf.write(
            f"\n=== [{time.strftime('%Y-%m-%d %H:%M:%S')}] spawned by lora-endpoint plugin\n".encode())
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
        with _lock:
            _state["last_error"] = f"spawn failed: {e}"
        return False


def _kill_by_port() -> None:
    """Kill whatever is listening on the configured port (orphans we don't own)."""
    port = _CFG["port"]
    try:
        if os.name == "nt":
            out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True,
                                 timeout=10).stdout
            pid = None
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[1].endswith(f":{port}") and parts[3] == "LISTENING":
                    pid = parts[4]
                    break
            if pid:
                subprocess.run(["taskkill", "/PID", pid, "/F"], capture_output=True, timeout=15)
        else:
            import signal
            out = subprocess.run(["fuser", f"{port}/tcp"], capture_output=True,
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


def _idle_timeout_seconds() -> float:
    return float(_CFG["idle_timeout_minutes"]) * 60.0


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
                idle_timeout = _idle_timeout_seconds()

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
                    if ref and (time.time() - ref) > idle_timeout:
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
            active = pinned or (last_act and time.time() - last_act < idle_timeout)
            if active and time.time() - last >= MIN_RESPAWN_SECONDS:
                _spawn()
        except Exception:  # noqa: BLE001
            continue


def _ensure_watchdog() -> None:
    global _thread
    with _lock:
        if _thread is not None and _thread.is_alive():
            return
        t = threading.Thread(target=_watchdog, name="lora-endpoint-watchdog", daemon=True)
        t.start()
        _thread = t


def _matches_request(model: str, base_url: str) -> bool:
    """Does an incoming request target OUR endpoint? Matches the configured
    model alias (case-insensitive substring, as in v1.1) or the configured port."""
    name = str(_CFG["model_name"]).lower()
    if name and name in (model or "").lower():
        return True
    return f":{_CFG['port']}" in (base_url or "")


def _on_api_request(**kwargs):
    """pre_api_request: lazily start the endpoint for requests targeting it."""
    try:
        model = str(kwargs.get("model") or "")
        base_url = str(kwargs.get("base_url") or "")
    except Exception:  # noqa: BLE001
        return
    if not _matches_request(model, base_url):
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


def _label() -> str:
    name = _CFG["model_name"] or "lora-endpoint"
    return f"{name} (LoRA)" if _CFG["adapter"] else f"{name} (base model, no LoRA)"


def _cfg_line() -> str:
    base_name = Path(str(_CFG["base_model"])).name
    if _CFG["adapter"]:
        return f"base={base_name} + lora={Path(str(_CFG['adapter'])).name}"
    return f"base={base_name}, no LoRA"


def _status() -> str:
    with _lock:
        proc = _state["proc"]
        up_since = _state["up_since"]
        last_activity = _state["last_activity"]
        last_error = _state["last_error"]
        stopped = _state["stop_requested"]
        pinned = _state["pinned"]
    host, port = _CFG["host"], _CFG["port"]
    label = _label()
    idle_min = _CFG["idle_timeout_minutes"]
    cfg_line = _cfg_line()
    up = _port_open()
    if up:
        pid = proc.pid if (proc is not None and proc.poll() is None) else "adopted (external pid)"
        if up_since:
            age = int(time.time() - up_since)
            age_s = f"{age // 3600}h{(age % 3600) // 60:02d}m{age % 60:02d}s"
        else:
            age_s = "recently up"
        if not _ready():
            return f"{label} starting on {host}:{port} — model still loading. {cfg_line}"
        if pinned:
            mode = "PINNED (no auto-stop; /lora stop to release)"
        elif last_activity:
            remain = max(0, int(idle_min * 60 - (time.time() - last_activity)))
            if remain < 60:
                mode = f"auto-stops in ~{remain}s from last use"
            else:
                mode = f"auto-stops in ~{remain // 60}m from last use"
        else:
            mode = f"auto-stops after ~{idle_min} min from first request"
        return f"{label} UP on {host}:{port} — {pid}, serving {age_s}. {mode}. {cfg_line}"
    if stopped:
        extra = f" last error: {last_error}" if last_error else ""
        return f"{label} STOPPED (auto-start off){extra}. /lora start to bring it back."
    hint = f" last error: {last_error}" if last_error else ""
    return (f"{label} not running (lazy start) — it starts automatically on your "
            f"next message to the '{_CFG['model_name']}' model or port {port} (~20s load), "
            f"then auto-stops after {idle_min} min idle. {cfg_line}{hint}")


def _cmd_lora(raw_args: str):
    args = (raw_args or "").strip().lower()
    host, port = _CFG["host"], _CFG["port"]
    if args.startswith("stop"):
        _stop_server()
        with _lock:
            _state["stop_requested"] = True
            _state["pinned"] = False
        return f"{_label()} stopped, VRAM released, auto-start disabled. /lora start to re-enable."
    if args.startswith("start"):
        with _lock:
            _state["stop_requested"] = False
            _state["pinned"] = True
            _state["last_activity"] = time.time()
            _state["last_spawn"] = 0.0
        _ensure_watchdog()
        if not _port_open():
            _spawn()
        return (f"{_label()} starting on {host}:{port} (hidden, ~20s load) and PINNED — "
                f"it will not auto-stop. Check with /lora.")
    if args:
        return "Usage: /lora | /lora start (pin) | /lora stop"
    return _status()


def register(ctx):
    """Gateway-startup entry point (lazy: spawns nothing here)."""
    global _CFG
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
    _CFG = _load_config(ctx)
    try:
        ctx.register_command(
            "lora", _cmd_lora,
            description=("LoRA endpoint status/control (lazy start, idle auto-stop; "
                         "model/adapter/port configurable in plugin settings)"),
            args_hint="start|stop",
        )
        ctx.register_hook("pre_api_request", _on_api_request)
    except Exception:  # noqa: BLE001
        pass
    _ensure_watchdog()
    if hasattr(ctx, "logger"):
        ctx.logger.info(
            "lora-endpoint: lazy watchdog armed for '%s' on %s:%s (base=%s, adapter=%s, idle=%sm)",
            _CFG["model_name"], _CFG["host"], _CFG["port"], _CFG["base_model"],
            _CFG["adapter"] or "none", _CFG["idle_timeout_minutes"],
        )