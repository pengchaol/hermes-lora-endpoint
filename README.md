# qwen-hermes-lora (Hermes Agent plugin)

A Hermes Agent plugin that keeps a **Qwen3.8-27B Hermes LoRA** inference endpoint
available with **zero idle VRAM** — no merged model, no always-on process, no
manual scripts.

## What it does

The plugin wraps a `llama-server` (llama.cpp) that loads a base Qwen3.8-27B GGUF
model **plus a Hermes LoRA adapter**. It manages the server's full lifecycle
from a small watchdog thread inside the Hermes gateway process:

- **Lazy start** — the server starts on the *first* API request for the model
  `qwen3.8-hermes` (or the host `127.0.0.1:18435`). The `pre_api_request` hook
  blocks up to ~28 s while the model loads (~20 s typical), so the first message
  to the LoRA model just works.
- **Idle reclamation** — after `IDLE_TIMEOUT` (15 min) with no request for the
  endpoint, the watchdog stops the server and **releases its VRAM**.
- **Crash recovery** — a crash while active is auto-respawned (rate-limited).
- **Orphan adoption** — servers left over from a previous gateway or older
  plugin version are adopted via the port and reclaimed when idle.

## In-chat control

| Command | Effect |
| --- | --- |
| `/lora` | Status: up/down, uptime, auto-stop countdown, last error |
| `/lora start` | Spawn now **and pin** (no auto-stop) |
| `/lora stop` | Stop and disable auto-start |

## Install

1. Copy the `qwen-hermes-lora/` directory into your Hermes plugins directory
   (e.g. `%LOCALAPPDATA%\hermes\plugins\qwen-hermes-lora`).
2. Enable the plugin under **Settings → Plugins** (it provides the
   `pre_api_request` hook).
3. Restart the gateway.

## Requirements (this is a personal setup — see below)

This plugin is written for a **specific** local stack, not a generic one:

- **Windows** (it uses `netstat`/`taskkill` and the Windows
  `CREATE_NO_WINDOW | DETACHED_PROCESS` flags for a fully hidden server).
- A `llama-server.exe` (llama.cpp) under
  `<hermes home>\tools\llamacpp-cuda-*-win32-x64\llama-server.exe`.
- The base model `<hermes home>\models\Qwen3.8-27B-UD-Q4_K_M.gguf`.
- The LoRA adapter `<hermes home>\models\adapters\Qwen3.8-27B-hermes-lora-F16.gguf`.
- Port **18435** free.

The model and adapter files are **not** included in this repo — the base GGUF
is a Qwen download and the adapter is a fine-tune you produce yourself. Point
the constants at your own files if the names differ.

> **Honest scoping:** this is personal tooling for a Windows + llama.cpp +
> Qwen-LoRA Hermes installation. It will not "just work" on a different
> hardware/OS/model setup without editing the constants and the spawn logic.

## Configuration

All tunables are module-level constants at the top of `qwen_hermes_lora.py`:

| Constant | Default | Meaning |
| --- | --- | --- |
| `HOST` / `PORT` | `127.0.0.1` / `18435` | Endpoint the plugin manages |
| `IDLE_TIMEOUT` | `900.0` (15 min) | Idle seconds before auto-stop |
| `HOOK_WAIT_SECONDS` | `28.0` | Max block inside `pre_api_request` |
| `LOAD_GRACE_SECONDS` | `180.0` | Time a live proc may take before the port opens |
| `MIN_RESPAWN_SECONDS` | `30.0` | Anti-crash-loop gap |
| `BASE_NAME` / `ADAPTER_NAME` | — | Model / adapter file names |

The spawn arguments (context length, KV cache type, flash-attn, etc.) are set
in the `args` list inside `_spawn()` — edit them to match your hardware.

## How it works (short)

- `register(ctx)` runs at gateway startup. It retires any stale watchdog thread
  from a previous version, registers the `/lora` command and the
  `pre_api_request` hook, and arms the watchdog. It spawns nothing immediately.
- The watchdog ticks every `WATCHDOG_INTERVAL` (15 s): if the port is up it
  tracks uptime and applies idle reclamation (unless pinned); if the port is
  down and the endpoint was recently active it respawns.
- Readiness is checked against `/v1/models` returning **200** — *not* the port
  opening, because `llama-server` opens the port before the model finishes
  loading (and answers 503 until ready).

## Files

```
qwen-hermes-lora/
├── __init__.py        # re-exports register()
├── plugin.yaml        # name, version, hook, description
└── qwen_hermes_lora.py  # all logic
```

## License

MIT — see [LICENSE](LICENSE).
