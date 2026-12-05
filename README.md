# lora-endpoint (Hermes Agent plugin)

A Hermes Agent plugin that keeps a **llama.cpp LoRA endpoint** available with
**zero idle VRAM** — no merged model, no always-on process, no manual scripts.

Works with **any base GGUF model and any LoRA adapter**: everything that used to
be hardcoded is now a plugin setting, editable in the Hermes Desktop app under
**Capabilities → Plugins** (or `plugins.entries.lora-endpoint.settings` in
`config.yaml`). The defaults reproduce the original Qwen3.8-27B Hermes LoRA
setup exactly, so an unconfigured install behaves like v1.1 of
`qwen-hermes-lora` (this plugin's former name).

## What it does

The plugin wraps a `llama-server` (llama.cpp) that loads a base GGUF model
**plus an optional LoRA adapter**, and manages the server's full lifecycle from
a small watchdog thread inside the Hermes gateway process:

- **Lazy start** — the server starts on the *first* API request targeting the
  configured model alias (or port). The `pre_api_request` hook blocks up to
  ~28 s while the model loads (~20 s typical), so the first message to the
  endpoint just works.
- **Idle reclamation** — after `idle_timeout_minutes` (default 15) with no
  request for the endpoint, the watchdog stops the server and **releases its
  VRAM**.
- **Crash recovery** — a crash while active is auto-respawned (rate-limited).
- **Orphan adoption** — servers left over from a previous gateway or older
  plugin version are adopted via the port and reclaimed when idle.

## Settings

All settings are optional; defaults shown. Relative model/adapter paths resolve
under `<hermes home>/models/`; absolute paths are used as-is.

| Setting | Default | Meaning |
| --- | --- | --- |
| `model_name` | `qwen3.8-hermes` | Alias served via `--alias`; requests whose model name contains this (case-insensitive) lazily start the endpoint |
| `base_model` | `Qwen3.8-27B-UD-Q4_K_M.gguf` | Base model GGUF |
| `adapter` | `adapters/Qwen3.8-27B-hermes-lora-F16.gguf` | LoRA adapter GGUF; **empty = serve the base model without a LoRA** |
| `host` | `127.0.0.1` | Address the endpoint binds to |
| `port` | `18435` | Port the endpoint listens on |
| `context_length` | `262144` | Context window (`-c`) |
| `cache_ram` | `65536` | Prompt-cache pool in MiB (`--cache-ram`) |
| `idle_timeout_minutes` | `15` | Idle minutes before auto-stop |
| `spawn_args` | `[]` | Extra llama-server flags appended to the command, e.g. `["--cache-type-k", "q4_0"]` (later flags override earlier ones, including the built-in `q8_0` KV-cache defaults) |

## In-chat control

| Command | Effect |
| --- | --- |
| `/lora` | Status: up/down, uptime, auto-stop countdown, configured model/adapter, last error |
| `/lora start` | Spawn now **and pin** (no auto-stop) |
| `/lora stop` | Stop and disable auto-start |

## Install

1. Copy the `lora-endpoint/` directory into your Hermes plugins directory
   (e.g. `%LOCALAPPDATA%\hermes\plugins\lora-endpoint`).
2. Enable the plugin under **Capabilities → Plugins** (it provides the
   `pre_api_request` hook).
3. Restart the gateway.

## Requirements

- **Windows** for the hidden-spawn niceties (it uses `netstat`/`taskkill` and
  the `CREATE_NO_WINDOW | DETACHED_PROCESS` flags; a POSIX fallback for orphan
  reclamation via `fuser`/`SIGTERM` is included).
- A `llama-server.exe` (llama.cpp) under
  `<hermes home>\tools\llamacpp-cuda-*-win32-x64\llama-server.exe`.
- Your base model and (optionally) LoRA adapter GGUF files — **not** included
  in this repo. Point `base_model`/`adapter` at your own files.

## How it works (short)

- `register(ctx)` runs at gateway startup. It retires any stale watchdog thread
  from a previous version, loads the settings, registers the `/lora` command
  and the `pre_api_request` hook, and arms the watchdog. It spawns nothing
  immediately.
- The watchdog ticks every 15 s: if the port is up it tracks uptime and applies
  idle reclamation (unless pinned); if the port is down and the endpoint was
  recently active it respawns.
- Readiness is checked against `/v1/models` returning **200** — *not* the port
  opening, because `llama-server` opens the port before the model finishes
  loading (and answers 503 until ready).

## Files

```
lora-endpoint/
├── __init__.py       # re-exports register()
├── plugin.yaml       # name, version, hook, description, config_schema
└── lora_endpoint.py  # all logic
```

## Renamed from qwen-hermes-lora

v1.2 generalizes the original `qwen-hermes-lora` plugin (Qwen3.8-27B + Hermes
LoRA, hardcoded constants) into a configurable, model-agnostic plugin. Defaults
keep the old behavior; the in-chat command stays `/lora`.

## License

MIT — see [LICENSE](LICENSE).