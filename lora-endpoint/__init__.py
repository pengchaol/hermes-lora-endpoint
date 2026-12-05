"""lora-endpoint: keeps a configurable llama.cpp LoRA endpoint alive.

v1.2: any base model, any LoRA adapter — see plugin.yaml config_schema.
(Renamed from qwen-hermes-lora.)"""

from .lora_endpoint import register  # noqa: F401
