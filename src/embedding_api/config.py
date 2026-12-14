"""Runtime configuration, read from environment variables (prefix ``EMBED_``) or a ``.env`` file.

Every operational knob lives here so the same image runs on a laptop CPU, a GPU node or in CI
without code changes (12-factor style).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EMBED_", env_file=".env", extra="ignore")

    # --- Model -----------------------------------------------------------------------------
    model_id: str = Field(
        default="intfloat/multilingual-e5-large",
        description="Hugging Face repo id or local path of the model to serve.",
    )
    model_revision: str | None = Field(
        default="3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
        description="Pin an exact model commit so a silent upstream change can't alter vectors.",
    )
    model_name: str = Field(
        default="multilingual-e5-large",
        description="Public name clients use in the `model` field.",
    )
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    dtype: Literal["auto", "float32", "float16", "bfloat16"] = Field(
        default="auto", description="auto = float16 on CUDA, float32 elsewhere."
    )
    max_tokens: int = Field(default=512, ge=8, le=512, description="Model context length.")
    torch_threads: int | None = Field(default=None, ge=1, description="CPU intra-op threads.")

    # --- Request limits (input validation) -------------------------------------------------
    max_batch_size: int = Field(default=128, ge=1, description="Max texts per request.")
    max_text_chars: int = Field(
        default=8192,
        ge=1,
        description="Max characters per text. Rejects absurd payloads before tokenisation; "
        "512 tokens is roughly 2-3k characters, so this leaves room for truncation.",
    )
    max_request_bytes: int = Field(default=2 * 1024 * 1024, ge=1024)

    # --- Dynamic batching / back-pressure --------------------------------------------------
    batch_max_size: int = Field(default=64, ge=1, description="Max texts per forward pass.")
    batch_max_wait_ms: float = Field(
        default=0.0,
        ge=0,
        description="Extra time to wait for more requests to fill a batch. 0 = opportunistic "
        "batching: take whatever queued up while the previous batch ran. Measured best for "
        "online traffic (no added latency when idle, 4x throughput under load).",
    )
    max_queue_size: int = Field(
        default=2048, ge=1, description="Texts waiting for inference before we shed load (503)."
    )
    request_timeout_s: float = Field(default=30.0, gt=0)

    # --- Security --------------------------------------------------------------------------
    api_keys: list[SecretStr] = Field(
        default_factory=list,
        description="If non-empty, requests must send `Authorization: Bearer <key>`.",
    )

    # --- Observability ---------------------------------------------------------------------
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "console"] = "json"
    warmup: bool = Field(default=True, description="Run a dummy forward pass before readiness.")


@lru_cache
def get_settings() -> Settings:
    return Settings()
