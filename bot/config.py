import os
from dataclasses import dataclass


DEFAULT_SIGNAL_RPC_URL = "http://signal-cli:8080/api/v1"
DEFAULT_WHISPER_MODEL = "small"
DEFAULT_WHISPER_COMPUTE_TYPE = "int8"
DEFAULT_WHISPER_LANGUAGE = "it"
DEFAULT_TRANSCRIBE_CONCURRENCY = 1


@dataclass(frozen=True)
class Settings:
    signal_account: str
    signal_rpc_url: str
    target_group_ids: frozenset[str]
    whisper_model: str
    whisper_compute_type: str
    whisper_language: str
    transcribe_concurrency: int

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            signal_account=_required("SIGNAL_ACCOUNT"),
            signal_rpc_url=_string_env("SIGNAL_RPC_URL", DEFAULT_SIGNAL_RPC_URL),
            target_group_ids=_target_group_ids_env(),
            whisper_model=_string_env("WHISPER_MODEL", DEFAULT_WHISPER_MODEL),
            whisper_compute_type=_string_env("WHISPER_COMPUTE_TYPE", DEFAULT_WHISPER_COMPUTE_TYPE),
            whisper_language=_string_env("WHISPER_LANGUAGE", DEFAULT_WHISPER_LANGUAGE),
            transcribe_concurrency=_positive_int_env(
                "TRANSCRIBE_CONCURRENCY",
                DEFAULT_TRANSCRIBE_CONCURRENCY,
            ),
        )


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def _target_group_ids_env() -> frozenset[str]:
    value = os.getenv("TARGET_GROUP_IDS", "").strip()

    group_ids = frozenset(group_id.strip() for group_id in value.split(",") if group_id.strip())
    if not group_ids:
        raise ValueError("Missing required environment variable: TARGET_GROUP_IDS")

    return group_ids


def _string_env(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    return value


def _positive_int_env(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default

    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc

    if parsed <= 0:
        raise ValueError(f"{name} must be greater than zero")

    return parsed
