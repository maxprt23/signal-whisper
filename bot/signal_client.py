from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any, Collection, Iterator
from uuid import uuid4

import requests


LOG = logging.getLogger(__name__)
SIGNAL_ATTACHMENTS_DIR = Path("/var/lib/signal-cli/.local/share/signal-cli/attachments")


@dataclass(frozen=True)
class AudioAttachment:
    path: Path
    content_type: str


@dataclass(frozen=True)
class Quote:
    timestamp: int
    author: str
    attachment_content_type: str


@dataclass(frozen=True)
class SignalEvent:
    group_id: str
    sender: str
    attachments: tuple[AudioAttachment, ...]
    quote: Quote | None


class SignalClient:
    def __init__(self, rpc_url: str, account: str) -> None:
        self.rpc_url = rpc_url.rstrip("/")
        self.account = account
        self._session = requests.Session()

    def check(self) -> bool:
        try:
            response = self._session.get(f"{self.rpc_url}/check", timeout=5)
        except requests.RequestException:
            return False

        return response.status_code == 200

    def events(self) -> Iterator[SignalEvent]:
        LOG.info("Connecting to Signal event stream: %s/events", self.rpc_url)
        with self._session.get(f"{self.rpc_url}/events", stream=True, timeout=(5, None)) as response:
            response.raise_for_status()
            LOG.info("Connected to Signal event stream")

            for line in response.iter_lines(chunk_size=1, decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue

                payload = line.removeprefix("data:").strip()
                if not payload:
                    continue

                try:
                    raw_event = json.loads(payload)
                except json.JSONDecodeError:
                    LOG.warning("Ignoring malformed Signal event: %s", payload)
                    continue

                event = parse_signal_event(raw_event)
                if event is not None:
                    yield event

    def audio_events(self, target_group_ids: Collection[str]) -> Iterator[SignalEvent]:
        for event in self.events():
            if should_process_audio_event(event, target_group_ids, self.account, log_reason=True):
                yield event

    def send_group_message(self, group_id: str, message: str, quote: Quote | None = None) -> None:
        params: dict[str, Any] = {
            "account": self.account,
            "groupId": group_id,
            "message": message,
        }
        if quote is not None:
            params.update(
                {
                    "quoteTimestamp": quote.timestamp,
                    "quoteAuthor": quote.author,
                    "quoteAttachment": quote.attachment_content_type,
                }
            )

        self._rpc(
            "send",
            params,
        )

    def _rpc(self, method: str, params: dict[str, Any]) -> Any:
        request_id = str(uuid4())
        response = self._session.post(
            f"{self.rpc_url}/rpc",
            json={
                "jsonrpc": "2.0",
                "method": method,
                "id": request_id,
                "params": params,
            },
            timeout=30,
        )
        response.raise_for_status()

        body = response.json()
        if body.get("error") is not None:
            raise SignalRpcError(body["error"])

        return body.get("result")


class SignalRpcError(RuntimeError):
    def __init__(self, error: Any) -> None:
        super().__init__(f"Signal JSON-RPC error: {error}")
        self.error = error


def should_process_audio_event(
    event: SignalEvent,
    target_group_ids: Collection[str],
    bot_account: str,
    log_reason: bool = False,
) -> bool:
    normalized_group_ids = {_normalize_id(group_id) for group_id in target_group_ids if _normalize_id(group_id)}
    group_matches = _normalize_id(event.group_id) in normalized_group_ids
    sender_is_bot = _normalize_sender(event.sender) == _normalize_sender(bot_account)
    has_audio = bool(event.attachments)

    if log_reason:
        LOG.info(
            "Received Signal event group_matches=%s sender_is_bot=%s audio_attachments=%s",
            group_matches,
            sender_is_bot,
            len(event.attachments),
        )

    return group_matches and not sender_is_bot and has_audio


def parse_signal_event(raw_event: dict[str, Any]) -> SignalEvent | None:
    if "method" in raw_event:
        return None

    LOG.debug("Received Signal event stream payload")

    envelope = raw_event.get("envelope")
    if not isinstance(envelope, dict):
        LOG.warning("Ignoring Signal event without envelope; payload keys=%s", sorted(raw_event.keys()))
        return None

    data_message = envelope.get("dataMessage")
    if not isinstance(data_message, dict):
        LOG.debug("Ignoring Signal event without dataMessage; envelope keys=%s", sorted(envelope.keys()))
        return None

    group_id = _extract_group_id(data_message)
    if not group_id:
        LOG.warning("Ignoring Signal dataMessage without group id; dataMessage keys=%s", sorted(data_message.keys()))
        return None

    sender = _extract_sender(envelope)
    attachments = _extract_audio_attachments(data_message)
    quote = _extract_quote(envelope, data_message, attachments)
    LOG.info(
        "Parsed Signal dataMessage group_present=True sender_present=%s audio_attachments=%s",
        bool(sender),
        len(attachments),
    )

    return SignalEvent(
        group_id=group_id,
        sender=sender,
        attachments=tuple(attachments),
        quote=quote,
    )


def _extract_group_id(data_message: dict[str, Any]) -> str | None:
    group_info = data_message.get("groupInfo")
    if not isinstance(group_info, dict):
        return None

    group_id = group_info.get("groupId")
    if isinstance(group_id, str) and group_id.strip():
        return group_id.strip()

    return None


def _extract_sender(envelope: dict[str, Any]) -> str:
    for key in ("sourceNumber", "sourceUuid", "source"):
        value = envelope.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def _extract_quote(
    envelope: dict[str, Any],
    data_message: dict[str, Any],
    attachments: list[AudioAttachment],
) -> Quote | None:
    if not attachments:
        return None

    timestamp = data_message.get("timestamp") or envelope.get("timestamp")
    if not isinstance(timestamp, int):
        return None

    author = _extract_sender(envelope)
    if not author:
        return None

    return Quote(
        timestamp=timestamp,
        author=author,
        attachment_content_type=attachments[0].content_type,
    )


def _extract_audio_attachments(data_message: dict[str, Any]) -> list[AudioAttachment]:
    raw_attachments = data_message.get("attachments")
    if not isinstance(raw_attachments, list):
        return []

    attachments: list[AudioAttachment] = []
    for raw_attachment in raw_attachments:
        if not isinstance(raw_attachment, dict):
            continue

        path = _extract_attachment_path(raw_attachment)
        if path is None:
            continue

        content_type = raw_attachment.get("contentType")
        if not isinstance(content_type, str):
            content_type = ""

        if not _is_audio_attachment(path, content_type):
            continue

        attachments.append(
            AudioAttachment(
                path=path,
                content_type=content_type,
            )
        )

    return attachments


def _extract_attachment_path(raw_attachment: dict[str, Any]) -> Path | None:
    value = raw_attachment.get("filename")
    if isinstance(value, str) and value.strip():
        return Path(value.strip())

    attachment_id = raw_attachment.get("id")
    if isinstance(attachment_id, str) and attachment_id.strip():
        return SIGNAL_ATTACHMENTS_DIR / attachment_id.strip()

    return None


def _is_audio_attachment(path: Path, content_type: str) -> bool:
    content_type = content_type.strip().lower()
    if content_type.startswith("audio/"):
        return True

    return path.suffix.lower() in {
        ".aac",
        ".amr",
        ".flac",
        ".m4a",
        ".mp3",
        ".oga",
        ".ogg",
        ".opus",
        ".wav",
        ".webm",
    }


def _normalize_id(value: str) -> str:
    return value.strip()


def _normalize_sender(value: str) -> str:
    return value.strip().replace(" ", "")
