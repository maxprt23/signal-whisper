import logging
import os
import subprocess
import tempfile
from pathlib import Path

import requests

LOG = logging.getLogger(__name__)

AAC_CONTENT_TYPE = "audio/aac"
AAC_SUFFIX = ".aac"
M4A_CONTENT_TYPE = "audio/mp4"
M4A_SUFFIX = ".m4a"
FFMPEG_TIMEOUT_SECONDS = 60
MAX_RESPONSE_BODY_LENGTH = 500


class OpenAICompatibleTranscriptionError(RuntimeError):
    pass


def is_raw_aac(path: Path, content_type: str = "") -> bool:
    normalized = content_type.strip().lower()
    if normalized == AAC_CONTENT_TYPE:
        return True

    if not normalized and path.suffix.lower() == AAC_SUFFIX:
        return True

    return False


class OpenAICompatibleTranscriber:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        language: str,
        timeout: float,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.language = language
        self.timeout = timeout
        self._session = requests.Session()

    def load(self) -> None:
        pass

    def transcribe(self, audio_path: Path, content_type: str = "") -> str:
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file does not exist: {audio_path}")

        temporary_path: Path | None = None
        if is_raw_aac(audio_path, content_type):
            temporary_path = self._remux_to_m4a(audio_path)
            upload_path = temporary_path
            mime_type = M4A_CONTENT_TYPE
        else:
            upload_path = audio_path
            mime_type = None

        try:
            return self._upload(upload_path, mime_type)
        finally:
            if temporary_path is not None:
                _remove_file(temporary_path)

    def _upload(self, upload_path: Path, mime_type: str | None) -> str:
        url = f"{self.base_url}/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        data = {"model": self.model, "language": self.language}

        with upload_path.open("rb") as audio_file:
            file_spec: tuple[object, ...] = (upload_path.name, audio_file)
            if mime_type is not None:
                file_spec = (upload_path.name, audio_file, mime_type)

            try:
                response = self._session.post(
                    url,
                    headers=headers,
                    files={"file": file_spec},
                    data=data,
                    timeout=self.timeout,
                )
            except requests.Timeout as exc:
                raise OpenAICompatibleTranscriptionError(
                    f"Transcription request timed out after {self.timeout} seconds"
                ) from exc
            except requests.ConnectionError as exc:
                raise OpenAICompatibleTranscriptionError(
                    "Transcription request failed to connect to the provider"
                ) from exc
            except requests.RequestException as exc:
                raise OpenAICompatibleTranscriptionError("Transcription request failed") from exc

        if not 200 <= response.status_code < 300:
            self._log_http_failure(response)
            raise OpenAICompatibleTranscriptionError(
                f"Transcription request failed with HTTP status {response.status_code}"
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise OpenAICompatibleTranscriptionError(
                "Transcription response was not valid JSON"
            ) from exc

        if not isinstance(body, dict):
            raise OpenAICompatibleTranscriptionError(
                "Transcription response did not contain a JSON object"
            )

        text = body.get("text")
        if not isinstance(text, str) or not text.strip():
            raise OpenAICompatibleTranscriptionError(
                "Transcription response did not contain text"
            )

        return text.strip()

    def _remux_to_m4a(self, audio_path: Path) -> Path:
        fd, temp_name = tempfile.mkstemp(suffix=M4A_SUFFIX)
        os.close(fd)
        temporary_path = Path(temp_name)

        command = [
            "ffmpeg",
            "-y",
            "-i",
            str(audio_path),
            "-c:a",
            "copy",
            str(temporary_path),
        ]

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                timeout=FFMPEG_TIMEOUT_SECONDS,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            _remove_file(temporary_path)
            raise OpenAICompatibleTranscriptionError(
                "Failed to remux AAC audio into an M4A container"
            ) from exc

        if result.returncode != 0:
            _remove_file(temporary_path)
            raise OpenAICompatibleTranscriptionError(
                "Failed to remux AAC audio into an M4A container"
            )

        return temporary_path

    def _log_http_failure(self, response: requests.Response) -> None:
        LOG.warning(
            "Transcription request failed with HTTP status %s; provider response body=%r",
            response.status_code,
            self._sanitized_body(response.text),
        )

    def _sanitized_body(self, body: str) -> str:
        if not isinstance(body, str) or not body:
            return ""

        sanitized = body.replace(self.api_key, "<redacted>") if self.api_key else body
        return sanitized[:MAX_RESPONSE_BODY_LENGTH]


def _remove_file(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        LOG.warning("Failed to delete temporary file: %s", path)
