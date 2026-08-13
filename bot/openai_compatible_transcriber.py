from pathlib import Path

import requests


class OpenAICompatibleTranscriptionError(RuntimeError):
    pass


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

    def transcribe(self, audio_path: Path) -> str:
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file does not exist: {audio_path}")

        url = f"{self.base_url}/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        data = {"model": self.model, "language": self.language}

        try:
            with audio_path.open("rb") as audio_file:
                response = self._session.post(
                    url,
                    headers=headers,
                    files={"file": (audio_path.name, audio_file)},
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
