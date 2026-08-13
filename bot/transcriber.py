from pathlib import Path
from typing import Any


class Transcriber:
    def __init__(self, model_name: str, device: str, compute_type: str, language: str) -> None:
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self._model: Any | None = None

    def transcribe(self, audio_path: Path, content_type: str = "") -> str:
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file does not exist: {audio_path}")

        model = self._get_model()
        segments, _info = model.transcribe(str(audio_path), language=self.language)

        return " ".join(segment.text.strip() for segment in segments).strip()

    def load(self) -> None:
        self._get_model()

    def _get_model(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
            )

        return self._model
