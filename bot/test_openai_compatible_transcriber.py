import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from openai_compatible_transcriber import (
    OpenAICompatibleTranscriber,
    OpenAICompatibleTranscriptionError,
    is_raw_aac,
)


class OpenAICompatibleTranscriberTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.audio_path = Path(self._tmpdir.name) / "voice-message.ogg"
        self.audio_path.write_bytes(b"\x00fake-audio")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def make_transcriber(self, session: Mock) -> OpenAICompatibleTranscriber:
        transcriber = OpenAICompatibleTranscriber(
            base_url="https://api.openai.com/v1/",
            api_key="sk-test-secret-key",
            model="whisper-1",
            language="it",
            timeout=60,
        )
        transcriber._session = session
        return transcriber

    def test_load_is_a_no_op(self) -> None:
        session = Mock()
        transcriber = self.make_transcriber(session)

        transcriber.load()

        session.post.assert_not_called()

    def test_transcribe_returns_stripped_text(self) -> None:
        session = Mock()
        session.post.return_value = Mock(status_code=200, ok=True)
        session.post.return_value.json.return_value = {"text": "  ciao mondo  "}
        transcriber = self.make_transcriber(session)

        result = transcriber.transcribe(self.audio_path)

        self.assertEqual(result, "ciao mondo")

    def test_transcribe_sends_url_authentication_and_fields(self) -> None:
        session = Mock()
        session.post.return_value = Mock(status_code=200, ok=True)
        session.post.return_value.json.return_value = {"text": "ciao"}
        transcriber = self.make_transcriber(session)

        transcriber.transcribe(self.audio_path)

        session.post.assert_called_once()
        args, kwargs = session.post.call_args
        self.assertEqual(args[0], "https://api.openai.com/v1/audio/transcriptions")
        self.assertEqual(kwargs["headers"], {"Authorization": "Bearer sk-test-secret-key"})
        self.assertEqual(kwargs["data"], {"model": "whisper-1", "language": "it"})
        self.assertEqual(kwargs["files"]["file"][0], "voice-message.ogg")
        self.assertEqual(kwargs["timeout"], 60)

    def test_transcribe_raises_on_timeout(self) -> None:
        session = Mock()
        session.post.side_effect = requests.exceptions.Timeout("timed out")
        transcriber = self.make_transcriber(session)

        with self.assertRaises(OpenAICompatibleTranscriptionError) as ctx:
            transcriber.transcribe(self.audio_path)

        self.assertIn("timed out", str(ctx.exception))
        self.assertNotIn("sk-test-secret-key", str(ctx.exception))

    def test_transcribe_raises_on_connection_failure(self) -> None:
        session = Mock()
        session.post.side_effect = requests.exceptions.ConnectionError("refused")
        transcriber = self.make_transcriber(session)

        with self.assertRaises(OpenAICompatibleTranscriptionError) as ctx:
            transcriber.transcribe(self.audio_path)

        self.assertIn("connect", str(ctx.exception))
        self.assertNotIn("sk-test-secret-key", str(ctx.exception))

    def test_transcribe_raises_on_http_failure(self) -> None:
        session = Mock()
        session.post.return_value = Mock(status_code=401, ok=False)
        transcriber = self.make_transcriber(session)

        with self.assertRaises(OpenAICompatibleTranscriptionError) as ctx:
            transcriber.transcribe(self.audio_path)

        self.assertIn("401", str(ctx.exception))
        self.assertNotIn("sk-test-secret-key", str(ctx.exception))

    def test_transcribe_raises_on_redirect_status(self) -> None:
        session = Mock()
        session.post.return_value = Mock(status_code=302, ok=True)
        session.post.return_value.json.return_value = {"text": "redirected text"}
        transcriber = self.make_transcriber(session)

        with self.assertRaises(OpenAICompatibleTranscriptionError) as ctx:
            transcriber.transcribe(self.audio_path)

        self.assertIn("302", str(ctx.exception))

    def test_transcribe_raises_on_invalid_json(self) -> None:
        session = Mock()
        session.post.return_value = Mock(status_code=200, ok=True)
        session.post.return_value.json.side_effect = ValueError("not json")
        transcriber = self.make_transcriber(session)

        with self.assertRaises(OpenAICompatibleTranscriptionError) as ctx:
            transcriber.transcribe(self.audio_path)

        self.assertIn("JSON", str(ctx.exception))

    def test_transcribe_raises_on_missing_text(self) -> None:
        session = Mock()
        session.post.return_value = Mock(status_code=200, ok=True)
        session.post.return_value.json.return_value = {"other": "value"}
        transcriber = self.make_transcriber(session)

        with self.assertRaises(OpenAICompatibleTranscriptionError):
            transcriber.transcribe(self.audio_path)

    def test_transcribe_raises_on_empty_text(self) -> None:
        session = Mock()
        session.post.return_value = Mock(status_code=200, ok=True)
        session.post.return_value.json.return_value = {"text": "   "}
        transcriber = self.make_transcriber(session)

        with self.assertRaises(OpenAICompatibleTranscriptionError):
            transcriber.transcribe(self.audio_path)

    def test_transcribe_raises_on_missing_file(self) -> None:
        session = Mock()
        transcriber = self.make_transcriber(session)

        with self.assertRaises(FileNotFoundError):
            transcriber.transcribe(Path(self._tmpdir.name) / "missing.ogg")

        session.post.assert_not_called()

    def test_transcribe_works_with_openai_and_openrouter_responses(self) -> None:
        providers = [
            ("https://api.openai.com/v1", "whisper-1", "openai-secret"),
            ("https://openrouter.ai/api/v1", "openai/whisper-large-v3", "openrouter-secret"),
        ]

        for base_url, model, api_key in providers:
            with self.subTest(provider=base_url):
                session = Mock()
                session.post.return_value = Mock(status_code=200, ok=True)
                session.post.return_value.json.return_value = {"text": "hello world"}
                transcriber = OpenAICompatibleTranscriber(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    language="it",
                    timeout=60,
                )
                transcriber._session = session

                result = transcriber.transcribe(self.audio_path)

                self.assertEqual(result, "hello world")
                session.post.assert_called_once()
                _, kwargs = session.post.call_args
                self.assertEqual(kwargs["headers"], {"Authorization": f"Bearer {api_key}"})
                self.assertEqual(kwargs["data"], {"model": model, "language": "it"})


class AACRemuxTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        self.aac_path = self.tmp / "voice-message.aac"
        self.aac_path.write_bytes(b"\x00fake-aac")
        self.extensionless_path = self.tmp / "extensionless-attachment"
        self.extensionless_path.write_bytes(b"\x00fake-aac")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def make_transcriber(self, session: Mock) -> OpenAICompatibleTranscriber:
        transcriber = OpenAICompatibleTranscriber(
            base_url="https://api.openai.com/v1/",
            api_key="sk-test-secret-key",
            model="whisper-1",
            language="it",
            timeout=60,
        )
        transcriber._session = session
        return transcriber

    def successful_session(self) -> Mock:
        session = Mock()
        session.post.return_value = Mock(status_code=200, ok=True)
        session.post.return_value.json.return_value = {"text": "ciao mondo"}
        return session

    def fake_mkstemp(self, name: str) -> tuple[int, str]:
        path = self.tmp / name
        fd = os.open(str(path), os.O_CREAT | os.O_WRONLY)
        return fd, str(path)

    def test_is_raw_aac_detected_from_content_type_with_extensionless_path(self) -> None:
        self.assertTrue(is_raw_aac(self.extensionless_path, "audio/aac"))

    def test_is_raw_aac_detected_from_extension_when_content_type_missing(self) -> None:
        self.assertTrue(is_raw_aac(self.aac_path, ""))

    def test_is_not_raw_aac_for_other_audio(self) -> None:
        self.assertFalse(is_raw_aac(self.aac_path, "audio/ogg"))
        self.assertFalse(is_raw_aac(Path("voice.ogg"), ""))
        self.assertFalse(is_raw_aac(Path("voice.ogg"), "audio/ogg"))

    def test_raw_aac_is_remuxed_and_uploaded_as_m4a(self) -> None:
        session = self.successful_session()
        transcriber = self.make_transcriber(session)

        with (
            patch(
                "openai_compatible_transcriber.tempfile.mkstemp",
                side_effect=lambda suffix="": self.fake_mkstemp("remuxed.m4a"),
            ),
            patch(
                "openai_compatible_transcriber.subprocess.run",
                return_value=Mock(returncode=0, stderr=b""),
            ) as run,
        ):
            result = transcriber.transcribe(self.extensionless_path, content_type="audio/aac")

        self.assertEqual(result, "ciao mondo")

        run.assert_called_once()
        command = run.call_args.args[0]
        self.assertIn("-c:a", command)
        self.assertIn("copy", command)
        self.assertIn(str(self.extensionless_path), command)
        self.assertIn(str(self.tmp / "remuxed.m4a"), command)

        session.post.assert_called_once()
        _, kwargs = session.post.call_args
        self.assertEqual(kwargs["files"]["file"][0], "remuxed.m4a")
        self.assertEqual(kwargs["files"]["file"][2], "audio/mp4")

    def test_temp_file_cleanup_after_success(self) -> None:
        session = self.successful_session()
        transcriber = self.make_transcriber(session)

        with (
            patch(
                "openai_compatible_transcriber.tempfile.mkstemp",
                side_effect=lambda suffix="": self.fake_mkstemp("remuxed.m4a"),
            ),
            patch(
                "openai_compatible_transcriber.subprocess.run",
                return_value=Mock(returncode=0),
            ),
        ):
            transcriber.transcribe(self.aac_path, content_type="audio/aac")

        self.assertFalse((self.tmp / "remuxed.m4a").exists())

    def test_temp_file_cleanup_after_api_failure(self) -> None:
        session = Mock()
        session.post.side_effect = requests.exceptions.Timeout("timed out")
        transcriber = self.make_transcriber(session)

        with (
            patch(
                "openai_compatible_transcriber.tempfile.mkstemp",
                side_effect=lambda suffix="": self.fake_mkstemp("remuxed.m4a"),
            ),
            patch(
                "openai_compatible_transcriber.subprocess.run",
                return_value=Mock(returncode=0),
            ),
        ):
            with self.assertRaises(OpenAICompatibleTranscriptionError):
                transcriber.transcribe(self.aac_path, content_type="audio/aac")

        self.assertFalse((self.tmp / "remuxed.m4a").exists())

    def test_ffmpeg_failure_raises_without_secrets(self) -> None:
        session = self.successful_session()
        transcriber = self.make_transcriber(session)

        with (
            patch(
                "openai_compatible_transcriber.tempfile.mkstemp",
                side_effect=lambda suffix="": self.fake_mkstemp("remuxed.m4a"),
            ),
            patch(
                "openai_compatible_transcriber.subprocess.run",
                return_value=Mock(returncode=1),
            ),
        ):
            with self.assertRaises(OpenAICompatibleTranscriptionError) as ctx:
                transcriber.transcribe(self.aac_path, content_type="audio/aac")

        self.assertNotIn("sk-test-secret-key", str(ctx.exception))
        self.assertFalse((self.tmp / "remuxed.m4a").exists())
        session.post.assert_not_called()

    def test_non_aac_file_is_uploaded_unchanged(self) -> None:
        session = self.successful_session()
        transcriber = self.make_transcriber(session)
        ogg_path = self.tmp / "voice-message.ogg"
        ogg_path.write_bytes(b"\x00fake-ogg")

        with patch("openai_compatible_transcriber.subprocess.run") as run:
            result = transcriber.transcribe(ogg_path, content_type="audio/ogg")

        self.assertEqual(result, "ciao mondo")
        run.assert_not_called()
        session.post.assert_called_once()
        _, kwargs = session.post.call_args
        self.assertEqual(kwargs["files"]["file"][0], "voice-message.ogg")
        self.assertEqual(len(kwargs["files"]["file"]), 2)


if __name__ == "__main__":
    unittest.main()
