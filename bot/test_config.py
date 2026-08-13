import os
import unittest
from unittest.mock import patch

from config import Settings


BASE_ENV = {
    "SIGNAL_ACCOUNT": "+390000000000",
}

REMOTE_ENV = {
    "OPENAI_COMPATIBLE_BASE_URL": "https://api.openai.com/v1",
    "OPENAI_COMPATIBLE_API_KEY": "sk-test",
    "OPENAI_COMPATIBLE_MODEL": "whisper-1",
}


class SettingsTests(unittest.TestCase):
    def test_from_env_reads_one_allowed_group(self) -> None:
        with patch.dict(os.environ, {**BASE_ENV, "TARGET_GROUP_IDS": "target-group"}, clear=True):
            settings = Settings.from_env()

        self.assertEqual(settings.target_group_ids, frozenset({"target-group"}))

    def test_from_env_reads_multiple_allowed_groups(self) -> None:
        with patch.dict(
            os.environ,
            {**BASE_ENV, "TARGET_GROUP_IDS": " first-group,second-group , , third-group "},
            clear=True,
        ):
            settings = Settings.from_env()

        self.assertEqual(settings.target_group_ids, frozenset({"first-group", "second-group", "third-group"}))

    def test_from_env_requires_allowed_group_configuration(self) -> None:
        with patch.dict(os.environ, BASE_ENV, clear=True):
            with self.assertRaisesRegex(ValueError, "TARGET_GROUP_IDS"):
                Settings.from_env()

    def test_from_env_rejects_empty_allowed_group_configuration(self) -> None:
        with patch.dict(os.environ, {**BASE_ENV, "TARGET_GROUP_IDS": " , "}, clear=True):
            with self.assertRaisesRegex(ValueError, "TARGET_GROUP_IDS"):
                Settings.from_env()

    def test_from_env_rejects_unknown_transcription_mode(self) -> None:
        with patch.dict(
            os.environ,
            {**BASE_ENV, "TARGET_GROUP_IDS": "target-group", "TRANSCRIPTION_MODE": "bogus"},
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "bogus"):
                Settings.from_env()

    def test_direct_construction_rejects_unknown_transcription_mode(self) -> None:
        with self.assertRaisesRegex(ValueError, "bogus"):
            Settings(
                signal_account="+390000000000",
                signal_rpc_url="http://signal-cli:8080/api/v1",
                target_group_ids=frozenset({"target-group"}),
                whisper_model="small",
                whisper_compute_type="int8",
                whisper_language="it",
                transcribe_concurrency=1,
                transcription_mode="bogus",
            )

    def test_from_env_defaults_to_local_mode_and_remote_defaults(self) -> None:
        with patch.dict(os.environ, {**BASE_ENV, "TARGET_GROUP_IDS": "target-group"}, clear=True):
            settings = Settings.from_env()

        self.assertEqual(settings.signal_rpc_url, "http://signal-cli:8080/api/v1")
        self.assertEqual(settings.whisper_model, "small")
        self.assertEqual(settings.whisper_compute_type, "int8")
        self.assertEqual(settings.whisper_language, "it")
        self.assertEqual(settings.transcribe_concurrency, 1)
        self.assertEqual(settings.transcription_mode, "local")
        self.assertEqual(settings.openai_compatible_base_url, "")
        self.assertEqual(settings.openai_compatible_api_key, "")
        self.assertEqual(settings.openai_compatible_model, "")
        self.assertEqual(settings.openai_compatible_timeout_seconds, 60)

    def test_from_env_openai_compatible_mode(self) -> None:
        with patch.dict(
            os.environ,
            {
                **BASE_ENV,
                "TARGET_GROUP_IDS": "target-group",
                "TRANSCRIPTION_MODE": "openai_compatible",
                **REMOTE_ENV,
            },
            clear=True,
        ):
            settings = Settings.from_env()

        self.assertEqual(settings.transcription_mode, "openai_compatible")
        self.assertEqual(settings.openai_compatible_base_url, "https://api.openai.com/v1")
        self.assertEqual(settings.openai_compatible_api_key, "sk-test")
        self.assertEqual(settings.openai_compatible_model, "whisper-1")

    def test_from_env_fallback_mode(self) -> None:
        with patch.dict(
            os.environ,
            {
                **BASE_ENV,
                "TARGET_GROUP_IDS": "target-group",
                "TRANSCRIPTION_MODE": "local_with_openai_fallback",
                **REMOTE_ENV,
            },
            clear=True,
        ):
            settings = Settings.from_env()

        self.assertEqual(settings.transcription_mode, "local_with_openai_fallback")
        self.assertEqual(settings.openai_compatible_model, "whisper-1")

    def test_from_env_openai_compatible_requires_base_url(self) -> None:
        with patch.dict(
            os.environ,
            {
                **BASE_ENV,
                "TARGET_GROUP_IDS": "target-group",
                "TRANSCRIPTION_MODE": "openai_compatible",
                "OPENAI_COMPATIBLE_API_KEY": "sk-test",
                "OPENAI_COMPATIBLE_MODEL": "whisper-1",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "OPENAI_COMPATIBLE_BASE_URL"):
                Settings.from_env()

    def test_from_env_openai_compatible_requires_api_key(self) -> None:
        with patch.dict(
            os.environ,
            {
                **BASE_ENV,
                "TARGET_GROUP_IDS": "target-group",
                "TRANSCRIPTION_MODE": "openai_compatible",
                "OPENAI_COMPATIBLE_BASE_URL": "https://api.openai.com/v1",
                "OPENAI_COMPATIBLE_MODEL": "whisper-1",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "OPENAI_COMPATIBLE_API_KEY"):
                Settings.from_env()

    def test_from_env_openai_compatible_requires_model(self) -> None:
        with patch.dict(
            os.environ,
            {
                **BASE_ENV,
                "TARGET_GROUP_IDS": "target-group",
                "TRANSCRIPTION_MODE": "openai_compatible",
                "OPENAI_COMPATIBLE_BASE_URL": "https://api.openai.com/v1",
                "OPENAI_COMPATIBLE_API_KEY": "sk-test",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "OPENAI_COMPATIBLE_MODEL"):
                Settings.from_env()

    def test_from_env_fallback_requires_remote_settings(self) -> None:
        with patch.dict(
            os.environ,
            {
                **BASE_ENV,
                "TARGET_GROUP_IDS": "target-group",
                "TRANSCRIPTION_MODE": "local_with_openai_fallback",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "OPENAI_COMPATIBLE_BASE_URL"):
                Settings.from_env()

    def test_direct_construction_remote_mode_requires_remote_settings(self) -> None:
        with self.assertRaisesRegex(ValueError, "OPENAI_COMPATIBLE_BASE_URL"):
            Settings(
                signal_account="+390000000000",
                signal_rpc_url="http://signal-cli:8080/api/v1",
                target_group_ids=frozenset({"target-group"}),
                whisper_model="small",
                whisper_compute_type="int8",
                whisper_language="it",
                transcribe_concurrency=1,
                transcription_mode="openai_compatible",
            )

    def test_from_env_rejects_non_numeric_timeout(self) -> None:
        with patch.dict(
            os.environ,
            {
                **BASE_ENV,
                "TARGET_GROUP_IDS": "target-group",
                "TRANSCRIPTION_MODE": "openai_compatible",
                **REMOTE_ENV,
                "OPENAI_COMPATIBLE_TIMEOUT_SECONDS": "abc",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "OPENAI_COMPATIBLE_TIMEOUT_SECONDS"):
                Settings.from_env()

    def test_from_env_rejects_non_positive_timeout(self) -> None:
        with patch.dict(
            os.environ,
            {
                **BASE_ENV,
                "TARGET_GROUP_IDS": "target-group",
                "TRANSCRIPTION_MODE": "openai_compatible",
                **REMOTE_ENV,
                "OPENAI_COMPATIBLE_TIMEOUT_SECONDS": "0",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "OPENAI_COMPATIBLE_TIMEOUT_SECONDS"):
                Settings.from_env()


if __name__ == "__main__":
    unittest.main()
