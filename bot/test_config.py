import os
import unittest
from unittest.mock import patch

from config import Settings


BASE_ENV = {
    "SIGNAL_ACCOUNT": "+390000000000",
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


if __name__ == "__main__":
    unittest.main()
