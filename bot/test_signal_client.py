import unittest
from pathlib import Path

from signal_client import AudioAttachment, Quote, SignalEvent, parse_signal_event, should_process_audio_event


class SignalClientFilteringTests(unittest.TestCase):
    def test_parse_signal_event_accepts_event_stream_payload(self) -> None:
        event = parse_signal_event(
            {
                "envelope": {
                    "sourceNumber": "+391234567890",
                    "timestamp": 123456789,
                    "dataMessage": {
                        "groupInfo": {"groupId": "target-group"},
                        "timestamp": 123456789,
                        "attachments": [
                            {
                                "id": "voice-message.aac",
                                "contentType": "audio/aac",
                            }
                        ],
                    },
                },
                "account": "+390000000000",
            }
        )

        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.group_id, "target-group")
        self.assertEqual(event.sender, "+391234567890")
        self.assertEqual(
            event.attachments,
            (
                AudioAttachment(
                    path=Path("/var/lib/signal-cli/.local/share/signal-cli/attachments/voice-message.aac"),
                    content_type="audio/aac",
                ),
            ),
        )
        self.assertEqual(
            event.quote,
            Quote(timestamp=123456789, author="+391234567890", attachment_content_type="audio/aac"),
        )

    def test_parse_signal_event_uses_source_uuid_for_quote_author_when_number_is_hidden(self) -> None:
        event = parse_signal_event(
            {
                "envelope": {
                    "sourceUuid": "sender-uuid",
                    "timestamp": 123456789,
                    "dataMessage": {
                        "groupInfo": {"groupId": "target-group"},
                        "timestamp": 123456789,
                        "attachments": [
                            {
                                "id": "voice-message.aac",
                                "contentType": "audio/aac",
                            }
                        ],
                    },
                }
            }
        )

        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.sender, "sender-uuid")
        self.assertEqual(
            event.quote,
            Quote(timestamp=123456789, author="sender-uuid", attachment_content_type="audio/aac"),
        )

    def test_parse_signal_event_keeps_audio_attachments(self) -> None:
        event = parse_signal_event(
            {
                "envelope": {
                    "sourceNumber": "+391234567890",
                    "dataMessage": {
                        "groupInfo": {"groupId": "target-group"},
                        "attachments": [
                            {
                                "filename": "/tmp/voice-message.aac",
                                "contentType": "audio/aac",
                            }
                        ],
                    },
                }
            }
        )

        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.group_id, "target-group")
        self.assertEqual(event.sender, "+391234567890")
        self.assertEqual(
            event.attachments,
            (AudioAttachment(path=Path("/tmp/voice-message.aac"), content_type="audio/aac"),),
        )

    def test_parse_signal_event_ignores_non_audio_attachments(self) -> None:
        event = parse_signal_event(
            {
                "envelope": {
                    "sourceNumber": "+391234567890",
                    "dataMessage": {
                        "groupInfo": {"groupId": "target-group"},
                        "attachments": [
                            {
                                "filename": "/tmp/photo.jpg",
                                "contentType": "image/jpeg",
                            }
                        ],
                    },
                }
            }
        )

        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.attachments, ())
        self.assertIsNone(event.quote)

    def test_should_process_audio_event_accepts_one_allowed_group(self) -> None:
        event = SignalEvent(
            group_id="target-group",
            sender="+391234567890",
            attachments=(AudioAttachment(path=Path("/tmp/voice.ogg"), content_type="audio/ogg"),),
            quote=None,
        )

        self.assertTrue(should_process_audio_event(event, {"target-group"}, "+390000000000"))

    def test_should_process_audio_event_accepts_multiple_allowed_groups(self) -> None:
        event = SignalEvent(
            group_id="second-group",
            sender="+391234567890",
            attachments=(AudioAttachment(path=Path("/tmp/voice.ogg"), content_type="audio/ogg"),),
            quote=None,
        )

        self.assertTrue(should_process_audio_event(event, {"first-group", "second-group"}, "+390000000000"))

    def test_should_process_audio_event_ignores_non_allowed_group(self) -> None:
        event = SignalEvent(
            group_id="target-group",
            sender="+391234567890",
            attachments=(AudioAttachment(path=Path("/tmp/voice.ogg"), content_type="audio/ogg"),),
            quote=None,
        )

        self.assertFalse(should_process_audio_event(event, {"other-group"}, "+390000000000"))

    def test_should_process_audio_event_requires_audio_and_non_bot_sender(self) -> None:
        event = SignalEvent(
            group_id="target-group",
            sender="+391234567890",
            attachments=(AudioAttachment(path=Path("/tmp/voice.ogg"), content_type="audio/ogg"),),
            quote=None,
        )

        self.assertFalse(should_process_audio_event(event, {"target-group"}, "+39 123 456 7890"))
        self.assertFalse(
            should_process_audio_event(
                SignalEvent(group_id="target-group", sender="+391234567890", attachments=(), quote=None),
                {"target-group"},
                "+390000000000",
            )
        )

    def test_should_process_audio_event_ignores_empty_allowed_groups(self) -> None:
        event = SignalEvent(
            group_id="target-group",
            sender="+391234567890",
            attachments=(AudioAttachment(path=Path("/tmp/voice.ogg"), content_type="audio/ogg"),),
            quote=None,
        )

        self.assertFalse(should_process_audio_event(event, set(), "+390000000000"))


if __name__ == "__main__":
    unittest.main()
