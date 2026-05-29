import unittest
from pathlib import Path
from queue import Queue
from unittest.mock import Mock, patch

from config import Settings
from main import AudioJob, worker_loop
from signal_client import AudioAttachment, Quote


class WorkerStartupTests(unittest.TestCase):
    def test_worker_retries_model_load_before_consuming_jobs(self) -> None:
        settings = Settings(
            signal_account="+390000000000",
            signal_rpc_url="http://signal-cli:8080/api/v1",
            target_group_ids=frozenset({"target-group"}),
            whisper_model="small",
            whisper_compute_type="int8",
            whisper_language="it",
            transcribe_concurrency=1,
        )
        job_queue: Queue[AudioJob] = Queue()
        job_queue.put(
            AudioJob(
                group_id="target-group",
                attachment=AudioAttachment(path=Path("/tmp/audio.ogg"), content_type="audio/ogg"),
                quote=Quote(timestamp=123456789, author="+391234567890", attachment_content_type="audio/ogg"),
            )
        )

        transcriber = Mock()
        transcriber.load.side_effect = (RuntimeError("download failed"), None)
        transcriber.transcribe.return_value = "ciao"

        with (
            patch("main.SignalClient") as signal_client_class,
            patch("main.Transcriber", return_value=transcriber),
            patch("main.sleep") as sleep,
            patch("main.cleanup_audio_file") as cleanup_audio_file,
            patch("main.LOG"),
        ):
            signal_client = signal_client_class.return_value
            signal_client.send_group_message.side_effect = SystemExit

            with self.assertRaises(SystemExit):
                worker_loop(worker_id=1, settings=settings, job_queue=job_queue)

        self.assertEqual(transcriber.load.call_count, 2)
        sleep.assert_called_once_with(5)
        transcriber.transcribe.assert_called_once_with(Path("/tmp/audio.ogg"))
        signal_client.send_group_message.assert_called_once_with(
            "target-group",
            "Trascrizione:\nciao",
            quote=Quote(timestamp=123456789, author="+391234567890", attachment_content_type="audio/ogg"),
        )
        cleanup_audio_file.assert_called_once_with(Path("/tmp/audio.ogg"))
        self.assertEqual(job_queue.unfinished_tasks, 0)

    def test_worker_replies_to_each_job_source_group(self) -> None:
        settings = Settings(
            signal_account="+390000000000",
            signal_rpc_url="http://signal-cli:8080/api/v1",
            target_group_ids=frozenset({"group-a", "group-b"}),
            whisper_model="small",
            whisper_compute_type="int8",
            whisper_language="it",
            transcribe_concurrency=1,
        )
        job_queue: Queue[AudioJob] = Queue()
        job_queue.put(
            AudioJob(
                group_id="group-a",
                attachment=AudioAttachment(path=Path("/tmp/group-a.ogg"), content_type="audio/ogg"),
                quote=Quote(timestamp=111, author="+391111111111", attachment_content_type="audio/ogg"),
            )
        )
        job_queue.put(
            AudioJob(
                group_id="group-b",
                attachment=AudioAttachment(path=Path("/tmp/group-b.ogg"), content_type="audio/ogg"),
                quote=Quote(timestamp=222, author="+392222222222", attachment_content_type="audio/ogg"),
            )
        )

        transcriber = Mock()
        transcriber.transcribe.side_effect = ("transcript a", "transcript b")

        with (
            patch("main.SignalClient") as signal_client_class,
            patch("main.Transcriber", return_value=transcriber),
            patch("main.cleanup_audio_file") as cleanup_audio_file,
            patch("main.LOG"),
        ):
            signal_client = signal_client_class.return_value
            signal_client.send_group_message.side_effect = (None, SystemExit)

            with self.assertRaises(SystemExit):
                worker_loop(worker_id=1, settings=settings, job_queue=job_queue)

        signal_client.send_group_message.assert_any_call(
            "group-a",
            "Trascrizione:\ntranscript a",
            quote=Quote(timestamp=111, author="+391111111111", attachment_content_type="audio/ogg"),
        )
        signal_client.send_group_message.assert_any_call(
            "group-b",
            "Trascrizione:\ntranscript b",
            quote=Quote(timestamp=222, author="+392222222222", attachment_content_type="audio/ogg"),
        )
        self.assertEqual(signal_client.send_group_message.call_count, 2)
        cleanup_audio_file.assert_any_call(Path("/tmp/group-a.ogg"))
        cleanup_audio_file.assert_any_call(Path("/tmp/group-b.ogg"))
        self.assertEqual(job_queue.unfinished_tasks, 0)


if __name__ == "__main__":
    unittest.main()
