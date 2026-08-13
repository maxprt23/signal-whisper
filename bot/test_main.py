import unittest
from pathlib import Path
from queue import Queue
from unittest.mock import Mock, patch

from config import Settings
from main import AudioJob, build_transcribers, main, validate_transcription_mode, worker_loop
from signal_client import AudioAttachment, Quote


def make_settings(mode: str) -> Settings:
    return Settings(
        signal_account="+390000000000",
        signal_rpc_url="http://signal-cli:8080/api/v1",
        target_group_ids=frozenset({"target-group"}),
        whisper_model="small",
        whisper_compute_type="int8",
        whisper_language="it",
        transcribe_concurrency=1,
        transcription_mode=mode,
        openai_compatible_base_url="https://api.openai.com/v1",
        openai_compatible_api_key="sk-test-secret-key",
        openai_compatible_model="whisper-1",
        openai_compatible_timeout_seconds=60,
    )


def make_settings_with_bogus_mode() -> Settings:
    settings = make_settings("local")
    object.__setattr__(settings, "transcription_mode", "bogus")
    return settings


def make_job(path: str = "/tmp/audio.ogg") -> AudioJob:
    return AudioJob(
        group_id="target-group",
        attachment=AudioAttachment(path=Path(path), content_type="audio/ogg"),
        quote=Quote(timestamp=123456789, author="+391234567890", attachment_content_type="audio/ogg"),
    )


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
        transcriber.transcribe.assert_called_once_with(Path("/tmp/audio.ogg"), content_type="audio/ogg")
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


class BackendSelectionTests(unittest.TestCase):
    def test_build_transcribers_local_mode_only_builds_local(self) -> None:
        settings = make_settings("local")
        local = Mock()
        remote = Mock()

        with (
            patch("main.Transcriber", return_value=local) as local_class,
            patch("main.OpenAICompatibleTranscriber", return_value=remote) as remote_class,
        ):
            built_local, built_remote = build_transcribers(settings)

        self.assertIs(built_local, local)
        self.assertIsNone(built_remote)
        local_class.assert_called_once()
        remote_class.assert_not_called()

    def test_build_transcribers_openai_compatible_mode_only_builds_remote(self) -> None:
        settings = make_settings("openai_compatible")
        local = Mock()
        remote = Mock()

        with (
            patch("main.Transcriber", return_value=local) as local_class,
            patch("main.OpenAICompatibleTranscriber", return_value=remote) as remote_class,
        ):
            built_local, built_remote = build_transcribers(settings)

        self.assertIsNone(built_local)
        self.assertIs(built_remote, remote)
        local_class.assert_not_called()
        remote_class.assert_called_once()

    def test_build_transcribers_fallback_mode_builds_both(self) -> None:
        settings = make_settings("local_with_openai_fallback")
        local = Mock()
        remote = Mock()

        with (
            patch("main.Transcriber", return_value=local) as local_class,
            patch("main.OpenAICompatibleTranscriber", return_value=remote) as remote_class,
        ):
            built_local, built_remote = build_transcribers(settings)

        self.assertIs(built_local, local)
        self.assertIs(built_remote, remote)
        local_class.assert_called_once()
        remote_class.assert_called_once()

    def test_build_transcribers_passes_remote_settings(self) -> None:
        settings = make_settings("openai_compatible")

        with (
            patch("main.Transcriber") as local_class,
            patch("main.OpenAICompatibleTranscriber") as remote_class,
        ):
            build_transcribers(settings)

        local_class.assert_not_called()
        remote_class.assert_called_once_with(
            base_url="https://api.openai.com/v1",
            api_key="sk-test-secret-key",
            model="whisper-1",
            language="it",
            timeout=60,
        )

    def test_build_transcribers_rejects_unknown_mode(self) -> None:
        settings = make_settings_with_bogus_mode()

        with self.assertRaisesRegex(ValueError, "bogus"):
            build_transcribers(settings)

    def test_validate_transcription_mode_accepts_known_modes(self) -> None:
        for mode in ("local", "openai_compatible", "local_with_openai_fallback"):
            with self.subTest(mode=mode):
                validate_transcription_mode(mode)

    def test_main_rejects_unknown_mode_before_starting_workers(self) -> None:
        settings = make_settings_with_bogus_mode()

        with (
            patch("main.configure_logging"),
            patch("main.Settings.from_env", return_value=settings),
            patch("main.wait_for_signal"),
            patch("main.start_workers") as start_workers,
        ):
            with self.assertRaisesRegex(ValueError, "bogus"):
                main()

        start_workers.assert_not_called()


class WorkerFallbackTests(unittest.TestCase):
    def test_openai_compatible_mode_never_loads_local_model(self) -> None:
        settings = make_settings("openai_compatible")
        job_queue: Queue[AudioJob] = Queue()
        job_queue.put(make_job())

        local = Mock()
        remote = Mock()
        remote.transcribe.return_value = "remoto"

        with (
            patch("main.SignalClient") as signal_client_class,
            patch("main.Transcriber", return_value=local) as local_class,
            patch("main.OpenAICompatibleTranscriber", return_value=remote) as remote_class,
            patch("main.cleanup_audio_file") as cleanup_audio_file,
            patch("main.LOG"),
        ):
            signal_client = signal_client_class.return_value
            signal_client.send_group_message.side_effect = SystemExit

            with self.assertRaises(SystemExit):
                worker_loop(worker_id=1, settings=settings, job_queue=job_queue)

        local_class.assert_not_called()
        local.load.assert_not_called()
        local.transcribe.assert_not_called()
        remote.load.assert_called_once()
        remote.transcribe.assert_called_once_with(Path("/tmp/audio.ogg"), content_type="audio/ogg")
        signal_client.send_group_message.assert_called_once_with(
            "target-group",
            "Trascrizione:\nremoto",
            quote=Quote(timestamp=123456789, author="+391234567890", attachment_content_type="audio/ogg"),
        )
        cleanup_audio_file.assert_called_once_with(Path("/tmp/audio.ogg"))

    def test_fallback_local_success_makes_no_remote_request(self) -> None:
        settings = make_settings("local_with_openai_fallback")
        job_queue: Queue[AudioJob] = Queue()
        job_queue.put(make_job())

        local = Mock()
        local.transcribe.return_value = "ciao"
        remote = Mock()
        remote.transcribe.return_value = "remoto"

        with (
            patch("main.SignalClient") as signal_client_class,
            patch("main.Transcriber", return_value=local),
            patch("main.OpenAICompatibleTranscriber", return_value=remote),
            patch("main.cleanup_audio_file") as cleanup_audio_file,
            patch("main.LOG"),
        ):
            signal_client = signal_client_class.return_value
            signal_client.send_group_message.side_effect = SystemExit

            with self.assertRaises(SystemExit):
                worker_loop(worker_id=1, settings=settings, job_queue=job_queue)

        local.load.assert_called_once()
        remote.load.assert_called_once()
        local.transcribe.assert_called_once_with(Path("/tmp/audio.ogg"), content_type="audio/ogg")
        remote.transcribe.assert_not_called()
        signal_client.send_group_message.assert_called_once_with(
            "target-group",
            "Trascrizione:\nciao",
            quote=Quote(timestamp=123456789, author="+391234567890", attachment_content_type="audio/ogg"),
        )
        cleanup_audio_file.assert_called_once_with(Path("/tmp/audio.ogg"))

    def test_fallback_local_transcription_failure_uses_remote(self) -> None:
        settings = make_settings("local_with_openai_fallback")
        job_queue: Queue[AudioJob] = Queue()
        job_queue.put(make_job())

        local = Mock()
        local.transcribe.side_effect = RuntimeError("local transcription failed")
        remote = Mock()
        remote.transcribe.return_value = "remoto"

        with (
            patch("main.SignalClient") as signal_client_class,
            patch("main.Transcriber", return_value=local),
            patch("main.OpenAICompatibleTranscriber", return_value=remote),
            patch("main.cleanup_audio_file") as cleanup_audio_file,
            patch("main.LOG"),
        ):
            signal_client = signal_client_class.return_value
            signal_client.send_group_message.side_effect = SystemExit

            with self.assertRaises(SystemExit):
                worker_loop(worker_id=1, settings=settings, job_queue=job_queue)

        local.transcribe.assert_called_once_with(Path("/tmp/audio.ogg"), content_type="audio/ogg")
        remote.transcribe.assert_called_once_with(Path("/tmp/audio.ogg"), content_type="audio/ogg")
        signal_client.send_group_message.assert_called_once_with(
            "target-group",
            "Trascrizione:\nremoto",
            quote=Quote(timestamp=123456789, author="+391234567890", attachment_content_type="audio/ogg"),
        )
        cleanup_audio_file.assert_called_once_with(Path("/tmp/audio.ogg"))

    def test_fallback_local_load_failure_uses_remote(self) -> None:
        settings = make_settings("local_with_openai_fallback")
        job_queue: Queue[AudioJob] = Queue()
        job_queue.put(make_job())

        local = Mock()
        local.load.side_effect = RuntimeError("model download failed")
        remote = Mock()
        remote.transcribe.return_value = "remoto"

        with (
            patch("main.SignalClient") as signal_client_class,
            patch("main.Transcriber", return_value=local),
            patch("main.OpenAICompatibleTranscriber", return_value=remote),
            patch("main.cleanup_audio_file") as cleanup_audio_file,
            patch("main.LOG"),
        ):
            signal_client = signal_client_class.return_value
            signal_client.send_group_message.side_effect = SystemExit

            with self.assertRaises(SystemExit):
                worker_loop(worker_id=1, settings=settings, job_queue=job_queue)

        local.load.assert_called_once()
        local.transcribe.assert_not_called()
        remote.transcribe.assert_called_once_with(Path("/tmp/audio.ogg"), content_type="audio/ogg")
        signal_client.send_group_message.assert_called_once_with(
            "target-group",
            "Trascrizione:\nremoto",
            quote=Quote(timestamp=123456789, author="+391234567890", attachment_content_type="audio/ogg"),
        )
        cleanup_audio_file.assert_called_once_with(Path("/tmp/audio.ogg"))

    def test_fallback_both_backends_fail_sends_no_reply(self) -> None:
        settings = make_settings("local_with_openai_fallback")
        job_queue: Queue[AudioJob] = Queue()
        job_queue.put(make_job())

        local = Mock()
        local.transcribe.side_effect = RuntimeError("local failed")
        remote = Mock()
        remote.transcribe.side_effect = RuntimeError("remote failed")

        with (
            patch("main.SignalClient") as signal_client_class,
            patch("main.Transcriber", return_value=local),
            patch("main.OpenAICompatibleTranscriber", return_value=remote),
            patch("main.cleanup_audio_file") as cleanup_audio_file,
            patch("main.LOG"),
        ):
            signal_client = signal_client_class.return_value
            cleanup_audio_file.side_effect = SystemExit

            with self.assertRaises(SystemExit):
                worker_loop(worker_id=1, settings=settings, job_queue=job_queue)

        local.transcribe.assert_called_once_with(Path("/tmp/audio.ogg"), content_type="audio/ogg")
        remote.transcribe.assert_called_once_with(Path("/tmp/audio.ogg"), content_type="audio/ogg")
        signal_client.send_group_message.assert_not_called()
        cleanup_audio_file.assert_called_once_with(Path("/tmp/audio.ogg"))


if __name__ == "__main__":
    unittest.main()
