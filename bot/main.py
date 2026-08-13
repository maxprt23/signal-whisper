import logging
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from threading import Thread
from time import sleep
from typing import Collection

from config import Settings
from openai_compatible_transcriber import OpenAICompatibleTranscriber
from signal_client import AudioAttachment, Quote, SignalClient
from transcriber import Transcriber


LOG = logging.getLogger(__name__)
HEALTH_CHECK_INTERVAL_SECONDS = 5
REPLY_PREFIX = "Trascrizione:"
WHISPER_DEVICE = "cpu"

TRANSCRIPTION_MODE_LOCAL = "local"
TRANSCRIPTION_MODE_OPENAI_COMPATIBLE = "openai_compatible"
TRANSCRIPTION_MODE_FALLBACK = "local_with_openai_fallback"
TRANSCRIPTION_MODES = frozenset(
    {
        TRANSCRIPTION_MODE_LOCAL,
        TRANSCRIPTION_MODE_OPENAI_COMPATIBLE,
        TRANSCRIPTION_MODE_FALLBACK,
    }
)


@dataclass(frozen=True)
class AudioJob:
    group_id: str
    attachment: AudioAttachment
    quote: Quote | None


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def wait_for_signal(signal_client: SignalClient) -> None:
    while not signal_client.check():
        LOG.info("Waiting for signal-cli JSON-RPC health check")
        sleep(HEALTH_CHECK_INTERVAL_SECONDS)

    LOG.info("signal-cli JSON-RPC health check passed")


def enqueue_audio_jobs(
    signal_client: SignalClient,
    target_group_ids: Collection[str],
    job_queue: Queue[AudioJob],
) -> None:
    for event in signal_client.audio_events(target_group_ids):
        for attachment in event.attachments:
            job_queue.put(AudioJob(group_id=event.group_id, attachment=attachment, quote=event.quote))
            LOG.info("Queued audio attachment from group=%s path=%s", event.group_id, attachment.path)


def validate_transcription_mode(mode: str) -> None:
    if mode not in TRANSCRIPTION_MODES:
        raise ValueError(f"Unknown transcription mode: {mode}")


def build_transcribers(
    settings: Settings,
) -> tuple[Transcriber | None, OpenAICompatibleTranscriber | None]:
    mode = settings.transcription_mode

    validate_transcription_mode(mode)

    local = None
    if mode in (TRANSCRIPTION_MODE_LOCAL, TRANSCRIPTION_MODE_FALLBACK):
        local = Transcriber(
            model_name=settings.whisper_model,
            device=WHISPER_DEVICE,
            compute_type=settings.whisper_compute_type,
            language=settings.whisper_language,
        )

    remote = None
    if mode in (TRANSCRIPTION_MODE_OPENAI_COMPATIBLE, TRANSCRIPTION_MODE_FALLBACK):
        remote = OpenAICompatibleTranscriber(
            base_url=settings.openai_compatible_base_url,
            api_key=settings.openai_compatible_api_key,
            model=settings.openai_compatible_model,
            language=settings.whisper_language,
            timeout=settings.openai_compatible_timeout_seconds,
        )

    return local, remote


def load_backends(
    worker_id: int,
    settings: Settings,
    local_transcriber: Transcriber | None,
    remote_transcriber: OpenAICompatibleTranscriber | None,
) -> list[Transcriber | OpenAICompatibleTranscriber]:
    mode = settings.transcription_mode

    if mode == TRANSCRIPTION_MODE_OPENAI_COMPATIBLE:
        assert remote_transcriber is not None
        remote_transcriber.load()
        return [remote_transcriber]

    if mode == TRANSCRIPTION_MODE_FALLBACK:
        assert local_transcriber is not None
        assert remote_transcriber is not None
        backends: list[Transcriber | OpenAICompatibleTranscriber] = []
        try:
            local_transcriber.load()
            backends.append(local_transcriber)
        except Exception:
            LOG.exception(
                "Worker %s failed to load local Whisper model; using remote transcriber",
                worker_id,
            )
        remote_transcriber.load()
        backends.append(remote_transcriber)
        return backends

    assert local_transcriber is not None
    while True:
        try:
            LOG.info(
                "Worker %s loading Whisper model=%s device=%s compute_type=%s",
                worker_id,
                settings.whisper_model,
                WHISPER_DEVICE,
                settings.whisper_compute_type,
            )
            local_transcriber.load()
            LOG.info("Worker %s Whisper model ready", worker_id)
            return [local_transcriber]
        except Exception:
            LOG.exception("Worker %s failed to load Whisper model; retrying", worker_id)
            sleep(HEALTH_CHECK_INTERVAL_SECONDS)


def transcribe_with_backends(
    worker_id: int,
    backends: list[Transcriber | OpenAICompatibleTranscriber],
    audio_path: Path,
    content_type: str,
) -> str | None:
    for backend in backends:
        backend_name = type(backend).__name__
        try:
            transcript = backend.transcribe(audio_path, content_type=content_type)
            LOG.info("Worker %s transcription succeeded via backend=%s", worker_id, backend_name)
            return transcript
        except Exception:
            LOG.exception("Worker %s transcription failed via backend=%s", worker_id, backend_name)

    return None


def worker_loop(
    worker_id: int,
    settings: Settings,
    job_queue: Queue[AudioJob],
) -> None:
    signal_client = SignalClient(settings.signal_rpc_url, settings.signal_account)
    local_transcriber, remote_transcriber = build_transcribers(settings)
    backends = load_backends(worker_id, settings, local_transcriber, remote_transcriber)

    while True:
        job = job_queue.get()
        try:
            transcript = transcribe_with_backends(
                worker_id,
                backends,
                job.attachment.path,
                job.attachment.content_type,
            )
            if transcript is None:
                LOG.warning(
                    "Worker %s no backend could transcribe audio path=%s",
                    worker_id,
                    job.attachment.path,
                )
            else:
                signal_client.send_group_message(
                    job.group_id,
                    f"{REPLY_PREFIX}\n{transcript}",
                    quote=job.quote,
                )
                LOG.info("Worker %s sent transcript for path=%s", worker_id, job.attachment.path)
        except Exception:
            LOG.exception("Worker %s failed to process audio path=%s", worker_id, job.attachment.path)
        finally:
            cleanup_audio_file(job.attachment.path)
            job_queue.task_done()


def cleanup_audio_file(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        LOG.exception("Failed to delete temporary audio file: %s", path)


def start_workers(
    settings: Settings,
    job_queue: Queue[AudioJob],
) -> list[Thread]:
    workers: list[Thread] = []
    for worker_id in range(1, settings.transcribe_concurrency + 1):
        worker = Thread(
            target=worker_loop,
            args=(worker_id, settings, job_queue),
            name=f"transcriber-worker-{worker_id}",
            daemon=True,
        )
        worker.start()
        workers.append(worker)

    LOG.info("Started %s transcription worker(s)", len(workers))
    return workers


def main() -> None:
    configure_logging()
    settings = Settings.from_env()
    validate_transcription_mode(settings.transcription_mode)
    LOG.info("Signal transcription bot starting")
    LOG.info(
        "Configured account=%s rpc_url=%s target_group_configured=%s whisper_model=%s",
        settings.signal_account,
        settings.signal_rpc_url,
        bool(settings.target_group_ids),
        settings.whisper_model,
    )

    signal_client = SignalClient(settings.signal_rpc_url, settings.signal_account)
    wait_for_signal(signal_client)

    job_queue: Queue[AudioJob] = Queue()
    start_workers(settings, job_queue)

    while True:
        try:
            enqueue_audio_jobs(signal_client, settings.target_group_ids, job_queue)
            LOG.warning("Signal event stream ended; reconnecting")
        except Exception:
            LOG.exception("Signal event stream failed; reconnecting")

        sleep(HEALTH_CHECK_INTERVAL_SECONDS)
        wait_for_signal(signal_client)


if __name__ == "__main__":
    main()
