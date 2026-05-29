import logging
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from threading import Thread
from time import sleep
from typing import Collection

from config import Settings
from signal_client import AudioAttachment, Quote, SignalClient
from transcriber import Transcriber


LOG = logging.getLogger(__name__)
HEALTH_CHECK_INTERVAL_SECONDS = 5
REPLY_PREFIX = "Trascrizione:"
WHISPER_DEVICE = "cpu"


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


def worker_loop(
    worker_id: int,
    settings: Settings,
    job_queue: Queue[AudioJob],
) -> None:
    signal_client = SignalClient(settings.signal_rpc_url, settings.signal_account)
    transcriber = Transcriber(
        model_name=settings.whisper_model,
        device=WHISPER_DEVICE,
        compute_type=settings.whisper_compute_type,
        language=settings.whisper_language,
    )

    while True:
        try:
            LOG.info(
                "Worker %s loading Whisper model=%s device=%s compute_type=%s",
                worker_id,
                settings.whisper_model,
                WHISPER_DEVICE,
                settings.whisper_compute_type,
            )
            transcriber.load()
            LOG.info("Worker %s Whisper model ready", worker_id)
            break
        except Exception:
            LOG.exception("Worker %s failed to load Whisper model; retrying", worker_id)
            sleep(HEALTH_CHECK_INTERVAL_SECONDS)

    while True:
        job = job_queue.get()
        try:
            LOG.info("Worker %s transcribing audio path=%s", worker_id, job.attachment.path)
            transcript = transcriber.transcribe(job.attachment.path)
            signal_client.send_group_message(job.group_id, f"{REPLY_PREFIX}\n{transcript}", quote=job.quote)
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
