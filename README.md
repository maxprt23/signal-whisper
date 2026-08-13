# Signal Voice Transcription Bot

Docker service that listens to selected Signal groups, transcribes audio messages locally (faster-whisper) or via a remote OpenAI-compatible API, and replies to the original message in the same group.

Use a dedicated Signal number for the bot, not your personal one.

## Configure

```bash
cp .env.example .env
```

Required:

```env
SIGNAL_ACCOUNT=+10000000000
TARGET_GROUP_IDS=group_id_1,group_id_2
```

Optional (defaults shown):

```env
WHISPER_MODEL=small
WHISPER_COMPUTE_TYPE=int8
WHISPER_LANGUAGE=it
TRANSCRIBE_CONCURRENCY=1
```

`SIGNAL_ACCOUNT` is the bot's Signal number. `TARGET_GROUP_IDS` is a comma-separated allow-list; other groups are ignored. `WHISPER_MODEL` accepts any faster-whisper model name (e.g. `small`, `medium`, `large-v3`, `large-v3-turbo`) or a Hugging Face CTranslate2 repo ID. This setup is CPU-only.

## Transcription backends

`TRANSCRIPTION_MODE` selects the backend:

- `local` (default) — local faster-whisper model only.
- `openai_compatible` — remote OpenAI-compatible API only.
- `local_with_openai_fallback` — local first, remote only on failure.

Remote modes require:

```env
TRANSCRIPTION_MODE=openai_compatible
OPENAI_COMPATIBLE_BASE_URL=https://api.openai.com/v1
OPENAI_COMPATIBLE_API_KEY=sk-your-key
OPENAI_COMPATIBLE_MODEL=whisper-1
```

Audio is POSTed to `{BASE_URL}/audio/transcriptions`. Remote providers may store/charge for your audio. The API key is never logged.

## Register Signal

```bash
docker compose up -d signal-cli
docker compose logs -f signal-cli
```

If not registered, stop the daemon and register:

```bash
docker compose stop signal-cli
docker compose run --rm signal-cli -a +10000000000 register
docker compose run --rm signal-cli -a +10000000000 verify 123456
```

If Signal asks for a CAPTCHA, generate one at https://signalcaptchas.org/registration/generate.html and re-run register with `--captcha 'signalcaptcha://...'`.

## Find Group IDs

Add the bot to the group, send one message, then:

```bash
docker compose stop signal-cli
docker compose run --rm signal-cli -a +10000000000 receive
docker compose run --rm signal-cli -a +10000000000 listGroups
```

Copy the wanted `Id:` values into `TARGET_GROUP_IDS`.

## Start

```bash
docker compose up -d --build
docker compose logs -f transcriber-bot
```

With local transcription, first startup is slow while the Whisper model downloads.

## Migrate an existing registration

Registration lives in the `signal-data` volume. Copy `signal-data.tar.gz` from the working machine:

```bash
docker run --rm -v PROJECT_signal-data:/data -v "$PWD":/backup alpine tar czf /backup/signal-data.tar.gz -C /data .
```

On the new machine:

```bash
docker compose down
docker volume create PROJECT_signal-data
docker run --rm -v PROJECT_signal-data:/data -v "$PWD":/backup alpine sh -c "tar xzf /backup/signal-data.tar.gz -C /data"
docker compose up -d --build
```

Do not run `docker compose down -v` unless you want to delete the registration.
