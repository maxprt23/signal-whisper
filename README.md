# Signal Voice Transcription Bot

Docker service that listens to selected Signal groups, transcribes voice/audio messages with faster-whisper, replies to the original audio message in the same group, and removes temporary audio files after processing.

Use a dedicated Signal account/number for the bot. Do not use your personal Signal number unless you are comfortable running it as an automated bot account.

## Configure

Copy the example environment file:

```bash
cp .env.example .env
```

Set at least:

```env
SIGNAL_ACCOUNT=+10000000000
TARGET_GROUP_IDS=group_id_1,group_id_2
WHISPER_MODEL=large-v3-turbo
WHISPER_COMPUTE_TYPE=int8
WHISPER_LANGUAGE=it
TRANSCRIBE_CONCURRENCY=1
```

`SIGNAL_ACCOUNT` is the Signal account used by the bot. `TARGET_GROUP_IDS` is a comma-separated allow-list; the bot ignores all other groups.

This Docker setup is CPU-only. `WHISPER_COMPUTE_TYPE` is configurable for CPU tuning, but GPU/CUDA support is not included.

## Whisper Models

`WHISPER_MODEL` is passed to `faster-whisper==1.2.1`, so it accepts any built-in faster-whisper model name or a Hugging Face repo ID for a CTranslate2-converted Whisper model.

Common multilingual choices:

```env
WHISPER_MODEL=small
WHISPER_MODEL=medium
WHISPER_MODEL=large-v3
WHISPER_MODEL=large-v3-turbo
```

`large` is an alias for `large-v3`, and `turbo` is an alias for `large-v3-turbo`. Avoid `.en` and `distil-*` models for non-English audio. For the full current list, see the `faster-whisper` model map: https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/utils.py

## Transcription Backends

`TRANSCRIPTION_MODE` selects the transcription backend:

| Mode | Behavior |
| --- | --- |
| `local` | Use only the local faster-whisper model (default). |
| `openai_compatible` | Use only a remote OpenAI-compatible API. The local Whisper model is not loaded. |
| `local_with_openai_fallback` | Try local transcription first; fall back to the remote API only if local transcription fails. |

Local transcription remains the default, so existing deployments keep working unchanged.

### Remote provider configuration

The `openai_compatible` and `local_with_openai_fallback` modes require the remote API details:

```env
OPENAI_COMPATIBLE_BASE_URL=https://api.openai.com/v1
OPENAI_COMPATIBLE_API_KEY=sk-your-key
OPENAI_COMPATIBLE_MODEL=whisper-1
OPENAI_COMPATIBLE_TIMEOUT_SECONDS=60
```

The bot POSTs the audio file as `multipart/form-data` to `{OPENAI_COMPATIBLE_BASE_URL}/audio/transcriptions` with fields `file`, `model`, and `language`, using `Authorization: Bearer <key>`. `WHISPER_LANGUAGE` is used for both local and remote transcription. Self-hosted and unauthenticated endpoints are not supported.

### Local only

```env
TRANSCRIPTION_MODE=local
WHISPER_MODEL=small
WHISPER_LANGUAGE=it
```

### Remote primary (OpenAI)

```env
TRANSCRIPTION_MODE=openai_compatible
OPENAI_COMPATIBLE_BASE_URL=https://api.openai.com/v1
OPENAI_COMPATIBLE_API_KEY=sk-your-key
OPENAI_COMPATIBLE_MODEL=whisper-1
```

### Remote primary (OpenRouter)

```env
TRANSCRIPTION_MODE=openai_compatible
OPENAI_COMPATIBLE_BASE_URL=https://openrouter.ai/api/v1
OPENAI_COMPATIBLE_API_KEY=sk-or-your-key
OPENAI_COMPATIBLE_MODEL=openai/whisper-large-v3
```

### Local with remote fallback

```env
TRANSCRIPTION_MODE=local_with_openai_fallback
WHISPER_MODEL=small
OPENAI_COMPATIBLE_BASE_URL=https://openrouter.ai/api/v1
OPENAI_COMPATIBLE_API_KEY=sk-or-your-key
OPENAI_COMPATIBLE_MODEL=openai/whisper-large-v3
```

### Privacy and cost

Remote transcription uploads each voice message to the configured provider. The provider may store or process the audio, and may charge per request or per second of audio. Do not use a remote provider for audio you would not share with it, and review the provider's pricing before enabling remote modes.

### Common errors

- **Authentication (`401`)** — the API key is wrong, revoked, or not authorized for the provider. Check `OPENAI_COMPATIBLE_API_KEY`.
- **Not found (`404`)** — the base URL or model name is wrong. Make sure `OPENAI_COMPATIBLE_BASE_URL` points at the API root and `OPENAI_COMPATIBLE_MODEL` is supported.
- **Rate limit (`429`)** — the provider is throttling requests. Retry later or reduce traffic; the bot does not auto-retry.
- **Unsupported model (`400`)** — `OPENAI_COMPATIBLE_MODEL` is not available on the chosen provider. For OpenRouter use the full slug such as `openai/whisper-large-v3`.
- **Timeout** — the provider did not respond within `OPENAI_COMPATIBLE_TIMEOUT_SECONDS`. Increase the value for slow providers or split long recordings; most providers time out after about 60 seconds per request.

The API key is never written to logs or error messages.

## Register Signal

Start only Signal first:

```bash
docker compose up -d signal-cli
docker compose logs -f signal-cli
```

If the logs say the user is not registered, stop the daemon and register:

```bash
docker compose stop signal-cli
docker compose run --rm signal-cli -a +10000000000 register
docker compose run --rm signal-cli -a +10000000000 verify 123456
```

Replace the phone number and verification code. If Signal asks for a CAPTCHA, generate one at:

```text
https://signalcaptchas.org/registration/generate.html
```

Then register with the copied `signalcaptcha://...` URL:

```bash
docker compose run --rm signal-cli -a +10000000000 register --captcha 'signalcaptcha://...'
```

After verification, set a Signal profile name for the bot account:

```bash
docker compose run --rm signal-cli -a +10000000000 updateProfile --name "Transcriber Bot"
```

After registration succeeds, start Signal again:

```bash
docker compose up -d signal-cli
```

## Find Group IDs

Add the bot account to the Signal group from your normal Signal app, then send one message in the group.

Stop the daemon before direct `signal-cli` commands:

```bash
docker compose stop signal-cli
```

Receive pending messages and list groups:

```bash
docker compose run --rm signal-cli -a +10000000000 receive
docker compose run --rm signal-cli -a +10000000000 listGroups
```

Copy the wanted group `Id:` values into `.env`:

```env
TARGET_GROUP_IDS=group_id_1,group_id_2
```

## Start The Bot

Start or rebuild the whole stack:

```bash
docker compose up -d --build
```

Check status:

```bash
docker compose ps
```

Watch bot logs:

```bash
docker compose logs -f transcriber-bot
```

The expected startup sequence is:

```text
Worker 1 loading Whisper model=large-v3-turbo device=cpu compute_type=int8
Worker 1 Whisper model ready
```

The first startup can take time because the Whisper model may need to download. The worker retries model loading after failures and does not process audio until the model is ready.

## Transfer Existing Signal Registration

Signal registration lives in the Docker volume `signal-data`. If the account is already registered on another machine, copy that volume instead of registering again.

Find the source volume name:

```bash
docker volume ls | grep signal-data
```

Export from the machine that already works, replacing `PROJECT_signal-data` with the real volume name:

```bash
docker run --rm -v PROJECT_signal-data:/data -v "$PWD":/backup alpine tar czf /backup/signal-data.tar.gz -C /data .
```

Copy `signal-data.tar.gz` to the new machine. Then create the target volume if needed and import the backup, replacing `PROJECT_signal-data` with the target volume name:

```bash
docker compose down
docker volume create PROJECT_signal-data
docker run --rm -v PROJECT_signal-data:/data -v "$PWD":/backup alpine sh -c "tar xzf /backup/signal-data.tar.gz -C /data"
docker compose up -d --build
```

Do not run `docker compose down -v` unless you want to delete the Signal registration.

## Operations

Stop containers but keep registration data:

```bash
docker compose down
```

Update the Signal image and rebuild the bot:

```bash
docker compose pull signal-cli
docker compose up -d --build
```

Show container resource usage:

```bash
docker stats
```

Follow Signal logs:

```bash
docker compose logs -f signal-cli
```

Follow bot logs:

```bash
docker compose logs -f transcriber-bot
```

## Runtime Notes

Memory use depends on `.env`: each `TRANSCRIBE_CONCURRENCY` worker loads one `WHISPER_MODEL` into memory. Larger models need enough RAM for every configured worker.

After startup, `signal-cli` may temporarily log decryption warnings, for example `invalid Whisper message: decryption failed`, while Signal session state catches up. If the bot is connected and the Whisper model is ready, wait a few minutes and send another fresh message or voice note to the configured group before treating those warnings as a setup failure.
