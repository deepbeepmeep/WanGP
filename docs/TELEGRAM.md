# Telegram bot for Deepy

`scripts/telegram_deepy_bot.py` forwards Telegram messages and images to the Deepy Web API of a running WanGP server. It is a standalone process: it uses only the Python standard library and does not load any model itself. It keeps one Deepy conversation, the same one the `/deepy/` Web app uses.

## Before you start

1. Create a bot with [@BotFather](https://t.me/BotFather) and copy its token.
2. Start WanGP with the Deepy Web app and, for Deepy on the 3090, `--deepy-gpu 0`:

   ```bash
   cd /data/Wan2GP
   .venv/bin/python wgp.py \
     --server-name 0.0.0.0 \
     --attention sdpa \
     --gpu 4,5 \
     --deepy-gpu 0 \
     --auth --auth-password 'your-password'
   ```

   The `--auth` password protects both Gradio and `/deepy/`; the bot signs in with the same password. If your server has no `--auth`, omit `WANGP_PASSWORD` and `--password`.

3. The bot only needs to reach the WanGP web port (7860 above). It does not need a public address for Telegram: it uses long polling.

## Run it

```bash
cd /data/Wan2GP
TELEGRAM_BOT_TOKEN='123456:ABC...' \
TELEGRAM_ALLOWED_USER_IDS='123456789' \
WANGP_URL='http://127.0.0.1:7860' \
WANGP_PASSWORD='your-password' \
.venv/bin/python scripts/telegram_deepy_bot.py
```

Useful options:

| Option | Environment | Meaning |
| --- | --- | --- |
| `--token` | `TELEGRAM_BOT_TOKEN` | Bot token from BotFather (required) |
| `--wangp-url` | `WANGP_URL` | WanGP root, for example `http://127.0.0.1:7860` (a trailing `/deepy` is accepted) |
| `--password` | `WANGP_PASSWORD` | WanGP `--auth` password; omit when auth is off |
| `--public-url` | `WANGP_PUBLIC_URL` | Browser-facing WanGP URL used in download links, for example `https://wangp.example.com` |
| `--allowed-users` | `TELEGRAM_ALLOWED_USER_IDS` | Comma-separated Telegram user ids allowed to use Deepy |
| `--allowed-chats` | `TELEGRAM_ALLOWED_CHAT_IDS` | Comma-separated chat ids allowed to use Deepy |
| `--allow-anyone` | `TELEGRAM_ALLOW_ANYONE=1` | Allow every Telegram user (not recommended) |
| `--timeout` | `WANGP_DEEPY_TIMEOUT` | Seconds to wait for a Deepy reply (default 14400 = 4 hours); `0` waits without a limit |
| `--send-media` | `TELEGRAM_SEND_MEDIA` | `images` (default), `all`, or `none` |
| `--download-dir` | `TELEGRAM_DOWNLOAD_DIR` | Where yt-dlp keeps downloaded videos (default `<WanGP>/outputs/telegram`) |
| `--download-format` | `TELEGRAM_YTDLP_FORMAT` | yt-dlp format selector (default 720p MP4 when ffmpeg is available) |
| `--download-proxy` | `TELEGRAM_DOWNLOAD_PROXY` | Proxy for yt-dlp; empty (default) downloads directly, ignoring `HTTPS_PROXY` |
| `--telegram-api` | `TELEGRAM_API_BASE` | Telegram Bot API base; a local Bot API server uses `http://127.0.0.1:8088` |
| `--max-upload-mb` | `TELEGRAM_MAX_UPLOAD_MB` | Largest upload in MB: 50 for the public API, up to 2000 for a local Bot API server with `--local` |

Keep real credentials out of this file and out of git: the examples use `your-password`, and the token comes from an environment file or the shell.

### Console log

The bot prints every message it receives, every request and reply exchanged with Deepy, and every message or file it sends. It is the quickest way to see what the bot is doing:

```text
18:41:02 [telegram in] chat=123456789 user=123456789 text: Привет, кто ты?
18:41:02 [deepy request] chat=123456789 text: Привет, кто ты?
18:41:09 [deepy reply] chat=123456789 text: Я Deepy...
18:41:09 [telegram out] chat=123456789 text: Я Deepy...
18:41:10 [telegram out] chat=123456789 photo: A red fox...jpg (347829 bytes)
```

Long messages are shortened to 2000 characters in the log. The bot token and the WanGP password are never printed. The log does contain message and reply text, so keep the terminal or service journal restricted to trusted users.

While Deepy works, the bot prints a `[deepy wait]` line every minute with the elapsed time and Deepy's current status. A long video can run for hours: the default wait is 4 hours, and `--timeout 0` (or `WANGP_DEEPY_TIMEOUT=0`) waits without a limit.

### Reconnects

The bot does not exit when Telegram is briefly unreachable. It retries the initial connection and the long poll with exponential backoff from 1 to 60 seconds, and logs:

```text
[telegram] connection lost: ...; reconnecting in 8s
[telegram] reconnected after 3 failed attempt(s)
```

Dropped connections, timeouts, proxy errors, JSON errors, HTTP 409/429 and 5xx responses are retried; an invalid token or a bad request is reported as a fatal error. Outgoing replies are retried up to four times over about 15 seconds if Telegram is down; a reply that still cannot be delivered is logged as `sendMessage failed`. The systemd unit keeps `Restart=on-failure` for fatal errors.

### Find your Telegram id

Start the bot without an allowlist, send it any message, and read the denial reply: it prints both the `user_id` and the `chat_id`. Add the `user_id` to `TELEGRAM_ALLOWED_USER_IDS` and restart. Delete the denial message if you prefer.

Alternatively, use [@userinfobot](https://t.me/userinfobot) to read your numeric id.

## Security

Deepy is an agent with WanGP's tools: it can generate media, read authorised folders, and run its configured actions. **Always set an allowlist.** A bot token alone is enough for anyone who finds the bot to spend your GPU time and use your WanGP instance. Keep the token and `WANGP_PASSWORD` out of git and shell history where possible; use a service unit or an environment file with restricted permissions.

## Commands

- `/start`, `/help` — usage.
- `/download <url>` (or `/dl <url>`) — download a video with yt-dlp.
- `/new` — reset the Deepy conversation (this also resets it in the Web app).
- `/stop` — stop the current Deepy reply or its running tools.
- `/status` — show whether Deepy is busy, the active session, and the message count.
- `/id` — show the Telegram user and chat ids.

Any other text is sent to Deepy. A photo (or an image document) is uploaded to the current Deepy conversation first, then the caption is used as the request; without a caption the bot asks Deepy to describe the image. New images generated during the turn are sent back as Telegram photos; with `--send-media all`, videos and other files are sent as documents too when they fit Telegram's limits.

## Video downloads

Send a supported link by itself, or write `скачай <url>`, `загрузи <url>`, `download <url>`, or use `/download <url>`. The bot runs yt-dlp and sends the resulting video back to Telegram.

- yt-dlp supports YouTube, Vimeo and the other sites its extractors cover.
- The default is the best video up to 720p merged into MP4; ffmpeg is found through `imageio-ffmpeg` or `PATH`.
- `TELEGRAM_YTDLP_FORMAT` (or `--download-format`) changes the yt-dlp format selector.
- Files are kept in `<WanGP>/outputs/telegram` unless `TELEGRAM_DOWNLOAD_DIR` or `--download-dir` says otherwise. That folder is under WanGP's output directory, so Gradio serves it over HTTP.
- Filenames are cleaned: spaces and path-hostile characters become `_`, Cyrillic is kept, and the video id is appended, for example `A_red_fox_jumps_abc123.mp4`.
- After a download the bot sends a link like `https://wangp.example.com/gradio_api/file=<path>`. Set `WANGP_PUBLIC_URL` to the address you open WanGP from; the link needs the normal WanGP login. Without it the bot uses `WANGP_URL`, which is usually `127.0.0.1` and only works on the server itself.
- The public Bot API accepts up to 50 MB. A local Bot API server started with `--local` (for example on port 8088) accepts up to 2000 MB; set `TELEGRAM_API_BASE=http://127.0.0.1:8088` and `TELEGRAM_MAX_UPLOAD_MB=2000`. Larger files are streamed from disk, not loaded into memory.
- The upload timeout grows with the file size (about 0.5 MB/s plus startup), so a large video is not aborted after one minute.
- A download over the configured upload limit stays on disk and the bot replies with its path and the HTTP link instead of uploading it.
- Downloads bypass the Telegram proxy by default: the bot sets yt-dlp's proxy to empty instead of using `HTTPS_PROXY`. Set `TELEGRAM_DOWNLOAD_PROXY` (or `--download-proxy`) only when yt-dlp itself must use a proxy.
- Install yt-dlp in the WanGP environment if it is missing:
  ```bash
  uv pip install --python .venv/bin/python yt-dlp
  ```

## Keep it running

Keep the secrets in an environment file, not in the unit. Create `~/.config/telegram-deepy-bot.env`, make it readable only by you (`chmod 600`), and put the values used by `bot.sh` there:

```ini
TELEGRAM_SEND_MEDIA=all
TELEGRAM_BOT_TOKEN=123456:ABC...
TELEGRAM_ALLOWED_USER_IDS=123456789
TELEGRAM_API_BASE=http://127.0.0.1:8088
TELEGRAM_MAX_UPLOAD_MB=2000
WANGP_URL=http://127.0.0.1:7860
WANGP_PUBLIC_URL=https://wangp.example.com
WANGP_PASSWORD=your-password
WANGP_DEEPY_TIMEOUT=14400
# Add HTTPS_PROXY, HTTP_PROXY and NO_PROXY here when Telegram needs a proxy.
```

Then create the user unit `~/.config/systemd/user/telegram-deepy-bot.service`:

```ini
[Unit]
Description=WanGP Deepy Telegram bot
StartLimitIntervalSec=0

[Service]
Type=simple
WorkingDirectory=/data/Wan2GP
EnvironmentFile=%h/.config/telegram-deepy-bot.env
Environment=PYTHONUNBUFFERED=1
ExecStart=/data/Wan2GP/.venv/bin/python /data/Wan2GP/scripts/telegram_deepy_bot.py
Restart=on-failure
RestartSec=5
NoNewPrivileges=true
PrivateTmp=true
SyslogIdentifier=telegram-deepy-bot

[Install]
WantedBy=default.target
```

Enable and start it:

```bash
systemctl --user daemon-reload
systemctl --user enable --now telegram-deepy-bot.service
systemctl --user status telegram-deepy-bot.service
journalctl --user -u telegram-deepy-bot.service -f
```

A user service starts when that user logs in. To keep it running after logout and at boot, enable lingering once (needs root):

```bash
sudo loginctl enable-linger bwizard
```

The bot logs message text to the journal. Restrict journal access to trusted users, remove the old `bot.sh` if it contains the token, or at least `chmod 600 bot.sh`. If the token was shared anywhere, revoke it with BotFather and replace `TELEGRAM_BOT_TOKEN` in the environment file.

## Limitations

- The bot shares the one active Deepy conversation with the `/deepy/` Web app. `/new` affects both. Multi-session mode and per-Telegram-user conversations are not implemented.
- Text and image input are supported, and video links can be downloaded with yt-dlp. Voice messages and arbitrary Telegram files are not uploaded to Deepy yet.
- The bot polls Deepy every two seconds. Very long Deepy turns keep the Telegram typing indicator alive and print a `[deepy wait]` heartbeat; the default four-hour limit can be raised or disabled with `--timeout`.
- If Deepy runs on a different GPU, start WanGP with the intended `--deepy-gpu`; the bot does not choose GPUs.

---

> Applies to: The standalone Telegram bot that forwards text and images to the Deepy Web API of a running WanGP server, including its token and allowlist setup, Deepy authentication, proxy configuration, console message log, commands, and long-running generation waits.
