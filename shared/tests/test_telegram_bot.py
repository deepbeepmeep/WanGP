# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Unit tests for the Telegram-to-Deepy bridge. They use no network."""
from __future__ import annotations

import contextlib
import io
import json
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace

from shared.deepy import telegram_bot


class TextTests(unittest.TestCase):
    def test_markdown_blocks_are_extracted_without_tools_or_reasoning(self):
        markup = (
            "<article class='chat__message'>"
            "<div class='chat__content-block' data-block-type='reasoning'>thinking about it</div>"
            "<div class='chat__content-block' data-block-type='markdown'><p>Hello <strong>world</strong>.</p>"
            "<pre><code>print('ok')</code></pre></div>"
            "<div class='chat__content-block' data-block-type='tool'>generate_image</div>"
            "</article>"
        )
        text = telegram_bot.html_to_text(markup)
        self.assertIn("Hello world.", text)
        self.assertIn("print('ok')", text)
        self.assertNotIn("thinking about it", text)
        self.assertNotIn("generate_image", text)

    def test_a_message_without_markdown_blocks_falls_back_to_all_text(self):
        self.assertEqual(telegram_bot.html_to_text("<p>plain answer</p>"), "plain answer")

    def test_split_text_respects_the_limit(self):
        text = ("word " * 2500).strip()
        chunks = telegram_bot.split_text(text, limit=500)
        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 500 for chunk in chunks))
        self.assertEqual(" ".join(chunks).split(), text.split())

    def test_empty_text_has_no_chunks(self):
        self.assertEqual(telegram_bot.split_text("   "), [])

    def test_log_message_prints_the_message_and_its_route(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            telegram_bot.log_message("telegram in", 123, "hello", user_id=456, kind="text")
            telegram_bot.log_message("telegram out", 123, "first\nsecond", kind="text")
        lines = output.getvalue()
        self.assertIn("[telegram in] chat=123 user=456 text: hello", lines)
        self.assertIn("[telegram out] chat=123 text: first\n    second", lines)


class StateTests(unittest.TestCase):
    def _state(self, messages, busy=False):
        event = {"type": "sync", "messages": messages, "presentation": {"active_message_id": ""}}
        return {"chat": json.dumps({"event": event}), "busy": busy, "restoration": None}

    def test_state_messages_reads_the_snapshot_json_string(self):
        state = self._state([{"role": "assistant", "html": "<p>hi</p>"}])
        self.assertEqual(len(telegram_bot.state_messages(state)), 1)

    def test_assistant_reply_follows_the_submission(self):
        messages = [
            {"role": "user", "client_submission_id": "old", "html": "old"},
            {"role": "assistant", "html": "<p>old reply</p>"},
            {"role": "user", "client_submission_id": "new", "html": "new"},
            {"role": "assistant", "html": "<p>new reply</p>"},
        ]
        reply = telegram_bot.assistant_reply(messages, "new")
        self.assertIsNotNone(reply)
        self.assertEqual(telegram_bot.html_to_text(reply["html"]), "new reply")
        self.assertIsNone(telegram_bot.assistant_reply(messages, "missing"))

    def test_turn_is_not_finished_while_busy_or_active(self):
        state = self._state([], busy=True)
        self.assertFalse(telegram_bot.turn_finished(state))
        state = self._state([])
        state["busy"] = False
        state["restoration"] = {"pending": True}
        self.assertFalse(telegram_bot.turn_finished(state))
        state = self._state([])
        event = json.loads(state["chat"])["event"]
        event["presentation"]["active_message_id"] = "message"
        state["chat"] = json.dumps({"event": event})
        self.assertFalse(telegram_bot.turn_finished(state))
        self.assertTrue(telegram_bot.turn_finished(self._state([])))

    def test_the_default_wait_covers_long_generations(self):
        self.assertEqual(telegram_bot.DEFAULT_REQUEST_TIMEOUT, 4 * 60 * 60)

    def test_a_zero_timeout_waits_without_a_deadline(self):
        bot = telegram_bot.DeepyTelegramBot(telegram_bot.BotConfig(token="token", request_timeout=0))
        state = self._state([
            {"role": "user", "client_submission_id": "sub", "html": "<p>request</p>"},
            {"role": "assistant", "html": "<p>answer</p>"},
        ])
        bot.deepy = SimpleNamespace(state=lambda: state)
        try:
            returned, reply = bot._wait_for_reply("sub", 1)
        finally:
            bot._executor.shutdown(wait=False)
        self.assertIs(returned, state)
        self.assertEqual(telegram_bot.html_to_text(reply["html"]), "answer")


class DownloadTests(unittest.TestCase):
    def test_a_bare_url_is_a_download_request(self):
        self.assertEqual(telegram_bot.download_request("https://youtu.be/abc?t=10"), "https://youtu.be/abc?t=10")

    def test_download_words_trigger_a_download(self):
        for text in ("скачай https://example.com/video", "загрузи: https://example.com/video", "download https://example.com/video", "yt-dlp https://example.com/video"):
            self.assertEqual(telegram_bot.download_request(text), "https://example.com/video")

    def test_trailing_punctuation_is_removed(self):
        self.assertEqual(telegram_bot.download_request("скачай https://example.com/video."), "https://example.com/video")

    def test_a_url_in_an_ordinary_question_is_not_downloaded(self):
        self.assertIsNone(telegram_bot.download_request("посмотри https://example.com и скажи, что там"))

    def test_no_url_gives_none(self):
        self.assertIsNone(telegram_bot.find_download_url("скачай видео"))
        self.assertIsNone(telegram_bot.download_request(""))

    def test_downloads_bypass_the_telegram_proxy_by_default(self):
        self.assertEqual(telegram_bot.BotConfig(token="token").download_proxy, "")

    def test_the_upload_limit_is_configurable(self):
        self.assertEqual(telegram_bot.BotConfig(token="token").max_upload_bytes, 50 * 1024 * 1024)
        self.assertEqual(telegram_bot.BotConfig(token="token", max_upload_mb=2000).max_upload_bytes, 2000 * 1024 * 1024)

    def test_large_uploads_get_a_long_timeout(self):
        client = telegram_bot.TelegramClient("token")
        self.assertGreater(client.upload_timeout(1200 * 1024 * 1024), 2000)
        self.assertEqual(client.upload_timeout(123, timeout=42), 42)

    def test_downloads_default_to_the_wangp_outputs_folder(self):
        self.assertEqual(Path(telegram_bot.DEFAULT_DOWNLOAD_DIR).parts[-2:], ("outputs", "telegram"))

    def test_public_file_url_quotes_the_path(self):
        url = telegram_bot.public_file_url("https://wangp.example.com/", "/data/Wan2GP/outputs/telegram/a b.mp4")
        self.assertTrue(url.startswith("https://wangp.example.com/gradio_api/file="))
        self.assertTrue(url.endswith("%20b.mp4"))

    def test_safe_media_filename_has_no_spaces_or_separators(self):
        self.assertEqual(
            telegram_bot.safe_media_filename("A red fox / jumps!", "abc123", ".mp4"),
            "A_red_fox_jumps_abc123.mp4",
        )
        self.assertEqual(telegram_bot.safe_media_filename("Привет мир", "xyz", ".mp4"), "Привет_мир_xyz.mp4")
        self.assertEqual(telegram_bot.safe_media_filename("", "", ".mp4"), "video.mp4")
        self.assertEqual(telegram_bot.safe_media_filename("abc", "abc", ".mp4"), "abc.mp4")


class ReconnectTests(unittest.TestCase):
    def test_network_and_temporary_telegram_errors_are_transient(self):
        self.assertTrue(telegram_bot.is_transient_telegram_error(urllib.error.URLError("network down")))
        self.assertTrue(telegram_bot.is_transient_telegram_error(TimeoutError("timeout")))
        self.assertTrue(telegram_bot.is_transient_telegram_error(ConnectionResetError("reset")))
        self.assertTrue(telegram_bot.is_transient_telegram_error(json.JSONDecodeError("bad", "x", 0)))
        self.assertTrue(telegram_bot.is_transient_telegram_error(telegram_bot.TelegramError("Cannot reach Telegram: timeout")))
        self.assertTrue(telegram_bot.is_transient_telegram_error(telegram_bot.TelegramError("Telegram returned HTTP 502: bad gateway")))
        self.assertTrue(telegram_bot.is_transient_telegram_error(telegram_bot.TelegramError("Telegram returned HTTP 409: conflict")))

    def test_authentication_and_request_errors_are_not_transient(self):
        self.assertFalse(telegram_bot.is_transient_telegram_error(telegram_bot.TelegramError("Telegram returned HTTP 401: unauthorized")))
        self.assertFalse(telegram_bot.is_transient_telegram_error(telegram_bot.TelegramError("Bad Request: chat not found")))

    def test_reconnect_delay_grows_to_one_minute(self):
        self.assertEqual([telegram_bot.reconnect_delay(n) for n in (1, 2, 3, 4, 8, 20)], [1, 2, 4, 8, 60, 60])


class ConfigTests(unittest.TestCase):
    def test_base_url_accepts_the_deepy_path(self):
        self.assertEqual(telegram_bot.normalise_base_url("http://host:7860/deepy/"), "http://host:7860")
        self.assertEqual(telegram_bot.normalise_base_url("host:7860"), "http://host:7860")
        self.assertEqual(telegram_bot.normalise_base_url("https://host/prefix/deepy"), "https://host/prefix")

    def test_id_set_parsing(self):
        self.assertEqual(telegram_bot.parse_id_set("1, 2;3"), frozenset({1, 2, 3}))
        self.assertEqual(telegram_bot.parse_id_set(""), frozenset())
        with self.assertRaises(ValueError):
            telegram_bot.parse_id_set("1,abc")


if __name__ == "__main__":
    unittest.main()
