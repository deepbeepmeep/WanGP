# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""A voice-only conversation's picture: the character's portrait on the live stream the video would use, so that the page's playback, the
interruptions, the replays and the exported conversation work the same way. No model, and no turn on the GPU."""
import io

from .tts import AVATAR_RATE

HISTORY_SECONDS = 100  # LiveStream counts 24 pictures a second where a chunk publishes two: about 10 minutes of speech kept for its viewers


def show(feed, image, fps, chunk_frames, opened):
    """Publishes image (PIL) for each half second of speech read from the feed, until it is closed. opened(): called once the stream exists,
    before the first read. A picture opens each chunk (its speech starts with it) and another ends it: those between are the same."""
    from shared.utils.live_stream import LiveStream
    data = io.BytesIO()
    image.save(data, format="JPEG", quality=92)
    jpeg = data.getvalue()  # one object for all the pictures: the stream and the recorder keep it once
    stream = LiveStream(fps, record=False, buffer_seconds=HISTORY_SECONDS)
    feed.keep_audio = False  # the recorder has the speech: a conversation can last hours on one stream
    feed.attach(stream)
    try:
        opened()
        stream.publish_still(jpeg, [0.0])
        first = 1  # (the portrait's own picture comes before the speech)
        while feed.read(round(AVATAR_RATE * chunk_frames / fps)) is not None:
            feed.chunk_timing = None
            stream.publish_still(jpeg, [first / fps, (first + chunk_frames - 1) / fps])
            first += chunk_frames
    finally:
        stream.close()
