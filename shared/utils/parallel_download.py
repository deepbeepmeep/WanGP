# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Multi-connection HTTP range downloads for large files.

Some networks and antivirus HTTPS scanners throttle each TCP connection, so one
stream crawls while many streams together reach the full line speed. This module
splits a file into chunks fetched over several connections at once and writes
them in place.

It is an accelerator only: `parallel_download` returns False whenever it cannot
help (server without range support, small file, proxies, any failure) and the
caller then runs its usual single-stream download.

Environment:
    WANGP_DOWNLOAD_CONNECTIONS  number of connections (default 16, 0 or 1 disables)
"""

import os
import ssl
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

_MIN_SIZE = 16 * 1024 * 1024
_CHUNK_SIZE = 32 * 1024 * 1024
_BLOCK_SIZE = 256 * 1024
_RETRIES = 8
_pool = None
_pool_lock = threading.Lock()


def connection_count():
    try:
        return max(0, int(os.environ.get("WANGP_DOWNLOAD_CONNECTIONS", "16")))
    except ValueError:
        return 16


def _ssl_context():
    # Windows/macOS trust store: also trusts roots added by antivirus HTTPS scanning,
    # which Python's bundled certifi list rejects (CERTIFICATE_VERIFY_FAILED).
    for module in ("truststore", "pip._vendor.truststore"):
        try:
            truststore = __import__(module, fromlist=["SSLContext"])
            return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        except Exception:
            continue
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _get_pool():
    global _pool
    with _pool_lock:
        if _pool is None:
            import urllib3
            _pool = urllib3.PoolManager(num_pools=16, maxsize=64, ssl_context=_ssl_context(), timeout=urllib3.Timeout(connect=30, read=60))
        return _pool


class _Source:
    """Resolves redirects once and refreshes the signed URL when it expires."""

    def __init__(self, url, headers):
        self.url = url
        self.headers = dict(headers or {})
        self.lock = threading.Lock()
        self.final_url = None
        self.final_headers = None
        self.generation = 0

    def probe(self):
        pool = _get_pool()
        headers = dict(self.headers, Range="bytes=0-0")
        headers.pop("Accept-Encoding", None)
        response = pool.request("GET", self.url, headers=headers, redirect=True, retries=3, preload_content=False)
        try:
            content_range = response.headers.get("Content-Range", "")
            if response.status != 206 or "/" not in content_range:
                return None
            size = content_range.rsplit("/", 1)[1].strip()
            if not size.isdigit():
                return None
            final_url = response.geturl() or self.url
        finally:
            response.drain_conn()
            response.release_conn()
        same_host = urlsplit(final_url).netloc == urlsplit(self.url).netloc
        # Credentials stay on the original host; signed CDN URLs carry their own authorization.
        self.final_headers = {k: v for k, v in self.headers.items() if same_host or k.lower() not in ("authorization", "cookie")}
        self.final_headers.pop("Accept-Encoding", None)
        self.final_url = final_url
        return int(size)

    def current(self):
        with self.lock:
            return self.final_url, self.final_headers, self.generation

    def refresh(self, seen_generation):
        with self.lock:
            if self.generation == seen_generation:  # another worker may already have refreshed it
                self.probe()
                self.generation += 1


def parallel_download(url, path, *, headers=None, expected_size=None, progress=None, connections=None, description=None):
    """Download url into path over several connections.

    Returns True when the file at path is complete. Returns False, leaving any
    partial file for the caller to discard, when the caller should use its normal
    downloader instead. Cancellation from progress.update propagates.
    """
    from shared.utils.download_progress import DownloadCancelled

    connections = connection_count() if connections is None else connections
    if connections <= 1 or (expected_size is not None and expected_size < _MIN_SIZE):
        return False
    source = _Source(url, headers)
    try:
        size = source.probe()
    except Exception as exc:
        print(f"[Downloads] Parallel download unavailable ({exc}); using a single connection.")
        return False
    if size is None or size < _MIN_SIZE or (expected_size is not None and size != expected_size):
        return False

    # Enough chunks to keep every connection busy until the end, even for mid-sized files.
    chunk_size = max(4 * 1024 * 1024, min(_CHUNK_SIZE, size // (connections * 4)))
    chunks = [(start, min(start + chunk_size, size)) for start in range(0, size, chunk_size)]
    with open(path, "wb") as f:
        f.truncate(size)
    stop = threading.Event()
    counter_lock = threading.Lock()
    completed = [0]

    def fetch(chunk):
        start, end = chunk
        offset = start
        failures = 0
        with open(path, "r+b") as f:
            while offset < end:
                if stop.is_set():
                    return
                chunk_url, chunk_headers, generation = source.current()
                response = None
                try:
                    response = _get_pool().request("GET", chunk_url, headers=dict(chunk_headers, Range=f"bytes={offset}-{end - 1}"), redirect=True, retries=False, preload_content=False)
                    if response.status in (401, 403, 410):  # signed URL expired
                        source.refresh(generation)
                        raise OSError(f"HTTP {response.status}")
                    if response.status != 206:
                        raise OSError(f"HTTP {response.status} for a range request")
                    f.seek(offset)
                    for block in response.stream(_BLOCK_SIZE):
                        if stop.is_set():
                            return
                        block = block[: end - offset]
                        f.write(block)
                        offset += len(block)
                        with counter_lock:
                            completed[0] += len(block)
                        failures = 0
                        if offset >= end:
                            break
                except Exception:
                    if stop.is_set():
                        return
                    failures += 1
                    if failures > _RETRIES:
                        raise
                    stop.wait(min(2 * failures, 15))
                finally:
                    if response is not None:
                        response.release_conn()

    bar = None
    try:
        from tqdm import tqdm
        bar = tqdm(total=size, unit="B", unit_scale=True, unit_divisor=1024, desc=description or os.path.basename(path), leave=False)
    except Exception:
        pass
    executor = ThreadPoolExecutor(max_workers=min(connections, len(chunks)), thread_name_prefix="wangp-parallel-download")
    futures = [executor.submit(fetch, chunk) for chunk in chunks]
    shown = 0
    try:
        while True:
            done = completed[0]
            if bar is not None:
                bar.update(done - shown)
            shown = done
            if progress is not None:
                progress.update(done, size)
            if all(future.done() for future in futures):
                break
            time.sleep(0.1)
        for future in futures:
            future.result()
        if os.path.getsize(path) != size or completed[0] != size:
            raise OSError(f"size mismatch: expected {size} bytes, received {completed[0]}")
        if progress is not None:
            progress.update(size, size, force=True)
        return True
    except DownloadCancelled:
        raise
    except Exception as exc:
        print(f"[Downloads] Parallel download failed ({exc}); retrying with a single connection.")
        return False
    finally:
        stop.set()
        executor.shutdown(wait=True)
        if bar is not None:
            bar.close()
