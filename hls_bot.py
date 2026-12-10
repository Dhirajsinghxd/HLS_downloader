import os
import re
import math
import socket
import shutil
import asyncio
import logging
import tempfile
import ipaddress
import threading
import subprocess
from pathlib import Path
from urllib.parse import urlparse, urljoin
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Optional, Tuple, List, Dict, Any

import httpx
import imageio_ffmpeg
import yt_dlp

# Store Playwright's Chromium binary inside the virtual environment so Render keeps it at runtime
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "0")
try:
    from playwright.sync_api import sync_playwright
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False

from telegram import Update
from telegram.constants import ChatAction
from telegram.error import BadRequest, RetryAfter, InvalidToken
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

# Configure clean logging (keep httpx quiet so bot tokens never leak into logs)
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# Load configuration from environment variables
TELEGRAM_BOT_TOKEN = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "48"))  # Telegram Bot API upload cap is 50 MB
MAX_CONCURRENT_JOBS = int(os.getenv("MAX_CONCURRENT_JOBS", "2"))

# Resolve FFmpeg binary (uses system ffmpeg if installed, otherwise bundled imageio-ffmpeg)
FFMPEG_PATH = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()

# Limit simultaneous downloads so free cloud hosts don't run out of RAM/disk
download_semaphore = asyncio.Semaphore(MAX_CONCURRENT_JOBS)


class HealthCheckHandler(BaseHTTPRequestHandler):
    """Lightweight HTTP endpoint so free cloud hosts keep the service alive."""

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"HLS Downloader Telegram bot is online and healthy!")

    def do_HEAD(self) -> None:
        self.send_response(200)
        self.end_headers()

    def log_message(self, format: str, *args) -> None:
        return


def start_health_server() -> None:
    """Starts background HTTP server on PORT for Render/cloud health checks."""
    port = int(os.getenv("PORT", "10000"))
    server = HTTPServer(("0.0.0.0", port), HealthCheckHandler)
    logger.info(f"Health-check server bound on port {port}")
    threading.Thread(target=server.serve_forever, daemon=True).start()


def validate_stream_url(raw_url: str) -> Tuple[bool, str]:
    """
    Validates URL structure and blocks private/loopback IP addresses to prevent SSRF.
    """
    try:
        parsed = urlparse(raw_url)
    except Exception:
        return False, "Invalid URL format."

    if parsed.scheme not in ("http", "https"):
        return False, "Only http:// and https:// stream links are supported."

    hostname = parsed.hostname
    if not hostname:
        return False, "Missing hostname in URL."

    if hostname.lower() in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
        return False, "Localhost URLs are blocked for security."

    try:
        addr_info = socket.getaddrinfo(hostname, None)
        for info in addr_info:
            ip_str = info[4][0]
            ip_obj = ipaddress.ip_address(ip_str)
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_multicast
                or ip_obj.is_reserved
                or ip_obj.is_unspecified
            ):
                return False, "Private or internal network addresses are blocked."
    except socket.gaierror:
        return False, f"Could not resolve domain: {hostname}"
    except Exception as e:
        return False, f"URL validation failed: {e}"

    return True, "OK"


def parse_user_input(text: str) -> Tuple[Optional[str], Dict[str, str]]:
    """
    Extracts the stream URL and optional custom headers from user text.
    Supports syntax: https://example.com/playlist.m3u8 | referer=https://example.com/
    """
    parts = [p.strip() for p in text.split("|")]
    url_match = re.search(r"(https?://\S+)", parts[0])
    if not url_match:
        return None, {}

    stream_url = url_match.group(1)
    headers: Dict[str, str] = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/128.0.0.0 Safari/537.36"
        )
    }

    for extra in parts[1:]:
        if "=" in extra:
            key, val = extra.split("=", 1)
            k_clean = key.strip().lower()
            v_clean = val.strip()
            if k_clean == "referer" and v_clean:
                headers["Referer"] = v_clean
            elif k_clean in ("ua", "user-agent") and v_clean:
                headers["User-Agent"] = v_clean
            elif k_clean == "origin" and v_clean:
                headers["Origin"] = v_clean

    return stream_url, headers


def get_video_duration_seconds(video_path: Path) -> float:
    """Uses FFmpeg to inspect video duration in seconds."""
    proc = subprocess.run(
        [FFMPEG_PATH, "-i", str(video_path)],
        capture_output=True,
        text=True,
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not match:
        return 0.0
    hours, minutes, seconds = float(match.group(1)), float(match.group(2)), float(match.group(3))
    return hours * 3600 + minutes * 60 + seconds


def split_large_mp4(mp4_path: Path, max_bytes: int) -> List[Path]:
    """
    Splits an MP4 file larger than Telegram's 50 MB limit into clean lossless chunks.
    """
    file_size = mp4_path.stat().st_size
    if file_size <= max_bytes:
        return [mp4_path]

    duration = get_video_duration_seconds(mp4_path)
    num_parts = math.ceil(file_size / max_bytes)
    segment_time = max(10, int(duration / num_parts)) if duration > 0 else 180

    output_pattern = mp4_path.parent / "part_%03d.mp4"
    cmd = [
        FFMPEG_PATH,
        "-y",
        "-i",
        str(mp4_path),
        "-c",
        "copy",
        "-map",
        "0",
        "-f",
        "segment",
        "-segment_time",
        str(segment_time),
        "-reset_timestamps",
        "1",
        str(output_pattern),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        logger.error(f"FFmpeg split failed: {proc.stderr}")
        raise RuntimeError("Video exceeds 50 MB and automatic splitting failed.")

    parts = sorted(mp4_path.parent.glob("part_*.mp4"))
    return parts if parts else [mp4_path]


def sniff_m3u8_from_page(page_url: str, headers: Dict[str, str]) -> Optional[str]:
    """
    Fetches a webpage and scans HTML/inline JSON payloads for hidden .m3u8 playlist URLs.
    """
    try:
        with httpx.Client(follow_redirects=True, timeout=15.0, headers=headers) as client:
            resp = client.get(page_url)
            if resp.status_code >= 400:
                return None
            # Unescape JSON-encoded slashes (e.g., https:\/\/cdn.example.com\/master.m3u8)
            body = resp.text.replace("\\/", "/").replace("&amp;", "&")
    except Exception as e:
        logger.warning(f"Page sniff request failed for {page_url}: {e}")
        return None

    matches = re.findall(r"""(https?://[^\s"'<>\\]+\.m3u8[^\s"'<>\\]*)""", body, re.IGNORECASE)
    if not matches:
        # Also check relative .m3u8 paths inside script tags
        rel_matches = re.findall(r"""["'](/[^"'<>\\]+\.m3u8[^"'<>\\]*)["']""", body, re.IGNORECASE)
        matches = [urljoin(page_url, rel) for rel in rel_matches]

    valid_urls: List[str] = []
    for candidate in dict.fromkeys(matches):
        ok, _ = validate_stream_url(candidate)
        if ok:
            valid_urls.append(candidate)

    if not valid_urls:
        return None

    # Prefer master/playlist manifests over individual quality variants
    for preferred in ("master.m3u8", "playlist.m3u8", "index.m3u8"):
        for u in valid_urls:
            if preferred in u.lower():
                return u

    return valid_urls[0]


def sniff_m3u8_with_browser(
    page_url: str,
    base_headers: Dict[str, str],
) -> Tuple[Optional[str], Dict[str, str]]:
    """
    Opens a JavaScript-rendered webpage in headless Chromium and intercepts live
    network requests/responses to detect .m3u8 stream manifests automatically.
    """
    if not PLAYWRIGHT_AVAILABLE:
        return None, base_headers

    captured_urls: List[str] = []
    captured_headers: Dict[str, str] = dict(base_headers)

    def record_candidate(candidate_url: str, req_headers: Optional[Dict[str, str]] = None) -> None:
        clean_url = candidate_url.strip()
        if not clean_url or clean_url in captured_urls:
            return
        ok, _ = validate_stream_url(clean_url)
        if not ok:
            return
        captured_urls.append(clean_url)
        if req_headers:
            for h_key, h_val in req_headers.items():
                low = h_key.lower()
                if low == "referer" and h_val:
                    captured_headers["Referer"] = h_val
                elif low == "origin" and h_val:
                    captured_headers["Origin"] = h_val
                elif low == "user-agent" and h_val:
                    captured_headers["User-Agent"] = h_val

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-setuid-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-gpu",
                    "--disable-extensions",
                    "--disable-blink-features=AutomationControlled",
                    "--mute-audio",
                    "--renderer-process-limit=1",
                    "--js-flags=--max-old-space-size=256",
                ],
            )
            try:
                mobile_ua = (
                    "Mozilla/5.0 (Linux; Android 14; Pixel 8) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/128.0.0.0 Mobile Safari/537.36"
                )
                context = browser.new_context(
                    user_agent=mobile_ua,
                    viewport={"width": 390, "height": 844},
                    is_mobile=True,
                    has_touch=True,
                    ignore_https_errors=True,
                )
                # Mask headless automation flag so video APIs don't block the player
                context.add_init_script(
                    "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"
                )
                page = context.new_page()

                # Block heavy images/fonts to save RAM on Render Free tier and load 3x faster
                def handle_route(route) -> None:
                    if route.request.resource_type in ("image", "font"):
                        route.abort()
                    else:
                        route.continue_()

                page.route("**/*", handle_route)

                def on_request(request) -> None:
                    req_url = request.url
                    low = req_url.lower()
                    if ".m3u8" in low or ".mp4" in low:
                        record_candidate(req_url, request.headers)

                def on_response(response) -> None:
                    resp_url = response.url
                    ctype = (response.headers.get("content-type") or "").lower()
                    if (
                        ".m3u8" in resp_url.lower()
                        or "mpegurl" in ctype
                        or "video/mp4" in ctype
                    ):
                        record_candidate(resp_url, response.request.headers)
                        return

                    # Inspect SPA JSON/text API payloads where stream URLs are returned
                    if not captured_urls and ("json" in ctype or "text/plain" in ctype):
                        try:
                            body = response.text().replace("\\/", "/").replace("&amp;", "&")
                            if ".m3u8" in body.lower() or ".mp4" in body.lower():
                                matches = re.findall(
                                    r"""(https?://[^\s"'<>\\]+\.(?:m3u8|mp4)[^\s"'<>\\]*)""",
                                    body,
                                    re.IGNORECASE,
                                )
                                for m in matches:
                                    record_candidate(m, response.request.headers)
                        except Exception:
                            pass

                page.on("request", on_request)
                page.on("response", on_response)

                page.goto(page_url, wait_until="domcontentloaded", timeout=25000)

                # Poll up to 12s while continuously dismissing late-mounting React 18+ overlays
                for step in range(24):
                    if captured_urls:
                        break

                    if step % 3 == 0:
                        try:
                            dom_srcs = page.evaluate(
                                """() => {
                                    const allowRe = /(enter|18\\+|over 18|continue|accept|agree|confirm|yes|watch|play)/i;
                                    const blockRe = /(login|log in|sign in|sign up|register|exit|leave)/i;
                                    document.querySelectorAll('button, a, [role="button"], div[class*="age"], div[class*="modal"] button').forEach(el => {
                                        const txt = (el.innerText || el.textContent || '').trim();
                                        if (txt && txt.length <= 40 && allowRe.test(txt) && !blockRe.test(txt)) {
                                            el.click();
                                        }
                                    });
                                    const found = [];
                                    document.querySelectorAll('video, source').forEach(el => {
                                        const s = el.currentSrc || el.src || el.getAttribute('src');
                                        if (s && s.startsWith('http')) found.push(s);
                                        if (el.tagName === 'VIDEO') {
                                            el.muted = true;
                                            el.play().catch(() => {});
                                        }
                                    });
                                    return found;
                                }"""
                            )
                            for src_url in dom_srcs or []:
                                record_candidate(src_url, {"User-Agent": mobile_ua})
                            page.mouse.click(195, 422)
                        except Exception:
                            pass

                    page.wait_for_timeout(500)
            finally:
                browser.close()
    except Exception as e:
        logger.warning(f"Headless browser sniff failed for {page_url}: {e}")
        return None, captured_headers

    if not captured_urls:
        return None, captured_headers

    parsed_page = urlparse(page_url)
    captured_headers.setdefault("Referer", page_url)
    captured_headers.setdefault("Origin", f"{parsed_page.scheme}://{parsed_page.netloc}")

    for preferred in ("master.m3u8", "playlist.m3u8", "index.m3u8"):
        for u in captured_urls:
            if preferred in u.lower():
                return u, captured_headers

    return captured_urls[0], captured_headers


def download_hls_sync(
    url: str,
    headers: Dict[str, str],
    work_dir: Path,
    progress_callback=None,
) -> List[Path]:
    """
    Downloads an HLS (.m3u8) stream using multi-threaded yt-dlp with automatic webpage
    .m3u8 sniffing and direct FFmpeg fallback, then remuxes into MP4.
    """
    last_update = [0.0]

    def hook(d: Dict[str, Any]) -> None:
        if not progress_callback:
            return
        if d.get("status") == "downloading":
            import time
            now = time.time()
            if now - last_update[0] >= 3.0:
                last_update[0] = now
                pct_str = re.sub(r"\x1b\[[0-9;]*m", "", d.get("_percent_str", "")).strip()
                speed_str = re.sub(r"\x1b\[[0-9;]*m", "", d.get("_speed_str", "")).strip()
                if pct_str:
                    progress_callback(f"⚡ Downloading stream... **{pct_str}** ({speed_str})")

    def build_ydl_opts(req_headers: Dict[str, str]) -> Dict[str, Any]:
        return {
            "format": "bestvideo+bestaudio/best",
            "merge_output_format": "mp4",
            "outtmpl": str(work_dir / "stream.%(ext)s"),
            "ffmpeg_location": FFMPEG_PATH,
            "concurrent_fragment_downloads": 8,
            "retries": 5,
            "fragment_retries": 5,
            "nopart": True,
            "quiet": True,
            "no_warnings": True,
            "http_headers": req_headers,
            "progress_hooks": [hook],
        }

    target_url = url
    is_direct_hls = ".m3u8" in target_url.lower()
    downloaded_file: Optional[Path] = None

    # Step 1: Try yt-dlp directly (handles .m3u8 links and supported sites)
    try:
        with yt_dlp.YoutubeDL(build_ydl_opts(headers)) as ydl:
            ydl.download([target_url])

        candidates = [
            f for f in work_dir.iterdir()
            if f.is_file() and f.stem == "stream" and f.stat().st_size > 0
        ]
        if candidates:
            downloaded_file = candidates[0]
    except Exception as ydl_err:
        logger.info(f"Direct yt-dlp attempt finished without file ({ydl_err}), trying .m3u8 detection...")

    # Step 2: If a webpage URL was sent, scan HTML/JSON first, then headless browser network traffic
    if downloaded_file is None and not is_direct_hls:
        if progress_callback:
            progress_callback("🔎 Detecting `.m3u8` stream from webpage...")
        sniffed_url = sniff_m3u8_from_page(url, headers)

        if not sniffed_url and PLAYWRIGHT_AVAILABLE:
            if progress_callback:
                progress_callback("🌐 Rendering page in headless browser to catch `.m3u8`...")
            sniffed_url, headers = sniff_m3u8_with_browser(url, headers)

        if sniffed_url:
            logger.info("Detected .m3u8 stream URL from webpage.")
            target_url = sniffed_url
            is_direct_hls = True
            parsed_page = urlparse(url)
            headers.setdefault("Referer", url)
            headers.setdefault("Origin", f"{parsed_page.scheme}://{parsed_page.netloc}")

            try:
                with yt_dlp.YoutubeDL(build_ydl_opts(headers)) as ydl:
                    ydl.download([target_url])

                candidates = [
                    f for f in work_dir.iterdir()
                    if f.is_file() and f.stem == "stream" and f.stat().st_size > 0
                ]
                if candidates:
                    downloaded_file = candidates[0]
            except Exception as sniff_ydl_err:
                logger.warning(f"yt-dlp failed on detected .m3u8 ({sniff_ydl_err}), trying FFmpeg...")

    # Step 3: Direct FFmpeg HLS remuxing fallback
    if downloaded_file is None:
        if not is_direct_hls:
            raise RuntimeError(
                "Could not detect a public `.m3u8` stream on that page. Make sure you send a direct video/post link (not a profile page) and that it doesn't require login or DRM."
            )

        if progress_callback:
            progress_callback("⚡ Remuxing raw HLS stream via FFmpeg...")

        fallback_mp4 = work_dir / "ffmpeg_stream.mp4"
        header_lines = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
        ffmpeg_cmd = [
            FFMPEG_PATH,
            "-y",
            "-headers",
            header_lines,
            "-i",
            target_url,
            "-c",
            "copy",
            "-bsf:a",
            "aac_adtstoasc",
            str(fallback_mp4),
        ]
        proc = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not fallback_mp4.exists() or fallback_mp4.stat().st_size == 0:
            raise RuntimeError(
                "Could not download HLS stream. Check that the .m3u8 link is public, not DRM-protected, and hasn't expired."
            )
        downloaded_file = fallback_mp4

    # Ensure container is MP4 for universal Telegram playback
    final_mp4 = work_dir / "final_output.mp4"
    if downloaded_file.suffix.lower() != ".mp4":
        remux_cmd = [
            FFMPEG_PATH,
            "-y",
            "-i",
            str(downloaded_file),
            "-c",
            "copy",
            str(final_mp4),
        ]
        subprocess.run(remux_cmd, check=True, capture_output=True)
    else:
        downloaded_file.replace(final_mp4)

    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    return split_large_mp4(final_mp4, max_bytes)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Greets the user and shows supported HLS link formats."""
    if not update.message:
        return
    await update.message.reply_text(
        "⚡ **HLS Stream Downloader Bot Online**\n\n"
        "Send me any direct **`.m3u8` / HLS stream link** and I'll stitch it into an MP4 video for you.\n\n"
        "**Examples:**\n"
        "• `https://example.com/live/master.m3u8`\n"
        "• With custom Referer header:\n"
        "`https://example.com/video.m3u8 | referer=https://example.com/`\n\n"
        "Commands:\n"
        "• /status — Check FFmpeg & worker status",
        parse_mode="Markdown",
    )


async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Reports FFmpeg binary path, browser sniffer, and concurrency availability."""
    if not update.message:
        return
    ffmpeg_ok = bool(FFMPEG_PATH and Path(FFMPEG_PATH).exists())
    await update.message.reply_text(
        f"HLS Engine Status:\n"
        f"- FFmpeg Ready: {'Yes ✅' if ffmpeg_ok else 'No ❌'}\n"
        f"- Auto .m3u8 Browser Detector: {'Yes ✅' if PLAYWRIGHT_AVAILABLE else 'No ❌'}\n"
        f"- Max Part Size: {MAX_UPLOAD_MB} MB\n"
        f"- Worker Slots: {MAX_CONCURRENT_JOBS}"
    )


async def handle_link_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Processes incoming messages containing HLS / .m3u8 URLs."""
    msg = update.message
    if not msg or not msg.text:
        return

    stream_url, custom_headers = parse_user_input(msg.text.strip())
    if not stream_url:
        await msg.reply_text("Send a valid `http://` or `https://` `.m3u8` stream link.", parse_mode="Markdown")
        return

    is_valid, reason = validate_stream_url(stream_url)
    if not is_valid:
        await msg.reply_text(f"❌ Blocked URL: {reason}")
        return

    if download_semaphore.locked():
        await msg.reply_text("⏳ Queue is busy—your HLS download will start automatically as soon as a slot frees up...")

    async with download_semaphore:
        status_msg = await msg.reply_text("🔍 Fetching HLS playlist...")
        tmp_dir = Path(tempfile.mkdtemp(prefix="hls_job_"))
        loop = asyncio.get_running_loop()

        def on_progress(text: str) -> None:
            async def _edit():
                try:
                    await status_msg.edit_text(text, parse_mode="Markdown")
                except (BadRequest, RetryAfter):
                    pass

            asyncio.run_coroutine_threadsafe(_edit(), loop)

        try:
            video_parts = await asyncio.to_thread(
                download_hls_sync,
                stream_url,
                custom_headers,
                tmp_dir,
                on_progress,
            )

            total_parts = len(video_parts)
            for idx, part_path in enumerate(video_parts, start=1):
                size_mb = round(part_path.stat().st_size / (1024 * 1024), 1)
                part_label = f" (Part {idx}/{total_parts})" if total_parts > 1 else ""
                await status_msg.edit_text(f"📤 Uploading MP4{part_label} ({size_mb} MB)...")
                await context.bot.send_chat_action(chat_id=msg.chat_id, action=ChatAction.UPLOAD_VIDEO)

                with open(part_path, "rb") as video_file:
                    await msg.reply_video(
                        video=video_file,
                        supports_streaming=True,
                        caption=f"✅ **HLS Download Complete**{part_label} • {size_mb} MB",
                        parse_mode="Markdown",
                    )

            await status_msg.delete()

        except RuntimeError as re_err:
            await status_msg.edit_text(f"❌ {re_err}")
        except BadRequest as br_err:
            logger.error(f"Telegram upload error: {br_err}")
            await status_msg.edit_text("❌ Telegram rejected the file upload (file may exceed 50 MB).")
        except Exception as e:
            logger.error(f"Unexpected HLS error: {e}")
            await status_msg.edit_text("❌ Failed to download or mux that HLS stream.")
        finally:
            # Always clean up temporary files immediately
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    start_health_server()

    if not TELEGRAM_BOT_TOKEN:
        logger.error("STARTUP ERROR: Missing TELEGRAM_BOT_TOKEN in Render Environment Variables!")
        threading.Event().wait()
        return

    # Explicitly bind an asyncio event loop for Python 3.14+ compatibility on Render
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        application = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()
        application.add_handler(CommandHandler("start", start_command))
        application.add_handler(CommandHandler("status", status_command))
        application.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, handle_link_message)
        )

        logger.info(f"HLS Downloader bot is online (FFmpeg: {FFMPEG_PATH})...")
        application.run_polling(drop_pending_updates=True)
    except InvalidToken:
        logger.error("STARTUP ERROR: TELEGRAM_BOT_TOKEN was rejected by Telegram. Double-check your token in Render!")
        threading.Event().wait()


if __name__ == "__main__":
    main()
