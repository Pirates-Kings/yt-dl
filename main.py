"""
AeroTube Studio — Backend Microservice
Production-grade FastAPI engine with yt-dlp, FFmpeg, Mutagen, and WebSocket telemetry.
Designed for containerized deployment on Render.
"""

import os
import re
import sys
import time
import json
import uuid
import base64
import shutil
import asyncio
import logging
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional, List, Set
from urllib.parse import urlparse, parse_qs

import httpx
import aiofiles
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect, BackgroundTasks, Depends, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

import yt_dlp
import mutagen
from mutagen.mp3 import MP3
from mutagen.id3 import ID3, APIC, TIT2, TPE1, TALB, TCON, TYER, ID3NoHeaderError
from mutagen.flac import FLAC, Picture
from mutagen.mp4 import MP4, MP4Cover

# -----------------------------------------------------------------------------
# 1. Logging and Configuration
# -----------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("aerotube-api")

# Environment settings
ALLOWED_ORIGINS_ENV = os.getenv("ALLOWED_ORIGINS", "*")
MAX_CONCURRENT_JOBS = int(os.getenv("MAX_CONCURRENT_JOBS", "3"))
RATE_LIMIT_PER_MINUTE = os.getenv("RATE_LIMIT_PER_MINUTE", "60")
YT_COOKIES_B64 = os.getenv("YT_COOKIES_B64", "")
SPONSORBLOCK_DEFAULT = os.getenv("SPONSORBLOCK_CATEGORIES", "sponsor,selfpromo,intro,outro")
API_AUTH_KEY = os.getenv("API_AUTH_KEY", "")  # Optional API Key gating
TEMP_BASE_DIR = Path(tempfile.gettempdir()) / "aerotube_workspaces"
TEMP_BASE_DIR.mkdir(parents=True, exist_ok=True)

# Parse allowed origins
if ALLOWED_ORIGINS_ENV.strip() == "*":
    origins_list = ["*"]
else:
    origins_list = [o.strip() for o in ALLOWED_ORIGINS_ENV.split(",") if o.strip()]

# Rate limiter setup
limiter = Limiter(key_func=get_remote_address, default_limits=[f"{RATE_LIMIT_PER_MINUTE}/minute"])

# Concurrency semaphore
job_semaphore = asyncio.Semaphore(MAX_CONCURRENT_JOBS)

# -----------------------------------------------------------------------------
# 2. FastAPI App Setup
# -----------------------------------------------------------------------------
app = FastAPI(
    title="AeroTube Studio API",
    description="High-performance media archiving microservice with live WebSocket telemetry.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Add CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins_list if "*" not in origins_list else ["*"],
    allow_origin_regex=r"^https://.*\.netlify\.app$" if "*" not in origins_list else None,
    allow_credentials=True if "*" not in origins_list else False,
    allow_methods=["GET", "POST", "OPTIONS", "DELETE"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition", "Content-Length", "X-Job-Id"]
)

# -----------------------------------------------------------------------------
# 3. Security & Validation Utilities
# -----------------------------------------------------------------------------
ALLOWED_DOMAINS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be"
}

def validate_youtube_url(url: str) -> str:
    """Validate that the URL belongs strictly to YouTube domains."""
    if not url or not isinstance(url, str):
        raise HTTPException(status_code=400, detail="A valid URL string is required.")
    
    clean_url = url.strip()
    try:
        parsed = urlparse(clean_url)
    except Exception:
        raise HTTPException(status_code=400, detail="Malformed URL.")
    
    if parsed.scheme not in ("http", "https"):
        raise HTTPException(status_code=400, detail="URL must use http or https.")
        
    netloc = parsed.netloc.lower()
    # Strip port if any
    if ":" in netloc:
        netloc = netloc.split(":")[0]
        
    if netloc not in ALLOWED_DOMAINS:
        raise HTTPException(
            status_code=400,
            detail=f"Domain '{netloc}' is not allowed. Only official YouTube links are supported."
        )
    return clean_url

def check_auth(request: Request):
    """Check optional API Auth Key if configured."""
    if not API_AUTH_KEY:
        return True
    auth_header = request.headers.get("X-API-Key") or request.query_params.get("auth_key")
    if auth_header != API_AUTH_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized: Invalid API Key.")
    return True

def parse_time_seconds(time_str: Optional[str]) -> Optional[float]:
    """Parse time format HH:MM:SS, MM:SS, or SSS into seconds."""
    if not time_str or not time_str.strip():
        return None
    time_str = time_str.strip()
    parts = time_str.split(":")
    try:
        if len(parts) == 1:
            return float(parts[0])
        elif len(parts) == 2:
            return float(parts[0]) * 60 + float(parts[1])
        elif len(parts) == 3:
            return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        else:
            return None
    except ValueError:
        return None

# -----------------------------------------------------------------------------
# 4. Data Models
# -----------------------------------------------------------------------------
class InfoRequest(BaseModel):
    url: str
    cookies_text: Optional[str] = None

class JobCreateRequest(BaseModel):
    url: str
    mode: str = Field("video", description="'video' or 'audio'")
    video_format: str = Field("mp4", description="'mp4', 'mkv', 'webm'")
    quality: str = Field("best", description="Resolution (e.g. '2160', '1440', '1080', '720', '480', 'best') or '320' for audio")
    audio_format: str = Field("mp3", description="'mp3', 'flac', 'wav', 'm4a'")
    trim_start: Optional[str] = Field(None, description="Start time (e.g. '00:01:15' or '75')")
    trim_end: Optional[str] = Field(None, description="End time (e.g. '00:02:30' or '150')")
    sponsorblock: bool = Field(False, description="Enable SponsorBlock segment removal")
    sponsorblock_categories: Optional[str] = Field(None, description="Comma-separated categories")
    embed_subtitles: bool = Field(False, description="Embed subtitles if available")
    subtitles_lang: str = Field("en", description="Subtitle language code")
    embed_thumbnail: bool = Field(True, description="Embed thumbnail as album art (audio) or cover")
    cookies_text: Optional[str] = Field(None, description="Per-request raw cookies.txt content")

    @field_validator("url")
    def validate_url(cls, v):
        return validate_youtube_url(v)

class JobStatusResponse(BaseModel):
    job_id: str
    url: str
    mode: str
    status: str
    stage: str
    percent: float
    speed_mbps: float
    eta_seconds: int
    downloaded_bytes: int
    total_bytes: int
    file_name: Optional[str] = None
    file_size: Optional[int] = None
    mime_type: Optional[str] = None
    error_message: Optional[str] = None
    created_at: float
    completed_at: Optional[float] = None

# -----------------------------------------------------------------------------
# 5. In-Memory Job Registry & WebSocket Broadcaster
# -----------------------------------------------------------------------------
class JobState:
    def __init__(self, job_id: str, request: JobCreateRequest):
        self.job_id = job_id
        self.request = request
        self.status = "queued"  # queued, extracting, downloading, converting, tagging, complete, error, cancelled
        self.stage = "Queued in task manager"
        self.percent = 0.0
        self.speed_mbps = 0.0
        self.eta_seconds = 0
        self.downloaded_bytes = 0
        self.total_bytes = 0
        self.file_name: Optional[str] = None
        self.file_path: Optional[Path] = None
        self.file_size: Optional[int] = None
        self.mime_type: Optional[str] = None
        self.error_message: Optional[str] = None
        self.created_at = time.time()
        self.completed_at: Optional[float] = None
        self.workspace_dir = TEMP_BASE_DIR / job_id
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.subscribers: Set[WebSocket] = set()
        self.task: Optional[asyncio.Task] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "url": self.request.url,
            "mode": self.request.mode,
            "status": self.status,
            "stage": self.stage,
            "percent": round(self.percent, 2),
            "speed_mbps": round(self.speed_mbps, 2),
            "eta_seconds": int(self.eta_seconds),
            "downloaded_bytes": self.downloaded_bytes,
            "total_bytes": self.total_bytes,
            "file_name": self.file_name,
            "file_size": self.file_size,
            "mime_type": self.mime_type,
            "error_message": self.error_message,
            "created_at": self.created_at,
            "completed_at": self.completed_at
        }

    async def broadcast(self):
        """Broadcast state updates to all active WebSocket listeners."""
        if not self.subscribers:
            return
        payload = json.dumps({"type": "telemetry", "data": self.to_dict()})
        dead_sockets = []
        for ws in self.subscribers:
            try:
                await ws.send_text(payload)
            except Exception:
                dead_sockets.append(ws)
        for dead in dead_sockets:
            self.subscribers.discard(dead)

# Global in-memory registry
jobs_registry: Dict[str, JobState] = {}

# Background job garbage collector (purges records older than 1 hour)
async def cleanup_stale_jobs():
    while True:
        try:
            await asyncio.sleep(300)  # every 5 minutes
            now = time.time()
            stale_ids = []
            for j_id, j_state in list(jobs_registry.items()):
                if now - j_state.created_at > 3600:  # 1 hour
                    stale_ids.append(j_id)
            for j_id in stale_ids:
                j_state = jobs_registry.pop(j_id, None)
                if j_state and j_state.workspace_dir.exists():
                    shutil.rmtree(j_state.workspace_dir, ignore_errors=True)
                logger.info(f"Cleaned up stale job workspace: {j_id}")
        except Exception as e:
            logger.error(f"Error in cleanup task: {e}")

@app.on_event("startup")
async def on_startup():
    asyncio.create_task(cleanup_stale_jobs())
    logger.info("AeroTube API initialized. Ephemeral storage ready.")

# -----------------------------------------------------------------------------
# 6. YouTube Helper & Cookie Management
# -----------------------------------------------------------------------------
def get_cookiefile_for_job(workspace: Path, client_cookies: Optional[str]) -> Optional[str]:
    """Write temporary cookies.txt for this specific job if available."""
    cookie_content = None
    if client_cookies and client_cookies.strip():
        cookie_content = client_cookies.strip()
    elif YT_COOKIES_B64 and YT_COOKIES_B64.strip():
        try:
            cookie_content = base64.b64decode(YT_COOKIES_B64.strip()).decode("utf-8")
        except Exception as e:
            logger.warning(f"Failed to decode YT_COOKIES_B64: {e}")

    if cookie_content:
        cookie_file = workspace / "cookies.txt"
        with open(cookie_file, "w", encoding="utf-8") as f:
            f.write(cookie_content)
        return str(cookie_file)
    return None

def extract_video_id(url: str) -> Optional[str]:
    """Extract 11-char YouTube video ID from various formats."""
    parsed = urlparse(url)
    if "youtu.be" in parsed.netloc:
        return parsed.path.strip("/")
    if "youtube.com" in parsed.netloc:
        qs = parse_qs(parsed.query)
        if "v" in qs:
            return qs["v"][0]
        if parsed.path.startswith("/shorts/"):
            return parsed.path.split("/")[2]
        if parsed.path.startswith("/live/"):
            return parsed.path.split("/")[2]
    return None

def friendly_error_message(err: Exception) -> str:
    """Classify common YouTube bot-detection and format errors into actionable messages."""
    err_str = str(err).lower()
    if "sign in to confirm you're not a bot" in err_str or "bot" in err_str or "loginrequired" in err_str:
        return (
            "YouTube Bot Check Triggered: Render's datacenter IP was blocked by YouTube. "
            "Please paste or upload your exported cookies.txt in the Cookie Settings modal to authenticate."
        )
    if "private video" in err_str or "this video is private" in err_str:
        return "This video is private. Provide authenticated cookies.txt to access private/member videos."
    if "video unavailable" in err_str or "not available" in err_str:
        return "Video is unavailable or has been removed from YouTube."
    if "members-only" in err_str:
        return "This is a members-only video. Upload cookies.txt from a subscribed YouTube account."
    if "http error 429" in err_str or "too many requests" in err_str:
        return "YouTube rate limit reached (HTTP 429). Please wait a moment or supply cookies."
    return f"Processing Error: {str(err)}"

# -----------------------------------------------------------------------------
# 7. Metadata Extraction & Thumbnail Cascades
# -----------------------------------------------------------------------------
@app.get("/healthz")
async def health_check():
    """Render health check endpoint."""
    return {
        "status": "ok",
        "service": "AeroTube Studio API",
        "version": "1.0.0",
        "timestamp": time.time(),
        "active_jobs": len(jobs_registry),
        "max_concurrent_jobs": MAX_CONCURRENT_JOBS
    }

@app.post("/api/info")
@limiter.limit(f"{RATE_LIMIT_PER_MINUTE}/minute")
async def fetch_media_info(req: InfoRequest, request: Request, authorized: bool = Depends(check_auth)):
    """Fetch video or playlist metadata and available resolutions without downloading."""
    url = validate_youtube_url(req.url)
    temp_workspace = TEMP_BASE_DIR / f"info_{uuid.uuid4().hex[:8]}"
    temp_workspace.mkdir(parents=True, exist_ok=True)
    cookie_path = get_cookiefile_for_job(temp_workspace, req.cookies_text)

    ydl_opts = {
        "extract_flat": "in_playlist",
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
    }
    if cookie_path:
        ydl_opts["cookiefile"] = cookie_path

    try:
        loop = asyncio.get_running_loop()
        def extract():
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                return ydl.extract_info(url, download=False)

        info = await loop.run_in_executor(None, extract)
        if not info:
            raise HTTPException(status_code=404, detail="Could not retrieve metadata for URL.")

        is_playlist = info.get("_type") == "playlist" or "entries" in info
        
        if is_playlist:
            entries = []
            for item in (info.get("entries") or []):
                if not item:
                    continue
                v_id = item.get("id") or extract_video_id(item.get("url") or "")
                thumb = item.get("thumbnail") or (f"https://img.youtube.com/vi/{v_id}/hqdefault.jpg" if v_id else "")
                entries.append({
                    "id": v_id,
                    "title": item.get("title", "Unknown Title"),
                    "duration": item.get("duration", 0),
                    "uploader": item.get("uploader", "Unknown Artist"),
                    "url": item.get("url") or (f"https://www.youtube.com/watch?v={v_id}" if v_id else url),
                    "thumbnail": thumb
                })
            
            return {
                "type": "playlist",
                "title": info.get("title", "YouTube Playlist"),
                "uploader": info.get("uploader", "Various Artists"),
                "total_items": len(entries),
                "entries": entries
            }
        else:
            v_id = info.get("id")
            # Build formats catalog
            available_resolutions = set()
            formats_raw = info.get("formats") or []
            for f in formats_raw:
                h = f.get("height")
                if h and isinstance(h, int):
                    available_resolutions.add(h)
            
            sorted_res = sorted(list(available_resolutions), reverse=True)
            res_options = [f"{r}p" for r in sorted_res if r >= 144]

            # Highest resolution thumbnail fallback ladder
            thumbnail_url = info.get("thumbnail")
            if v_id and not thumbnail_url:
                thumbnail_url = f"https://img.youtube.com/vi/{v_id}/maxresdefault.jpg"

            return {
                "type": "video",
                "id": v_id,
                "title": info.get("title", "Unknown Video"),
                "uploader": info.get("uploader", "Unknown Channel"),
                "duration": info.get("duration", 0),
                "description": (info.get("description") or "")[:300],
                "thumbnail": thumbnail_url,
                "views": info.get("view_count", 0),
                "resolutions": res_options if res_options else ["1080p", "720p", "480p", "360p"],
                "audio_bitrates": ["320 kbps (MP3)", "Lossless (FLAC)", "Uncompressed (WAV)", "AAC (M4A)"],
                "has_subtitles": bool(info.get("subtitles") or info.get("automatic_captions"))
            }

    except Exception as e:
        logger.error(f"Error fetching info for {url}: {e}")
        shutil.rmtree(temp_workspace, ignore_errors=True)
        raise HTTPException(status_code=400, detail=friendly_error_message(e))
    finally:
        shutil.rmtree(temp_workspace, ignore_errors=True)

@app.get("/api/thumbnail")
async def proxy_thumbnail(url: Optional[str] = None, v: Optional[str] = None):
    """High-resolution thumbnail proxy with cascading fallbacks."""
    video_id = v
    if not video_id and url:
        video_id = extract_video_id(url)
        
    if not video_id:
        raise HTTPException(status_code=400, detail="Missing YouTube video URL or 'v' parameter.")

    # Cascading ladder
    ladder = [
        f"https://img.youtube.com/vi/{video_id}/maxresdefault.jpg",
        f"https://img.youtube.com/vi/{video_id}/sddefault.jpg",
        f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg",
        f"https://img.youtube.com/vi/{video_id}/mqdefault.jpg"
    ]

    async with httpx.AsyncClient(timeout=8.0) as client:
        for candidate in ladder:
            try:
                resp = await client.get(candidate)
                if resp.status_code == 200 and len(resp.content) > 1000:  # Valid image content
                    return Response(
                        content=resp.content,
                        media_type="image/jpeg",
                        headers={
                            "Cache-Control": "public, max-age=86400",
                            "Access-Control-Allow-Origin": "*"
                        }
                    )
            except Exception:
                continue

    raise HTTPException(status_code=404, detail="Thumbnail not found.")

# -----------------------------------------------------------------------------
# 8. Audio Tagging & Mutagen Enrichment
# -----------------------------------------------------------------------------
def enrich_audio_metadata(file_path: Path, meta: Dict[str, Any], thumbnail_path: Optional[Path]):
    """Inject ID3 / Vorbis tags and embed album art into converted audio files."""
    try:
        title = meta.get("title", "Unknown Title")
        artist = meta.get("artist") or meta.get("uploader") or "Unknown Artist"
        album = meta.get("album") or meta.get("title") or "AeroTube Studio Archive"
        
        ext = file_path.suffix.lower()
        thumb_bytes = None
        mime_type = "image/jpeg"
        if thumbnail_path and thumbnail_path.exists():
            thumb_bytes = thumbnail_path.read_bytes()
            if thumbnail_path.suffix.lower() == ".png":
                mime_type = "image/png"

        if ext == ".mp3":
            try:
                audio = MP3(file_path, ID3=ID3)
            except ID3NoHeaderError:
                audio = MP3(file_path)
                audio.add_tags()
            
            audio.tags.add(TIT2(encoding=3, text=title))
            audio.tags.add(TPE1(encoding=3, text=artist))
            audio.tags.add(TALB(encoding=3, text=album))
            
            if thumb_bytes:
                audio.tags.add(APIC(
                    encoding=3,
                    mime=mime_type,
                    type=3,  # Cover (front)
                    desc="Cover",
                    data=thumb_bytes
                ))
            audio.save()

        elif ext == ".flac":
            audio = FLAC(file_path)
            audio["title"] = title
            audio["artist"] = artist
            audio["album"] = album
            if thumb_bytes:
                pic = Picture()
                pic.type = 3
                pic.mime = mime_type
                pic.desc = "Cover"
                pic.data = thumb_bytes
                audio.clear_pictures()
                audio.add_picture(pic)
            audio.save()

        elif ext == ".m4a":
            audio = MP4(file_path)
            audio["\xa9nam"] = title
            audio["\xa9ART"] = artist
            audio["\xa9alb"] = album
            if thumb_bytes:
                fmt = MP4Cover.FORMAT_PNG if mime_type == "image/png" else MP4Cover.FORMAT_JPEG
                audio["covr"] = [MP4Cover(thumb_bytes, imageformat=fmt)]
            audio.save()

        logger.info(f"Metadata and art embedded successfully for {file_path.name}")
    except Exception as e:
        logger.warning(f"Could not enrich audio metadata for {file_path.name}: {e}")

# -----------------------------------------------------------------------------
# 9. Asynchronous Job Worker
# -----------------------------------------------------------------------------
async def run_download_job(job_state: JobState):
    """Execute the yt-dlp download pipeline with progress hooks and postprocessing."""
    async with job_semaphore:
        req = job_state.request
        workspace = job_state.workspace_dir
        cookie_path = get_cookiefile_for_job(workspace, req.cookies_text)
        
        loop = asyncio.get_running_loop()

        def progress_hook(d):
            try:
                status = d.get("status")
                if status == "downloading":
                    job_state.status = "downloading"
                    job_state.stage = "Downloading media streams..."
                    downloaded = d.get("downloaded_bytes") or 0
                    total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                    speed = d.get("speed") or 0.0
                    eta = d.get("eta") or 0
                    
                    job_state.downloaded_bytes = int(downloaded)
                    job_state.total_bytes = int(total)
                    job_state.speed_mbps = float(speed) / (1024 * 1024) if speed else 0.0
                    job_state.eta_seconds = int(eta) if eta else 0
                    if total > 0:
                        job_state.percent = min(99.0, (downloaded / total) * 100.0)
                    
                    # Schedule broadcast
                    asyncio.run_coroutine_threadsafe(job_state.broadcast(), loop)
                elif status == "finished":
                    job_state.status = "converting"
                    job_state.stage = "Merging & converting with FFmpeg..."
                    job_state.percent = 95.0
                    asyncio.run_coroutine_threadsafe(job_state.broadcast(), loop)
            except Exception as ex:
                logger.error(f"Error in progress hook: {ex}")

        # Construct yt-dlp options dictionary
        out_template = str(workspace / "%(title).200B [%(id)s].%(ext)s")
        
        ydl_opts: Dict[str, Any] = {
            "outtmpl": out_template,
            "progress_hooks": [progress_hook],
            "quiet": True,
            "no_warnings": True,
            "nocheckcertificate": True,
            "writethumbnail": req.embed_thumbnail,
        }

        if cookie_path:
            ydl_opts["cookiefile"] = cookie_path

        # Trimming config
        trim_start_sec = parse_time_seconds(req.trim_start)
        trim_end_sec = parse_time_seconds(req.trim_end)
        if trim_start_sec is not None or trim_end_sec is not None:
            start_val = trim_start_sec if trim_start_sec is not None else 0
            end_val = trim_end_sec if trim_end_sec is not None else "inf"
            ydl_opts["download_ranges"] = yt_dlp.utils.download_range_func(None, [(start_val, end_val)])
            logger.info(f"Precision trimming applied: {start_val}s to {end_val}s")

        # SponsorBlock config
        if req.sponsorblock:
            cats = req.sponsorblock_categories or SPONSORBLOCK_DEFAULT
            cat_list = [c.strip() for c in cats.split(",") if c.strip()]
            ydl_opts["sponsorblock_remove"] = cat_list
            logger.info(f"SponsorBlock enabled with categories: {cat_list}")

        # Subtitles config
        if req.embed_subtitles:
            ydl_opts["writesubtitles"] = True
            ydl_opts["subtitleslangs"] = [req.subtitles_lang or "en"]
            ydl_opts["embedsubtitles"] = True

        postprocessors = []

        if req.mode == "audio":
            # Audio mode
            target_fmt = req.audio_format.lower()
            if target_fmt not in ["mp3", "flac", "wav", "m4a"]:
                target_fmt = "mp3"
            
            ydl_opts["format"] = "bestaudio/best"
            pp_audio = {
                "key": "FFmpegExtractAudio",
                "preferredcodec": target_fmt,
            }
            if target_fmt == "mp3":
                pp_audio["preferredquality"] = "320"
            postprocessors.append(pp_audio)
        else:
            # Video mode (MP4 / MKV / WebM)
            target_v_fmt = getattr(req, "video_format", "mp4").lower()
            if target_v_fmt not in ["mp4", "mkv", "webm"]:
                target_v_fmt = "mp4"

            q = req.quality.lower().replace("p", "")
            if q == "best" or not q.isdigit():
                if target_v_fmt == "mp4":
                    ydl_opts["format"] = "bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio/best"
                else:
                    ydl_opts["format"] = "bestvideo+bestaudio/best"
            else:
                height = int(q)
                if target_v_fmt == "mp4":
                    ydl_opts["format"] = f"bestvideo[height<={height}][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<={height}]+bestaudio/best[height<={height}]/best"
                else:
                    ydl_opts["format"] = f"bestvideo[height<={height}]+bestaudio/best[height<={height}]/best"
            
            ydl_opts["merge_output_format"] = target_v_fmt
            
            # For MP4 output, ensure universal audio stream compatibility (AAC)
            if target_v_fmt == "mp4":
                ydl_opts["postprocessor_args"] = {
                    "Merger": ["-c:a", "aac", "-b:a", "192k"]
                }

        if postprocessors:
            ydl_opts["postprocessors"] = postprocessors

        # Execution in executor
        job_state.status = "extracting"
        job_state.stage = "Extracting video stream specifications..."
        await job_state.broadcast()

        def execute_yt_dlp():
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info_dict = ydl.extract_info(req.url, download=True)
                return info_dict

        try:
            info_result = await loop.run_in_executor(None, execute_yt_dlp)
            
            # Locate created output file
            workspace_files = list(workspace.glob("*"))
            media_files = [
                f for f in workspace_files 
                if f.is_file() and not f.name.endswith(".txt") and not f.name.endswith(".jpg") and not f.name.endswith(".png") and not f.name.endswith(".webp") and not f.name.endswith(".part") and not f.name.endswith(".ytdl")
            ]

            if not media_files:
                raise Exception("Media stream download completed but output file could not be located in workspace.")

            # Select the largest non-part file (the merged final result)
            target_file = max(media_files, key=lambda f: f.stat().st_size)
            job_state.file_path = target_file
            job_state.file_name = target_file.name
            job_state.file_size = target_file.stat().st_size

            # Post-enrichment with mutagen if audio
            if req.mode == "audio":
                job_state.status = "tagging"
                job_state.stage = "Embedding ID3 metadata & high-res artwork..."
                await job_state.broadcast()
                
                # Locate downloaded thumbnail
                thumb_candidates = list(workspace.glob("*.jpg")) + list(workspace.glob("*.png")) + list(workspace.glob("*.webp"))
                thumb_file = thumb_candidates[0] if thumb_candidates else None
                enrich_audio_metadata(target_file, info_result or {}, thumb_file)

            # Determine MIME type
            ext = target_file.suffix.lower()
            mime_map = {
                ".mp4": "video/mp4",
                ".mkv": "video/x-matroska",
                ".webm": "video/webm",
                ".mp3": "audio/mpeg",
                ".flac": "audio/flac",
                ".wav": "audio/wav",
                ".m4a": "audio/mp4"
            }
            job_state.mime_type = mime_map.get(ext, "application/octet-stream")

            job_state.status = "complete"
            job_state.stage = "Ready for download"
            job_state.percent = 100.0
            job_state.completed_at = time.time()
            await job_state.broadcast()
            logger.info(f"Job {job_state.job_id} successfully completed: {job_state.file_name} ({job_state.file_size} bytes)")

        except Exception as err:
            logger.error(f"Job {job_state.job_id} failed: {err}")
            job_state.status = "error"
            job_state.stage = "Download Failed"
            job_state.error_message = friendly_error_message(err)
            await job_state.broadcast()

# -----------------------------------------------------------------------------
# 10. Job Management Endpoints
# -----------------------------------------------------------------------------
@app.post("/api/jobs", response_model=JobStatusResponse)
@limiter.limit(f"{RATE_LIMIT_PER_MINUTE}/minute")
async def create_job(req: JobCreateRequest, request: Request, background_tasks: BackgroundTasks, authorized: bool = Depends(check_auth)):
    """Create a new media download job and schedule background worker."""
    job_id = uuid.uuid4().hex
    job_state = JobState(job_id=job_id, request=req)
    jobs_registry[job_id] = job_state

    # Start task
    job_state.task = asyncio.create_task(run_download_job(job_state))
    return job_state.to_dict()

@app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    """Query current status of a download job."""
    job = jobs_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found or expired.")
    return job.to_dict()

@app.delete("/api/jobs/{job_id}")
async def cancel_job(job_id: str):
    """Cancel and cleanup an active or finished job."""
    job = jobs_registry.pop(job_id, None)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.task and not job.task.done():
        job.task.cancel()
    if job.workspace_dir.exists():
        shutil.rmtree(job.workspace_dir, ignore_errors=True)
    return {"status": "cancelled", "job_id": job_id}

@app.get("/api/jobs/{job_id}/file")
async def stream_download_file(job_id: str, background_tasks: BackgroundTasks):
    """Stream the finished file to the browser with chunked transfer, then auto-delete workspace."""
    job = jobs_registry.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found or expired.")
    if job.status != "complete" or not job.file_path or not job.file_path.exists():
        raise HTTPException(status_code=400, detail=f"Job is not complete. Current status: {job.status}")

    file_path = job.file_path
    file_size = job.file_size or file_path.stat().st_size
    filename = job.file_name or file_path.name
    mime = job.mime_type or "application/octet-stream"

    async def file_streamer():
        chunk_size = 1024 * 1024  # 1MB chunks
        try:
            async with aiofiles.open(file_path, mode="rb") as f:
                while True:
                    chunk = await f.read(chunk_size)
                    if not chunk:
                        break
                    yield chunk
        finally:
            # Self-cleanup after stream completes
            try:
                jobs_registry.pop(job_id, None)
                if job.workspace_dir.exists():
                    shutil.rmtree(job.workspace_dir, ignore_errors=True)
                logger.info(f"Ephemeral cleanup completed for streamed job: {job_id}")
            except Exception as e:
                logger.error(f"Error during file cleanup for job {job_id}: {e}")

    # Sanitize filename for header
    safe_filename = re.sub(r'[^\w\-. ]', '_', filename)

    headers = {
        "Content-Disposition": f'attachment; filename="{safe_filename}"',
        "Content-Length": str(file_size),
        "X-Job-Id": job_id,
        "Cache-Control": "no-cache"
    }

    return StreamingResponse(file_streamer(), media_type=mime, headers=headers)

# -----------------------------------------------------------------------------
# 11. WebSocket Live Telemetry Channel
# -----------------------------------------------------------------------------
@app.websocket("/ws/jobs/{job_id}")
async def websocket_job_telemetry(websocket: WebSocket, job_id: str):
    """Live WebSocket channel for real-time download progress, speed, ETA, and state."""
    await websocket.accept()
    job = jobs_registry.get(job_id)
    if not job:
        await websocket.send_text(json.dumps({
            "type": "error",
            "message": "Job not found or already completed/expired."
        }))
        await websocket.close()
        return

    job.subscribers.add(websocket)
    # Send initial state
    await websocket.send_text(json.dumps({
        "type": "initial",
        "data": job.to_dict()
    }))

    try:
        while True:
            # Handle incoming ping / messages from client
            msg_text = await websocket.receive_text()
            try:
                msg_data = json.loads(msg_text)
                if msg_data.get("type") == "ping":
                    await websocket.send_text(json.dumps({"type": "pong", "time": time.time()}))
            except Exception:
                pass
    except WebSocketDisconnect:
        job.subscribers.discard(websocket)
    except Exception as e:
        logger.warning(f"WebSocket telemetry error for job {job_id}: {e}")
        job.subscribers.discard(websocket)

# -----------------------------------------------------------------------------
# 12. Main Entry Point for Local Development
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
