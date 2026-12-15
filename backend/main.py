import os

# PyTorch's Windows CPU allocator (mimalloc) decommits freed memory only on later
# allocator activity, so an unloaded model's weights stayed committed after a model
# switch. Purge on free in the serving process; read once when torch loads below.
_PURGE_DELAY_SET = "MIMALLOC_PURGE_DELAY" not in os.environ
os.environ.setdefault("MIMALLOC_PURGE_DELAY", "0")

from fastapi import FastAPI, Request, WebSocket, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware
import os
import sys
import logging
import mimetypes
from PIL import Image
from sqlalchemy.orm import Session

# Windows Python's built-in mimetypes table often omits .webp, causing StaticFiles
# to serve thumbnails as text/plain (and GZipMiddleware to re-compress them).
mimetypes.add_type("image/webp", ".webp")

# Suppress Windows Proactor event loop connection reset errors
# These occur when WebSocket clients disconnect and are harmless but spam the logs
# Reference: https://github.com/encode/uvicorn/issues/1642
if sys.platform == 'win32':
    import asyncio

    # Custom exception handler to suppress ConnectionResetError on Windows
    def _windows_exception_handler(loop, context):
        exception = context.get('exception')
        # Suppress ConnectionResetError [WinError 10054] which occurs when
        # WebSocket clients close connections before server can shutdown socket
        if isinstance(exception, ConnectionResetError):
            return  # Silently ignore
        # For all other exceptions, use default handler
        loop.default_exception_handler(context)

    # Apply custom handler after event loop is created (in startup)
    _windows_exception_handler_installed = False

Image.MAX_IMAGE_PIXELS = None
print("[PIL] MAX_IMAGE_PIXELS limit removed (can handle large images)")

from api import router, websocket_endpoint
if _PURGE_DELAY_SET:
    os.environ.pop("MIMALLOC_PURGE_DELAY")  # training subprocesses keep mimalloc's default
from api.logs import router as logs_router
from api.routes import APP_VERSION
from api.error_handlers import register_error_handlers
from database import init_db
from config.settings import settings
from utils.logger import setup_logging

# Setup logging capture
setup_logging()

# Custom log filter to exclude specific endpoints
class EndpointFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # Exclude gpu-stats endpoint from logs
        return record.getMessage().find("/api/v1/system/gpu-stats") == -1

# Disable uvicorn access logs
logging.getLogger("uvicorn.access").disabled = True

logging.getLogger("uvicorn.access").addFilter(EndpointFilter())
logging.getLogger("uvicorn").addFilter(EndpointFilter())

init_db()

app = FastAPI(title="Stable Diffusion WebUI API", version=APP_VERSION)

# Register error handlers
register_error_handlers(app)

@app.on_event("startup")
async def startup_event():
    import asyncio
    from api.websocket import manager
    from database import GallerySessionLocal, datasets_engine, gallery_engine, hold_open, training_engine
    from database.models import UserSettings
    from core.extensions.lora_manager import lora_manager
    from core.extensions.controlnet_manager import controlnet_manager
    from core.pipeline import pipeline_manager

    for _engine in (gallery_engine, datasets_engine, training_engine):
        hold_open(_engine)

    # Install Windows exception handler to suppress WebSocket ConnectionResetError spam
    global _windows_exception_handler_installed
    if sys.platform == 'win32' and not _windows_exception_handler_installed:
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(_windows_exception_handler)
        _windows_exception_handler_installed = True

    asyncio.create_task(manager.start_sender())

    try:
        db = GallerySessionLocal()
        settings_record = db.query(UserSettings).first()
        if settings_record:
            print("[Startup] Loading user-configured directories...")
            if settings_record.lora_dirs:
                lora_manager.set_additional_dirs(settings_record.lora_dirs)
            if settings_record.controlnet_dirs:
                controlnet_manager.set_additional_dirs(settings_record.controlnet_dirs)
        db.close()
    except Exception as e:
        print(f"[Startup] Error loading user directory settings: {e}")

    async def load_model_background():
        try:
            print("[Startup] Starting background model loading...")
            # Run in thread pool to avoid blocking event loop
            await asyncio.to_thread(pipeline_manager._auto_load_last_model)
        except Exception as e:
            print(f"[Startup] Error loading model in background: {e}")

    asyncio.create_task(load_model_background())

    # Report which FP8 GEMM path this process starts in. The setting is
    # per-process (env at import, changeable at runtime through
    # POST /api/v1/system/fp8-scaled-mm) and is not persisted, so the only way an
    # operator can know which path an image came from is if the process says so.
    # Imported in a thread: the module lives under the Ideogram 4 package, whose
    # __init__ pulls the loader.
    async def report_fp8_gemm_path():
        try:
            def _state():
                from core.models.ideogram4.vendor.fp8_linear import get_scaled_mm_state
                return get_scaled_mm_state()
            state = await asyncio.to_thread(_state)
            path = ("W8A8 torch._scaled_mm (where the per-device probe accepts a "
                    "scaling mode)" if state["enabled"] else "dequantized matmul")
            print(f"[Startup] FP8 Linear GEMM path: {path} "
                  f"(enabled={state['enabled']}, origin={state['origin']}). "
                  f"Applies to weight-only FP8 checkpoints (Ideogram 4, Krea 2).")
        except Exception as e:
            print(f"[Startup] Could not report the FP8 GEMM path: {e}")

    asyncio.create_task(report_fp8_gemm_path())

    # Same for the INT8 W8A8 path (torch._int_mm, POST /api/v1/system/int8-mm).
    # Independent of the FP8 one: a checkpoint from the int8 conversion tool is
    # mixed (high-crest layers fall back to e4m3), so both settings can matter
    # for the same model and an operator needs both reported.
    async def report_int8_gemm_path():
        try:
            def _state():
                from core.models.ideogram4.vendor.int8_linear import get_int8_mm_state
                return get_int8_mm_state()
            state = await asyncio.to_thread(_state)
            path = ("W8A8 torch._int_mm (where the per-device probe succeeds and the "
                    "shape gates allow)" if state["enabled"] else "dequantized matmul")
            print(f"[Startup] INT8 Linear GEMM path: {path} "
                  f"(enabled={state['enabled']}, origin={state['origin']}). "
                  f"Applies to weight-only INT8 checkpoints (Krea 2; the "
                  f"Ideogram 4 loader does not swap Int8Linear).")
        except Exception as e:
            print(f"[Startup] Could not report the INT8 GEMM path: {e}")

    asyncio.create_task(report_int8_gemm_path())

    # Pre-scan models, LoRAs, ControlNets in background to populate cache
    async def prescan_resources():
        try:
            print("[Startup] Pre-scanning models, LoRAs, and ControlNets to populate cache...")
            from api import routes
            import asyncio

            def scan_all():
                # Scan models
                try:
                    from database import GallerySessionLocal
                    with GallerySessionLocal() as db:
                        routes.get_models(db=db, force_rescan=True)
                    print("[Startup] Models cache populated")
                except Exception as e:
                    print(f"[Startup] Error scanning models: {e}")

                # Scan LoRAs
                try:
                    lora_manager.get_available_loras(force_rescan=True)
                    print("[Startup] LoRAs cache populated")
                except Exception as e:
                    print(f"[Startup] Error scanning LoRAs: {e}")

                # Scan ControlNets
                try:
                    controlnet_manager.get_available_controlnets(force_rescan=True)
                    print("[Startup] ControlNets cache populated")
                except Exception as e:
                    print(f"[Startup] Error scanning ControlNets: {e}")

            await asyncio.to_thread(scan_all)
        except Exception as e:
            print(f"[Startup] Error in pre-scan: {e}")

    asyncio.create_task(prescan_resources())

# WebSocket endpoint BEFORE middleware (to bypass CORS)
@app.websocket("/api/v1/ws/progress")
async def websocket_route(websocket: WebSocket):
    await websocket_endpoint(websocket)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# GZip middleware: compress JSON/text responses above the size threshold.
# Primarily targets the gallery list/detail JSON payloads (uncompressed the
# summary DTO is still tens of KB per 100-row page, and the full detail
# response can carry a multi-KB parameters blob); also compresses /thumbnails
# responses for free (already-compressed PNG/WebP barely shrink further, so
# this has no meaningful cost there). This middleware has no content-type
# awareness -- it gzips ANY response body over minimum_size that doesn't
# already carry a Content-Encoding header -- so /outputs (video/audio Range
# streaming + sized previews) explicitly opts out via
# `Content-Encoding: identity` in api/media_utils.range_file_response;
# without that, gzip-ing a 206 Partial Content body would desync
# Content-Range/Content-Length from the bytes actually sent and break seeking.
app.add_middleware(GZipMiddleware, minimum_size=500)

# Include routers with versioning
app.include_router(router, prefix="/api/v1")
app.include_router(logs_router, prefix="/api/v1")

# Backward compatibility: redirect old /api/* endpoints to /api/v1/*
@app.middleware("http")
async def redirect_legacy_endpoints(request: Request, call_next):
    """Redirect old /api/* endpoints to /api/v1/* for backward compatibility"""
    path = request.url.path

    # If path starts with /api/ but NOT /api/v1/, redirect to /api/v1/
    if path.startswith("/api/") and not path.startswith("/api/v1/"):
        # Extract the part after /api/
        suffix = path[5:]  # Remove "/api/"
        new_path = f"/api/v1/{suffix}"

        # Preserve query parameters
        query_string = request.url.query
        new_url = new_path if not query_string else f"{new_path}?{query_string}"

        from fastapi.responses import RedirectResponse
        return RedirectResponse(url=new_url, status_code=308)  # 308 = Permanent Redirect, preserves method

    # Otherwise, proceed normally
    response = await call_next(request)
    return response

# Serve /outputs through a Range-aware route instead of a plain StaticFiles
# mount: starlette 0.35.1's FileResponse has no HTTP Range support (verified
# against starlette/responses.py -- Range landed in 0.36, which this project
# does not pin), so <video>/<audio> elements downloaded the whole file on
# open and could not seek. See api/media_utils.range_file_response for the
# 206/Content-Range implementation and how it keeps GZipMiddleware from
# mangling partial-content responses. Gallery perf redesign Phase 2 (Option D).
if os.path.exists(settings.outputs_dir):
    print(f"[Static] Serving /outputs -> {settings.outputs_dir} (Range-aware)")
    from api.media_utils import range_file_response

    _outputs_dir_real = os.path.realpath(settings.outputs_dir)

    # FastAPI's APIRoute (unlike plain starlette.routing.Route) does not
    # auto-add HEAD when only GET is declared, so declare both explicitly --
    # <video>/<audio> elements sometimes probe with HEAD before the first
    # Range GET.
    @app.api_route("/outputs/{file_path:path}", methods=["GET", "HEAD"])
    async def serve_output_file(file_path: str, request: Request):
        abs_path = os.path.realpath(os.path.join(_outputs_dir_real, file_path))
        # Prevent path traversal outside outputs_dir.
        if not (abs_path == _outputs_dir_real or abs_path.startswith(_outputs_dir_real + os.sep)):
            raise HTTPException(status_code=404, detail="File not found")
        return await range_file_response(request, abs_path)
else:
    print(f"[Static] WARNING: outputs_dir does not exist: {settings.outputs_dir}")

if os.path.exists(settings.thumbnails_dir):
    print(f"[Static] Serving /thumbnails -> {settings.thumbnails_dir} (immutable, identity)")
    from api.media_utils import range_file_response

    _thumbnails_dir_real = os.path.realpath(settings.thumbnails_dir)

    @app.api_route("/thumbnails/{file_path:path}", methods=["GET", "HEAD"])
    async def serve_thumbnail_file(file_path: str, request: Request):
        abs_path = os.path.realpath(os.path.join(_thumbnails_dir_real, file_path))
        if not (abs_path == _thumbnails_dir_real or abs_path.startswith(_thumbnails_dir_real + os.sep)):
            raise HTTPException(status_code=404, detail="File not found")
        return await range_file_response(
            request, abs_path, cache_control="public, max-age=31536000, immutable"
        )
else:
    print(f"[Static] WARNING: thumbnails_dir does not exist: {settings.thumbnails_dir}")

# Note: Training files (samples, checkpoints, etc.) are served via API endpoints
# using run.output_dir, not static file mounting. This allows training_dir changes
# without breaking access to old training runs.

@app.get("/")
async def root():
    return {"message": "Stable Diffusion WebUI API", "version": "0.1.0"}

def find_available_port(start_port: int, max_attempts: int = 10) -> int:
    """Find an available port starting from start_port"""
    import socket

    for port in range(start_port, start_port + max_attempts):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind((settings.host, port))
                return port
        except OSError:
            print(f"[Server] Port {port} is already in use, trying next port...")
            continue

    raise RuntimeError(f"Could not find available port in range {start_port}-{start_port + max_attempts - 1}")

def save_port_info(port: int):
    """Save port info to file for frontend to read"""
    import json
    port_info_file = os.path.join(os.path.dirname(__file__), ".port_info")
    with open(port_info_file, "w") as f:
        json.dump({"port": port, "host": settings.host}, f)
    print(f"[Server] Port info saved to {port_info_file}")

if __name__ == "__main__":
    import uvicorn

    actual_port = find_available_port(settings.port)

    if actual_port != settings.port:
        print(f"[Server] Port {settings.port} is in use, using port {actual_port} instead")

    save_port_info(actual_port)

    uvicorn.run(
        app,
        host=settings.host,
        port=actual_port,
        timeout_keep_alive=600,  # Keep connections alive for 10 minutes
        timeout_graceful_shutdown=30,  # 30 seconds for graceful shutdown
        access_log=False,  # Disable access logs
    )
