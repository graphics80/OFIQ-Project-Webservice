"""OFIQ Face Image Quality Assessment webservice."""

import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse

# Configure logging early so lifespan messages are visible
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("ofiq")

# The pybind11 module is installed to /app/lib/
sys.path.insert(0, os.environ.get("OFIQ_LIB_DIR", "/app/lib"))
import ofiq_pybind  # noqa: E402

OFIQ_CONFIG_DIR = os.environ.get("OFIQ_CONFIG_DIR", "/app/data")
OFIQ_CONFIG_FILE = os.environ.get("OFIQ_CONFIG_FILE", "ofiq_config.jaxn")

MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB

_initialized = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize OFIQ once at startup."""
    global _initialized
    loop = asyncio.get_running_loop()
    try:
        logger.info("Initializing OFIQ (config_dir=%s, config_file=%s)...",
                     OFIQ_CONFIG_DIR, OFIQ_CONFIG_FILE)
        await loop.run_in_executor(
            None,
            ofiq_pybind.initialize,
            OFIQ_CONFIG_DIR,
            OFIQ_CONFIG_FILE,
        )
        _initialized = True
        logger.info("OFIQ initialized successfully")
    except Exception as exc:
        logger.critical("OFIQ initialization failed: %s", exc, exc_info=True)
        raise
    yield


app = FastAPI(
    title="OFIQ Face Quality API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/validate")
async def validate_image(image: UploadFile = File(...)) -> JSONResponse:
    """Accept a face image and return OFIQ quality assessment as JSON."""
    if not _initialized:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OFIQ not yet initialized. Please wait.",
        )

    # Read one extra byte to detect oversized uploads without buffering the whole stream
    raw_bytes = await image.read(MAX_IMAGE_BYTES + 1)
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds maximum allowed size of {MAX_IMAGE_BYTES // (1024 * 1024)} MB.",
        )
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty image upload.",
        )

    loop = asyncio.get_running_loop()
    try:
        result: dict[str, Any] = await loop.run_in_executor(
            None, ofiq_pybind.assess_image_bytes, raw_bytes
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return JSONResponse(content=result)
