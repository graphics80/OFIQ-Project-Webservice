"""OFIQ Face Image Quality Assessment webservice."""

import asyncio
import json
import logging
import os
import re
import sys
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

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

# ---------------------------------------------------------------------------
# All output measure keys produced by OFIQ (from QualityMeasure C++ enum).
# Used for documentation and request validation.
# ---------------------------------------------------------------------------
_ALL_OUTPUT_MEASURE_KEYS: list[str] = [
    "UnifiedQualityScore",
    "BackgroundUniformity", "IlluminationUniformity",
    "LuminanceMean", "LuminanceVariance",
    "UnderExposurePrevention", "OverExposurePrevention", "DynamicRange", "NaturalColour",
    "Sharpness", "CompressionArtifacts",
    "SingleFacePresent", "EyesOpen", "MouthClosed", "EyesVisible",
    "MouthOcclusionPrevention", "FaceOcclusionPrevention", "NoHeadCoverings",
    "InterEyeDistance", "HeadSize",
    "LeftwardCropOfTheFaceImage", "RightwardCropOfTheFaceImage",
    "MarginAboveOfTheFaceImage", "MarginBelowOfTheFaceImage",
    "HeadPoseYaw", "HeadPosePitch", "HeadPoseRoll",
    "ExpressionNeutrality",
]


def _read_config_measures() -> list[str]:
    """Parse ofiq_config.jaxn (JAXN = JSON + // comments) and return the
    umbrella measure names listed under config.measures."""
    path = os.path.join(OFIQ_CONFIG_DIR, OFIQ_CONFIG_FILE)
    try:
        with open(path) as f:
            text = f.read()
        # Strip single-line // comments (JAXN extension over JSON)
        text = re.sub(r"//[^\n]*", "", text)
        data = json.loads(text)
        return list(dict.fromkeys(data.get("config", {}).get("measures", [])))  # dedupe, keep order
    except Exception as exc:
        logger.warning("Could not parse config measures from %s: %s", path, exc)
        return []

# =============================================================================
# Pydantic response models
# =============================================================================

# ---------------------------------------------------------------------------
# Return-code reference values (documented as module-level constants so they
# appear in the OpenAPI descriptions below).
# ---------------------------------------------------------------------------
#
# Top-level OFIQ ReturnCode  (maps to `return_code` in QualityResponse)
# -----------------------------------------------------------------------
#   0   Success                       — Assessment completed without errors.
#   1   ImageReadingError             — Failed to decode/read the image.
#   2   ImageWritingError             — Failed to write image (internal).
#   3   MissingConfigParamError       — A required config key is absent.
#   4   UnknownConfigParamError       — An unrecognised config key was found.
#   5   FaceDetectionError            — No face could be detected.
#   6   FaceLandmarkExtractionError   — Landmark extraction failed.
#   7   FaceOcclusionSegmentationError— Occlusion segmentation failed.
#   8   FaceParsingError              — Face parsing failed.
#   9   UnknownError                  — Catch-all error.
#  10   QualityAssessmentError        — ≥1 measure failed; partial results returned.
#  11   NotImplemented                — Requested function not implemented.
#  12   MissingConfigFileError        — Config file missing or path invalid.
#
# Per-measure QualityMeasureReturnCode  (maps to `code` inside each measure)
# --------------------------------------------------------------------------
#   0   Success          — Measure computed successfully.
#   1   FailureToAssess  — Measure could not be computed; scalar will be -1.
#   2   NotInitialized   — Measure was never initialised.


_RETURN_CODE_DESC = """\
Top-level OFIQ `ReturnCode` integer:

| Code | Name | Meaning |
|---|---|---|
| 0 | Success | Assessment completed without errors |
| 1 | ImageReadingError | Failed to decode / read the image |
| 2 | ImageWritingError | Failed to write image (internal use) |
| 3 | MissingConfigParamError | A required configuration key is absent |
| 4 | UnknownConfigParamError | An unrecognised configuration key was found |
| 5 | FaceDetectionError | No face could be detected in the image |
| 6 | FaceLandmarkExtractionError | Landmark extraction failed |
| 7 | FaceOcclusionSegmentationError | Occlusion segmentation failed |
| 8 | FaceParsingError | Face parsing model failed |
| 9 | UnknownError | Catch-all / unexpected error |
| 10 | QualityAssessmentError | ≥1 measure failed; partial results are still returned |
| 11 | NotImplemented | Requested function is not implemented |
| 12 | MissingConfigFileError | Config file is missing or the path is invalid |
"""

_MEASURE_CODE_DESC = """\
Per-measure `QualityMeasureReturnCode`:

| Code | Name | Meaning |
|---|---|---|
| 0 | Success | Measure computed successfully |
| 1 | FailureToAssess | Measure could not be computed; `scalar` will be **-1** |
| 2 | NotInitialized | Measure was never initialised |
"""


class BoundingBox(BaseModel):
    """Pixel coordinates of the detected face bounding box (upper-left origin)."""

    xleft: int = Field(
        ...,
        description=(
            "X coordinate of the **left** edge of the bounding box (pixels). "
            "Corresponds to the subject's right ear side."
        ),
    )
    ytop: int = Field(
        ...,
        description=(
            "Y coordinate of the **top** edge of the bounding box (pixels). "
            "Corresponds to the top of the subject's hair."
        ),
    )
    width: int = Field(..., description="Width of the bounding box in pixels.")
    height: int = Field(..., description="Height of the bounding box in pixels.")

    model_config = {
        "json_schema_extra": {
            "example": {"xleft": 142, "ytop": 78, "width": 210, "height": 265}
        }
    }


class MeasureResult(BaseModel):
    """
    Result for a single ISO/IEC 29794-5 quality measure.

    A `code` of `0` means the measure was computed successfully.
    A `scalar` of `-1` means the measure failed (check `code`).
    """

    raw_score: float = Field(
        ...,
        description=(
            "Raw internal score produced by the measure algorithm. "
            "Range and semantics vary per measure — consult the ISO/IEC 29794-5 "
            "specification for the exact definition of each raw score."
        ),
    )
    scalar: float = Field(
        ...,
        description=(
            "Unified scalar quality value. "
            "**[0, 100]** when computed successfully (higher = better quality). "
            "**-1** when the measure could not be computed (`code` ≠ 0)."
        ),
    )
    code: int = Field(
        ...,
        description=_MEASURE_CODE_DESC,
    )

    model_config = {
        "json_schema_extra": {
            "example": {"raw_score": 0.872, "scalar": 87.2, "code": 0}
        }
    }


# ---------------------------------------------------------------------------
# Typed Measures model — each ISO/IEC 29794-5 measure is an Optional field
# so Swagger UI displays every measure with its individual description.
# Only measures enabled in ofiq_config.jaxn will be present in the response.
# ---------------------------------------------------------------------------

class Measures(BaseModel):
    """
    Dictionary of quality measure results.

    Each field corresponds to one ISO/IEC 29794-5 quality component.
    Fields are **absent** when the measure is not enabled in the server
    configuration (`ofiq_config.jaxn`).
    A `scalar` of **-1** inside a present field means the measure failed
    for this specific image.
    """

    # --- Overall quality --------------------------------------------------
    UnifiedQualityScore: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Overall face image quality** (ISO 29794-5 §7.3). "
            "Computed via a MagFace-based iResNet-50 embedding model. "
            "High scalar → high overall quality."
        ),
    )

    # --- Lighting & exposure ---------------------------------------------
    BackgroundUniformity: Optional[MeasureResult] = Field(
        None,
        description=(
            "Degree of **background uniformity** (ISO 29794-5 §7.4). "
            "High scalar → homogeneous, non-distracting background."
        ),
    )
    IlluminationUniformity: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Uniformity of illumination** across the face (ISO 29794-5 §7.5). "
            "High scalar → evenly lit face without harsh shadows or hot-spots."
        ),
    )
    LuminanceMean: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Mean luminance** of the face region (ISO 29794-5 §7.6). "
            "`raw_score` is the mean pixel intensity; "
            "optimal range is approximately 45–230."
        ),
    )
    LuminanceVariance: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Variance of luminance** within the face region (ISO 29794-5 §7.6). "
            "Low variance can indicate flat/over-processed images."
        ),
    )
    UnderExposurePrevention: Optional[MeasureResult] = Field(
        None,
        description=(
            "Absence of **under-exposure** (ISO 29794-5 §7.7). "
            "High scalar → face is not too dark."
        ),
    )
    OverExposurePrevention: Optional[MeasureResult] = Field(
        None,
        description=(
            "Absence of **over-exposure** (ISO 29794-5 §7.8). "
            "High scalar → face is not blown-out / washed-out."
        ),
    )
    DynamicRange: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Dynamic range** of the face image (ISO 29794-5 §7.9). "
            "High scalar → good tonal range; not flat."
        ),
    )
    NaturalColour: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Natural colour** of the face (ISO 29794-5 §7.10). "
            "High scalar → skin tones are realistic and unsaturated."
        ),
    )

    # --- Sharpness & compression -----------------------------------------
    Sharpness: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Sharpness / focus** of the face region (ISO 29794-5 §7.11). "
            "Computed with a gradient-based random-forest model. "
            "High scalar → sharp, in-focus image."
        ),
    )
    CompressionArtifacts: Optional[MeasureResult] = Field(
        None,
        description=(
            "Absence of **compression artefacts** (ISO 29794-5 §7.12). "
            "Assessed with an SSIM-based ONNX model. "
            "High scalar → few or no JPEG/JP2 blocking or ringing artefacts."
        ),
    )

    # --- Face presence & occlusion ---------------------------------------
    SingleFacePresent: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Single face present** in the image (ISO 29794-5 §7.13). "
            "High scalar → exactly one face detected. "
            "Note: the SSD detector may spuriously detect faces on glasses "
            "(see known issues)."
        ),
    )
    EyesOpen: Optional[MeasureResult] = Field(
        None,
        description=(
            "Degree to which **both eyes are open** (ISO 29794-5 §7.14). "
            "High scalar → eyes are fully open."
        ),
    )
    MouthClosed: Optional[MeasureResult] = Field(
        None,
        description=(
            "Degree to which the **mouth is closed** (ISO 29794-5 §7.15). "
            "High scalar → lips are together / mouth not open."
        ),
    )
    EyesVisible: Optional[MeasureResult] = Field(
        None,
        description=(
            "Whether **both eyes are visible** and unoccluded (ISO 29794-5 §7.16). "
            "High scalar → eyes are clearly visible."
        ),
    )
    MouthOcclusionPrevention: Optional[MeasureResult] = Field(
        None,
        description=(
            "Absence of **mouth occlusion** (ISO 29794-5 §7.17). "
            "High scalar → no mask, scarf, or other object covering the mouth."
        ),
    )
    FaceOcclusionPrevention: Optional[MeasureResult] = Field(
        None,
        description=(
            "Absence of **general face occlusion** (ISO 29794-5 §7.18). "
            "High scalar → face is not covered by hands, objects, or accessories."
        ),
    )
    NoHeadCoverings: Optional[MeasureResult] = Field(
        None,
        description=(
            "Absence of **head coverings** (ISO 29794-5 §7.19). "
            "High scalar → no hat, hijab, cap, or similar covering detected. "
            "Uses the face-parsing segmentation model."
        ),
    )

    # --- Geometry & pose -------------------------------------------------
    InterEyeDistance: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Inter-eye distance** in pixels (ISO 29794-5 §7.20). "
            "`raw_score` is the pixel distance between eye centres. "
            "High scalar → face is large enough relative to the image."
        ),
    )
    HeadSize: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Relative head size** (ISO 29794-5 §7.21). "
            "`raw_score` = bounding-box height / image height. "
            "High scalar → head occupies an appropriate proportion of the frame."
        ),
    )
    LeftwardCropOfTheFaceImage: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Left-side crop margin** of the face image (ISO 29794-5 §7.22). "
            "High scalar → sufficient space to the left of the face."
        ),
    )
    RightwardCropOfTheFaceImage: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Right-side crop margin** of the face image (ISO 29794-5 §7.22). "
            "High scalar → sufficient space to the right of the face."
        ),
    )
    MarginAboveOfTheFaceImage: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Top crop margin** above the face (ISO 29794-5 §7.22). "
            "High scalar → sufficient space above the head."
        ),
    )
    MarginBelowOfTheFaceImage: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Bottom crop margin** below the face (ISO 29794-5 §7.22). "
            "High scalar → sufficient space below the chin."
        ),
    )
    HeadPoseYaw: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Head pose — yaw** (left/right rotation) in degrees (ISO 29794-5 §7.23). "
            "`raw_score` is the signed angle in degrees (negative = turned left). "
            "High scalar → face is close to frontal."
        ),
    )
    HeadPosePitch: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Head pose — pitch** (up/down tilt) in degrees (ISO 29794-5 §7.23). "
            "`raw_score` is the signed angle in degrees. "
            "High scalar → face is close to level."
        ),
    )
    HeadPoseRoll: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Head pose — roll** (in-plane rotation) in degrees (ISO 29794-5 §7.23). "
            "`raw_score` is the signed angle in degrees. "
            "High scalar → head is upright."
        ),
    )

    # --- Expression -------------------------------------------------------
    ExpressionNeutrality: Optional[MeasureResult] = Field(
        None,
        description=(
            "**Expression neutrality** (ISO 29794-5 §7.24). "
            "Computed via two EfficientNet-B0/B2 emotion-embedding models "
            "combined with an AdaBoost classifier. "
            "High scalar → neutral facial expression."
        ),
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "UnifiedQualityScore": {"raw_score": 26.4, "scalar": 87.0, "code": 0},
                "BackgroundUniformity": {"raw_score": 18.3, "scalar": 92.0, "code": 0},
                "IlluminationUniformity": {"raw_score": 0.94, "scalar": 94.0, "code": 0},
                "LuminanceMean": {"raw_score": 148.2, "scalar": 80.0, "code": 0},
                "LuminanceVariance": {"raw_score": 42.1, "scalar": 76.0, "code": 0},
                "UnderExposurePrevention": {"raw_score": 0.97, "scalar": 97.0, "code": 0},
                "OverExposurePrevention": {"raw_score": 0.99, "scalar": 99.0, "code": 0},
                "DynamicRange": {"raw_score": 0.88, "scalar": 88.0, "code": 0},
                "NaturalColour": {"raw_score": 0.73, "scalar": 85.0, "code": 0},
                "Sharpness": {"raw_score": 58.2, "scalar": 94.0, "code": 0},
                "CompressionArtifacts": {"raw_score": 0.91, "scalar": 91.0, "code": 0},
                "SingleFacePresent": {"raw_score": 1.0, "scalar": 100.0, "code": 0},
                "EyesOpen": {"raw_score": 0.97, "scalar": 99.0, "code": 0},
                "MouthClosed": {"raw_score": 0.04, "scalar": 95.0, "code": 0},
                "EyesVisible": {"raw_score": 0.99, "scalar": 99.0, "code": 0},
                "MouthOcclusionPrevention": {"raw_score": 0.98, "scalar": 98.0, "code": 0},
                "FaceOcclusionPrevention": {"raw_score": 0.96, "scalar": 96.0, "code": 0},
                "NoHeadCoverings": {"raw_score": 0.01, "scalar": 100.0, "code": 0},
                "InterEyeDistance": {"raw_score": 112.5, "scalar": 100.0, "code": 0},
                "HeadSize": {"raw_score": 0.46, "scalar": 98.0, "code": 0},
                "LeftwardCropOfTheFaceImage": {"raw_score": 1.12, "scalar": 89.0, "code": 0},
                "RightwardCropOfTheFaceImage": {"raw_score": 1.08, "scalar": 85.0, "code": 0},
                "MarginAboveOfTheFaceImage": {"raw_score": 1.55, "scalar": 92.0, "code": 0},
                "MarginBelowOfTheFaceImage": {"raw_score": 1.91, "scalar": 90.0, "code": 0},
                "HeadPoseYaw": {"raw_score": -1.8, "scalar": 91.0, "code": 0},
                "HeadPosePitch": {"raw_score": 2.1, "scalar": 89.0, "code": 0},
                "HeadPoseRoll": {"raw_score": -0.9, "scalar": 96.0, "code": 0},
                "ExpressionNeutrality": {"raw_score": 0.82, "scalar": 82.0, "code": 0},
            }
        }
    }


class QualityResponse(BaseModel):
    """Full quality assessment result for a submitted face image."""

    return_code: int = Field(
        ...,
        description=_RETURN_CODE_DESC,
    )
    return_info: str = Field(
        ...,
        description=(
            "Human-readable message accompanying `return_code`. "
            "Empty string on full success."
        ),
    )
    bounding_box: BoundingBox = Field(
        ...,
        description="Pixel bounding box of the primary detected face.",
    )
    measures: Measures = Field(
        ...,
        description=(
            "ISO/IEC 29794-5 quality measure results. "
            "Only measures enabled in the server configuration are present. "
            "See the `Measures` schema for individual measure descriptions."
        ),
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "return_code": 0,
                "return_info": "",
                "bounding_box": {"xleft": 142, "ytop": 78, "width": 210, "height": 265},
                "measures": {
                    "UnifiedQualityScore": {"raw_score": 26.4, "scalar": 87.0, "code": 0},
                    "Sharpness": {"raw_score": 58.2, "scalar": 94.0, "code": 0},
                    "HeadPoseYaw": {"raw_score": -1.8, "scalar": 91.0, "code": 0},
                    "HeadPosePitch": {"raw_score": 2.1, "scalar": 89.0, "code": 0},
                    "HeadPoseRoll": {"raw_score": -0.9, "scalar": 96.0, "code": 0},
                    "ExpressionNeutrality": {"raw_score": 0.82, "scalar": 82.0, "code": 0},
                    "EyesOpen": {"raw_score": 0.97, "scalar": 99.0, "code": 0},
                    "MouthClosed": {"raw_score": 0.04, "scalar": 95.0, "code": 0},
                    "SingleFacePresent": {"raw_score": 1.0, "scalar": 100.0, "code": 0},
                    "NoHeadCoverings": {"raw_score": 0.01, "scalar": 100.0, "code": 0},
                    "InterEyeDistance": {"raw_score": 112.5, "scalar": 100.0, "code": 0},
                },
            }
        }
    }


class HealthResponse(BaseModel):
    """Liveness check response."""

    status: str = Field(..., description='Always `"ok"` when the service is running.')

    model_config = {"json_schema_extra": {"example": {"status": "ok"}}}


class ErrorResponse(BaseModel):
    """Standard HTTP error body returned by FastAPI."""

    detail: str = Field(..., description="Human-readable error message.")

    model_config = {
        "json_schema_extra": {"example": {"detail": "No face detected in image."}}
    }


class ConfigMeasuresResponse(BaseModel):
    """Response for GET /config/measures."""

    enabled_config_measures: list[str] = Field(
        ...,
        description=(
            "Umbrella measure names currently listed in `ofiq_config.jaxn`. "
            "Some entries expand to multiple output keys "
            "(e.g. `HeadPose` → `HeadPoseYaw`, `HeadPosePitch`, `HeadPoseRoll`; "
            "`CropOfTheFaceImage` → four margin keys). "
            "To change this list permanently, edit `ofiq_config.jaxn` and "
            "rebuild/restart the service."
        ),
    )
    all_output_keys: list[str] = Field(
        ...,
        description=(
            "All possible output measure keys OFIQ can produce. "
            "Pass any subset of these to the `measures` query parameter of "
            "`POST /validate` to filter a single response."
        ),
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "enabled_config_measures": [
                    "HeadPose", "InterEyeDistance", "NoHeadCoverings",
                    "BackgroundUniformity", "Sharpness", "UnifiedQualityScore",
                ],
                "all_output_keys": [
                    "UnifiedQualityScore", "BackgroundUniformity", "Sharpness",
                    "HeadPoseYaw", "HeadPosePitch", "HeadPoseRoll",
                ],
            }
        }
    }


# =============================================================================
# OpenAPI tag metadata
# =============================================================================

TAGS_METADATA = [
    {
        "name": "Quality Assessment",
        "description": (
            "Submit a face image and receive a full quality assessment conformant "
            "with **ISO/IEC 29794-5**. "
            "The assessment covers ~20 quality measures including sharpness, pose, "
            "expression, occlusion, and lighting, all unified into a single scalar "
            "score in [0, 100]."
        ),
    },
    {
        "name": "Configuration",
        "description": (
            "Inspect the active server configuration. "
            "Use `GET /config/measures` to see which measures are enabled and "
            "what output keys are available for the `measures` filter on `/validate`."
        ),
    },
    {
        "name": "Health",
        "description": "Service liveness checks.",
    },
]

_DESCRIPTION = """\
## OFIQ Face Image Quality Assessment API

This service wraps the [OFIQ](https://github.com/BSI-OFIQ/OFIQ-Project) C++ library
via a **pybind11** Python binding and exposes it as a REST API.

OFIQ implements the **ISO/IEC 29794-5** standard for facial image quality assessment.
It computes up to 28 quality measures using ONNX Runtime neural networks and OpenCV,
then maps each one to a unified scalar in **[0, 100]** (higher = better quality).

---

### Quality measures reference

Only measures enabled in `ofiq_config.jaxn` are returned. Each measure entry contains
`raw_score` (algorithm-native value), `scalar` ([0, 100] or **-1** on failure), and `code`.

#### Overall

| Measure key | ISO §ref | Description |
|---|---|---|
| `UnifiedQualityScore` | §7.3 | Overall face quality via MagFace iResNet-50 embedding |

#### Lighting & Exposure

| Measure key | ISO §ref | Description |
|---|---|---|
| `BackgroundUniformity` | §7.4 | Homogeneity of the background |
| `IlluminationUniformity` | §7.5 | Even lighting across the face |
| `LuminanceMean` | §7.6 | Mean luminance of the face region |
| `LuminanceVariance` | §7.6 | Luminance variance within the face region |
| `UnderExposurePrevention` | §7.7 | Face is not too dark |
| `OverExposurePrevention` | §7.8 | Face is not blown-out / washed-out |
| `DynamicRange` | §7.9 | Good tonal range (not flat) |
| `NaturalColour` | §7.10 | Realistic, unsaturated skin tones |

#### Sharpness & Compression

| Measure key | ISO §ref | Description |
|---|---|---|
| `Sharpness` | §7.11 | Focus / blur (gradient-based random-forest model) |
| `CompressionArtifacts` | §7.12 | Absence of JPEG/JP2 blocking or ringing (SSIM-based) |

#### Face Presence & Occlusion

| Measure key | ISO §ref | Description |
|---|---|---|
| `SingleFacePresent` | §7.13 | Exactly one face detected |
| `EyesOpen` | §7.14 | Both eyes are open |
| `MouthClosed` | §7.15 | Mouth / lips are closed |
| `EyesVisible` | §7.16 | Eyes are visible and unoccluded |
| `MouthOcclusionPrevention` | §7.17 | Mouth not covered by mask / scarf |
| `FaceOcclusionPrevention` | §7.18 | Face not covered by hands or objects |
| `NoHeadCoverings` | §7.19 | No hat, hijab, or cap (face-parsing model) |

#### Geometry & Pose

| Measure key | ISO §ref | Description |
|---|---|---|
| `InterEyeDistance` | §7.20 | Distance between eye centres in pixels |
| `HeadSize` | §7.21 | Bounding-box height / image height ratio |
| `LeftwardCropOfTheFaceImage` | §7.22 | Left-side margin |
| `RightwardCropOfTheFaceImage` | §7.22 | Right-side margin |
| `MarginAboveOfTheFaceImage` | §7.22 | Top margin (above head) |
| `MarginBelowOfTheFaceImage` | §7.22 | Bottom margin (below chin) |
| `HeadPoseYaw` | §7.23 | Left/right rotation in degrees |
| `HeadPosePitch` | §7.23 | Up/down tilt in degrees |
| `HeadPoseRoll` | §7.23 | In-plane rotation in degrees |

#### Expression

| Measure key | ISO §ref | Description |
|---|---|---|
| `ExpressionNeutrality` | §7.24 | Neutral facial expression (EfficientNet + AdaBoost) |

---

### Return codes

#### Top-level `return_code`

| Code | Name | Description |
|---|---|---|
| 0 | Success | All measures computed successfully |
| 5 | FaceDetectionError | No face detected → HTTP 422 |
| 10 | QualityAssessmentError | ≥1 measure failed; partial results returned |
| 1–4, 6–9, 11–12 | Other errors | See full table in `QualityResponse.return_code` |

#### Per-measure `code`

| Code | Name | Description |
|---|---|---|
| 0 | Success | Measure computed; `scalar` is in [0, 100] |
| 1 | FailureToAssess | Measure failed; `scalar` = **-1** |
| 2 | NotInitialized | Measure was never initialised |

---

### Accepted image formats

`JPEG`, `PNG`, `BMP` — maximum **20 MB**.

### Notes

- The service takes **30–45 seconds** to initialise on first start (model loading).
  The `/health` endpoint returns `200 OK` immediately; `/validate` calls will receive
  a **503** until OFIQ has finished loading.
- Only one OFIQ evaluation runs at a time (mutex-protected C++ singleton).
- The SSD face detector may spuriously detect faces on glasses
  (see [known issues](https://github.com/BSI-OFIQ/OFIQ-Project)).
"""


# =============================================================================
# Lifespan / app
# =============================================================================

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
    description=_DESCRIPTION,
    summary="ISO/IEC 29794-5 face image quality assessment as a REST service.",
    contact={
        "name": "OFIQ Project",
        "url": "https://github.com/BSI-OFIQ/OFIQ-Project",
    },
    license_info={
        "name": "MIT License",
        "url": "https://opensource.org/licenses/MIT",
    },
    openapi_tags=TAGS_METADATA,
    lifespan=lifespan,
)


# =============================================================================
# Endpoints
# =============================================================================

@app.get(
    "/health",
    tags=["Health"],
    summary="Liveness check",
    description=(
        "Returns `{\"status\": \"ok\"}` as soon as the HTTP server is up. "
        "Note: a `200` response does **not** mean OFIQ has finished initialising. "
        "Check the container logs or attempt a `/validate` call to confirm readiness."
    ),
    response_model=HealthResponse,
    responses={200: {"description": "Service is running.", "model": HealthResponse}},
)
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get(
    "/config/measures",
    tags=["Configuration"],
    summary="List enabled measures",
    description=(
        "Returns two lists:\n\n"
        "- **`enabled_config_measures`** — the umbrella measure names currently "
        "active in `ofiq_config.jaxn`. Some names (e.g. `HeadPose`, "
        "`CropOfTheFaceImage`) expand to multiple output keys at runtime.\n\n"
        "- **`all_output_keys`** — every possible measure key OFIQ can emit. "
        "Pass any subset of these to the `measures` query parameter of "
        "`POST /validate` to filter a single response without touching the config.\n\n"
        "> **To permanently change which measures are computed**, edit the "
        "`measures` array in `ofiq_config.jaxn` and rebuild/restart the container. "
        "OFIQ takes ~30–45 s to reinitialise after a restart."
    ),
    response_model=ConfigMeasuresResponse,
)
async def get_config_measures() -> ConfigMeasuresResponse:
    return ConfigMeasuresResponse(
        enabled_config_measures=_read_config_measures(),
        all_output_keys=_ALL_OUTPUT_MEASURE_KEYS,
    )


@app.post(
    "/validate",
    tags=["Quality Assessment"],
    summary="Assess face image quality",
    description=(
        "Upload a face image (JPEG, PNG, or BMP, max 20 MB) and receive a full "
        "ISO/IEC 29794-5 quality assessment.\n\n"
        "The response contains:\n"
        "- **`bounding_box`** — pixel coordinates of the detected face.\n"
        "- **`measures`** — dictionary of quality measure results, each with a "
        "`raw_score`, a normalised `scalar` in [0, 100], and a per-measure `code`.\n"
        "- **`return_code`** / **`return_info`** — top-level OFIQ status.\n\n"
        "A `return_code` of `2` (QualityAssessmentError) means at least one measure "
        "could not be computed, but partial results are still returned."
    ),
    response_model=QualityResponse,
    response_description="Successful quality assessment result.",
    responses={
        200: {
            "description": "Quality assessment completed (may include partial results).",
            "model": QualityResponse,
        },
        400: {
            "description": "Bad request — empty file uploaded.",
            "model": ErrorResponse,
            "content": {
                "application/json": {
                    "example": {"detail": "Empty image upload."}
                }
            },
        },
        413: {
            "description": "Image exceeds the 20 MB size limit.",
            "model": ErrorResponse,
            "content": {
                "application/json": {
                    "example": {"detail": "Image exceeds maximum allowed size of 20 MB."}
                }
            },
        },
        422: {
            "description": (
                "Unprocessable image — could not decode the file, "
                "or no face was detected."
            ),
            "model": ErrorResponse,
            "content": {
                "application/json": {
                    "example": {"detail": "No face detected in image."}
                }
            },
        },
        503: {
            "description": "OFIQ is still initialising — retry in a few seconds.",
            "model": ErrorResponse,
            "content": {
                "application/json": {
                    "example": {"detail": "OFIQ not yet initialized. Please wait."}
                }
            },
        },
    },
)
async def validate_image(
    image: UploadFile = File(
        ...,
        description="Face image file to assess. Accepted formats: JPEG, PNG, BMP. Maximum size: 20 MB.",
    ),
    measures: Optional[str] = Query(
        None,
        description=(
            "Comma-separated list of output measure keys to include in the response. "
            "If omitted, **all** measures computed by OFIQ are returned. "
            "Unknown keys are silently ignored. "
            "Use `GET /config/measures` to see available keys.\n\n"
            "Example: `UnifiedQualityScore,Sharpness,HeadPoseYaw,ExpressionNeutrality`"
        ),
        example="UnifiedQualityScore,Sharpness,HeadPoseYaw",
    ),
) -> JSONResponse:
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

    # Apply optional per-request measure filter
    if measures:
        requested = {m.strip() for m in measures.split(",") if m.strip()}
        result["measures"] = {k: v for k, v in result["measures"].items() if k in requested}

    return JSONResponse(content=result)
