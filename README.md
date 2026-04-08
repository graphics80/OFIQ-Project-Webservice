# Open Source Face Image Quality (OFIQ)

The __OFIQ__ (Open Source Face Image Quality) is a software library for computing quality 
aspects of a facial image. OFIQ is written in the C/C++ programming language.
OFIQ is the reference implementation for the ISO/IEC 29794-5 international
standard; see [https://bsi.bund.de/dok/OFIQ-e](https://bsi.bund.de/dok/OFIQ-e).

## License
Before using __OFIQ__ or distributing parts of __OFIQ__ one should have a look
on OFIQ's license and the license of its dependencies: [LICENSE.md](LICENSE.md)
  
## Getting started
For a tutorial on how to compile and operate OFIQ, see [here](BUILD.md).
For a tutorial on how to compile and operate OFIQ on mobile platforms, 
see [here](mobile/BUILD.md).

## Reference manual
A full documentation of __OFIQ__ including compilation, configuration and a comprehensive doxygen 
documentation of the C/C++ API is contained in the reference manual: 
see [doc/refman.pdf](doc/refman.pdf).

## Known issues
For a list of known issues, see [here](ISSUES.md)

---

## Docker REST API Webservice

[![Build & Publish Docker Image](https://github.com/graphics80/OFIQ-Project-Webservice/actions/workflows/docker-publish.yml/badge.svg)](https://github.com/graphics80/OFIQ-Project-Webservice/actions/workflows/docker-publish.yml)

This repository ships a production-ready **FastAPI** webservice that wraps the OFIQ C++ library
via a **pybind11** Python binding and exposes it as a JSON REST API — no C++ toolchain required
to use it.

The Docker image is published automatically to the **GitHub Container Registry** on every push
to `main` and on every version tag (`v*.*.*`):

```bash
# Always pulls the latest build from main
docker pull ghcr.io/graphics80/ofiq-project-webservice:latest

# Pull a specific release (e.g. v1.0.0)
docker pull ghcr.io/graphics80/ofiq-project-webservice:1.0.0

# Run directly without cloning the repo
docker run -d -p 8000:8000 ghcr.io/graphics80/ofiq-project-webservice:latest
```

### Architecture

```
┌─────────────────────────────────────────────────────┐
│  Docker container                                   │
│                                                     │
│  FastAPI (uvicorn) ──► ofiq_pybind.so ──► libofiq  │
│       :8000                 ▲                       │
│                      pybind11 binding               │
└─────────────────────────────────────────────────────┘
```

- **Multi-stage Dockerfile**: Stage 1 compiles OFIQ + pybind11 module; Stage 2 is a slim runtime image.
- **Thread-safe**: a `std::mutex` guards the C++ singleton; the GIL is released during inference.
- **Async**: heavy C++ work runs in `loop.run_in_executor` so uvicorn stays responsive.

### Quick start

```bash
# Build (compiles OFIQ C++ + downloads ONNX models — takes ~5–10 min on first run)
docker compose build

# Start (OFIQ model loading takes ~30–45 s on first boot)
docker compose up -d

# Check readiness
curl http://localhost:8000/health
```

### API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness check — returns `{"status": "ok"}` |
| `GET` | `/config/measures` | Lists enabled measures and all possible output keys |
| `POST` | `/validate` | Submit a face image → full ISO/IEC 29794-5 quality assessment |

### Interactive API documentation (Swagger UI)

Once the container is running, open:

- **Swagger UI** → [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc** → [http://localhost:8000/redoc](http://localhost:8000/redoc)
- **OpenAPI JSON** → [http://localhost:8000/openapi.json](http://localhost:8000/openapi.json)

### Validate a face image

```bash
curl -X POST http://localhost:8000/validate \
  -F "image=@data/tests/images/b-01-smile.png" \
  | python3 -m json.tool
```

Example response:

```json
{
  "return_code": 0,
  "return_info": "",
  "bounding_box": { "xleft": 142, "ytop": 78, "width": 210, "height": 265 },
  "measures": {
    "UnifiedQualityScore": { "raw_score": 26.4, "scalar": 87.0, "code": 0 },
    "Sharpness":           { "raw_score": 58.2, "scalar": 94.0, "code": 0 },
    "HeadPoseYaw":         { "raw_score": -1.8, "scalar": 91.0, "code": 0 },
    "ExpressionNeutrality":{ "raw_score": 0.82, "scalar": 82.0, "code": 0 },
    "EyesOpen":            { "raw_score": 0.97, "scalar": 99.0, "code": 0 }
  }
}
```

Each measure entry contains:

| Field | Description |
|-------|-------------|
| `raw_score` | Algorithm-native value (range and unit vary per measure) |
| `scalar` | ISO 29794-5 unified score **[0, 100]** (higher = better). **-1** if the measure failed. |
| `code` | `0` = Success · `1` = FailureToAssess · `2` = NotInitialized |

### Filter measures per request

Pass a comma-separated list of output keys to only get back the measures you need:

```bash
curl -X POST \
  "http://localhost:8000/validate?measures=UnifiedQualityScore,Sharpness,HeadPoseYaw" \
  -F "image=@photo.png"
```

Use `GET /config/measures` to see all available output keys without sending an image.

### Quality measures reference

All 28 ISO/IEC 29794-5 quality measures are enabled by default:

| Category | Measure key | ISO §ref |
|---|---|---|
| Overall | `UnifiedQualityScore` | §7.3 |
| Lighting | `BackgroundUniformity` | §7.4 |
| Lighting | `IlluminationUniformity` | §7.5 |
| Lighting | `LuminanceMean` / `LuminanceVariance` | §7.6 |
| Lighting | `UnderExposurePrevention` | §7.7 |
| Lighting | `OverExposurePrevention` | §7.8 |
| Lighting | `DynamicRange` | §7.9 |
| Lighting | `NaturalColour` | §7.10 |
| Sharpness | `Sharpness` | §7.11 |
| Sharpness | `CompressionArtifacts` | §7.12 |
| Face / Occlusion | `SingleFacePresent` | §7.13 |
| Face / Occlusion | `EyesOpen` | §7.14 |
| Face / Occlusion | `MouthClosed` | §7.15 |
| Face / Occlusion | `EyesVisible` | §7.16 |
| Face / Occlusion | `MouthOcclusionPrevention` | §7.17 |
| Face / Occlusion | `FaceOcclusionPrevention` | §7.18 |
| Face / Occlusion | `NoHeadCoverings` | §7.19 |
| Geometry | `InterEyeDistance` | §7.20 |
| Geometry | `HeadSize` | §7.21 |
| Geometry | `LeftwardCropOfTheFaceImage` / `RightwardCropOfTheFaceImage` | §7.22 |
| Geometry | `MarginAboveOfTheFaceImage` / `MarginBelowOfTheFaceImage` | §7.22 |
| Pose | `HeadPoseYaw` / `HeadPosePitch` / `HeadPoseRoll` | §7.23 |
| Expression | `ExpressionNeutrality` | §7.24 |

To permanently enable or disable measures, edit the `measures` array in
[`data/ofiq_config.jaxn`](data/ofiq_config.jaxn) and rebuild the container.

### Configuration

| Environment variable | Default | Description |
|---|---|---|
| `OFIQ_CONFIG_DIR` | `/app/data` | Directory containing `ofiq_config.jaxn` and `models/` |
| `OFIQ_CONFIG_FILE` | `ofiq_config.jaxn` | Config filename |
| `OFIQ_LIB_DIR` | `/app/lib` | Directory containing the pybind11 `.so` and shared libs |

### Accepted image formats

`JPEG`, `PNG`, `BMP` — maximum **20 MB** per request.

### Return codes

#### Top-level `return_code`

| Code | Name | Meaning |
|---|---|---|
| 0 | Success | All measures computed successfully |
| 5 | FaceDetectionError | No face detected → HTTP 422 |
| 10 | QualityAssessmentError | ≥1 measure failed; partial results returned |

See the full table at `GET /docs` → `QualityResponse.return_code`.
