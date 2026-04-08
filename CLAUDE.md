# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

OFIQ (Open Source Face Image Quality) is a C/C++ library implementing the ISO/IEC 29794-5 standard for facial image quality assessment. It computes ~20 quality measures (sharpness, pose, expression, occlusion, etc.) using ONNX Runtime neural networks and OpenCV.

## Build Commands

Prerequisites: Python 3.10+, cmake 3.26+, conan 2.18.1

### Linux (x86_64) — standard path
```bash
cd scripts/
sh build.sh
```

### macOS (ARM64)
```bash
cd scripts/
sh build.sh --os macos
```

### Linux (ARM64/Raspberry Pi)
```bash
cd scripts/
sh build.sh --os linux-arm64
```

### Windows
```cmd
cd scripts\
build.cmd
```

### Build without conan (uses pre-downloaded extern/ deps)
```bash
sh build.sh --no-conan
# Add --no-download to skip internet fetching (requires manual dep placement)
sh build.sh --no-conan --no-download
```

### Debug build
```bash
sh build.sh --debug
```

Build outputs land in `build/` and `install_<arch>_<os>/Release/`.

## Running

After building on Linux x86_64:
```bash
# Single image
./install_x86_64_linux/Release/bin/OFIQSampleApp \
  -c data/ofiq_config.jaxn \
  -i data/tests/images/b-01-smile.png

# Directory of images → CSV
./install_x86_64_linux/Release/bin/OFIQSampleApp \
  -c data/ofiq_config.jaxn \
  -i data/tests/images/ \
  -o results.csv
```

## Tests

Conformance tests validate output against ISO/IEC 29794-5 Annex A reference values using GoogleTest.

```bash
# Run conformance tests (Linux x86_64)
cd scripts/
sh conformance_tests.sh

# macOS
sh conformance_tests.sh --os macos

# Linux ARM64
sh conformance_tests.sh --os linux-arm64
```

Test reports land in `build/.../reports/` as XML. The single test file is `testing/test_conformance_table.cpp`.

## Architecture

### Processing Pipeline

1. **Initialization** (`OFIQInitialization.cpp`): Loads `ofiq_config.jaxn`, instantiates neural networks and the `Executor`.
2. **Face Detection** (`modules/detectors/`): SSD-based detector (`opencv_ssd_face_detector`) produces bounding boxes.
3. **Landmark Estimation** (`modules/landmarks/`): ADNet ONNX model produces 68 facial landmarks used by most measures.
4. **Segmentation** (`modules/segmentations/`): Face parsing and occlusion segmentation ONNX models.
5. **Measure Execution** (`modules/measures/Executor.cpp`): Iterates all active `Measure` instances, each operating on a `Session` object.
6. **Public API** (`OFIQImpl.cpp`, `include/ofiq_lib.h`): `Interface::initialize()` + `vectorQuality()` / `vectorQualityWithPreprocessingResults()`.

### Key Types

- `OFIQ::Interface` — public abstract API (`include/ofiq_lib.h`)
- `OFIQ_LIB::OFIQImpl` — concrete implementation (`include/ofiq_lib_impl.h`)
- `OFIQ_LIB::Session` — per-image container passed through the pipeline
- `OFIQ_LIB::modules::measures::Measure` — base class for all quality measures
- `OFIQ_LIB::modules::measures::Executor` — runs all active measures on a session
- `OFIQ_LIB::Configuration` — loads JAXN config using taoJSON

### Configuration

`data/ofiq_config.jaxn` (JAXN format, superset of JSON) controls:
- Which detector to use (`"detector": "ssd"`)
- Landmark model (`"landmarks": "ADNet"`)
- Which measures are active (array under `"measures"`)
- Model file paths under `params`

Model files must be present in `data/models/` (downloaded during build or manually placed).

### Adding a New Measure

1. Create header in `OFIQlib/modules/measures/` inheriting from `Measure`.
2. Add `.cpp` implementation in `OFIQlib/modules/measures/src/`.
3. Register in `AllMeasures.h` and `MeasureFactory`.
4. Add the measure name to `ofiq_config.jaxn` to enable it.

### Platform CMake Files

Each platform has its own cmake include:
- `OFIQlib/CMakeLists.ubuntu.cmake` — Linux x86_64
- `OFIQlib/CMakeLists.ubuntu_arm64.cmake` — Linux ARM64
- `OFIQlib/CMakeLists.macos.cmake` — macOS
- `OFIQlib/CMakeLists.windows.cmake` — Windows

### Key Dependencies

| Dependency | Role |
|---|---|
| ONNX Runtime 1.18.1 | Inference for face detection, landmarks, segmentation, quality models |
| OpenCV 4.5.5 | Image I/O, preprocessing, SSD face detector |
| taoJSON / PEGTL | JAXN configuration parsing |
| GoogleTest 1.14 | Test framework |
| flatbuffers, gzip-hpp | Serialization/compression utilities |

Dependencies are managed via **conan 2.18.1** (profiles in `conan/`) or downloaded as pre-built archives into `extern/`.

## Docker Webservice

A FastAPI webservice wraps the OFIQ C++ library via pybind11 (`python_binding/ofiq_pybind.cpp`).

### Build & Run
```bash
docker compose build    # multi-stage: compiles OFIQ + pybind11 module, downloads models
docker compose up -d    # starts on port 8000; OFIQ init takes ~30-45s
```

### Test
```bash
curl -X POST http://localhost:8000/validate \
  -F "image=@data/tests/images/b-01-smile.png" | python3 -m json.tool
```

### API Endpoints
- `GET /health` — liveness check
- `POST /validate` — multipart `image` field (JPEG/PNG/BMP, max 20 MB) → JSON with `bounding_box`, `measures`, `return_code`

### Python Binding Architecture
- `python_binding/ofiq_pybind.cpp` — pybind11 module with C++ singleton; uses `readImageFromByteArray()` (no temp files); `std::mutex` for thread safety; GIL released during C++ work
- `python_binding/CMakeLists.txt` — standalone cmake linking against installed `libofiq_lib.so`
- `webservice/app.py` — FastAPI lifespan init, `run_in_executor` for async, 20 MB upload limit
- Runtime container runs as non-root `ofiq` user
