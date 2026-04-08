# =============================================================================
# Stage 1: Builder — compile OFIQ + pybind11 binding
# =============================================================================
FROM ubuntu:22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

# System build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3 python3-pip python3-dev \
    git curl wget unzip ca-certificates \
    software-properties-common gpg \
    && rm -rf /var/lib/apt/lists/*

# Install cmake >= 3.26 via pip (Ubuntu 22.04 ships 3.22 which is too old)
RUN pip3 install --no-cache-dir cmake>=3.26

# Install conan 2.18.1 and pybind11
RUN pip3 install --no-cache-dir "conan==2.18.1" "pybind11[global]>=2.11"

# Set up conan profile non-interactively
RUN conan profile detect --force

WORKDIR /src

# Detect architecture and set build variables
# build.sh uses --os linux-arm64 for aarch64, default for x86_64
RUN echo "$(uname -m)" > /tmp/arch
RUN if [ "$(cat /tmp/arch)" = "aarch64" ]; then \
        echo "linux-arm64" > /tmp/os_flag; \
        echo "install_arm64_linux" > /tmp/install_dir; \
    else \
        echo "linux" > /tmp/os_flag; \
        echo "install_x86_64_linux" > /tmp/install_dir; \
    fi

# Copy build inputs (ordered for optimal layer caching — changes to webservice/
# or docs will NOT invalidate the expensive C++ build layers)
COPY CMakeLists.txt Version.txt ./
COPY cmake/ ./cmake/
COPY conan/ ./conan/
COPY scripts/ ./scripts/
COPY OFIQlib/ ./OFIQlib/
COPY testing/ ./testing/
COPY data/ofiq_config.jaxn ./data/ofiq_config.jaxn

# Patch conan profiles to match the actual system compiler (gcc-11 on Ubuntu 22.04)
# and ensure cppstd=17 is set under [settings]
RUN GCC_VER=$(gcc -dumpversion | cut -d. -f1) && \
    for profile in conan/conan_profile_release_linux.txt \
                   conan/conan_profile_release_linux_arm64.txt \
                   conan/conan_profile_debug_linux.txt \
                   conan/conan_profile_debug_linux_arm64.txt; do \
        if [ -f "$profile" ]; then \
            sed -i "s/compiler.version=.*/compiler.version=$GCC_VER/" "$profile"; \
            grep -q 'compiler.cppstd' "$profile" || \
                sed -i "/compiler.version=/a compiler.cppstd=17" "$profile"; \
        fi; \
    done

# ----- OFIQ build via build.sh (conan + cmake) -----
# build.sh handles conan install + cmake configure + build + install.
# For arm64 it also downloads the aarch64 ONNX Runtime binary.
RUN OS_FLAG="$(cat /tmp/os_flag)" && \
    if [ "$OS_FLAG" = "linux" ]; then \
        cd scripts && sh build.sh; \
    else \
        cd scripts && sh build.sh --os "$OS_FLAG"; \
    fi

# ----- Download model files if not already present -----
RUN INSTALL_DIR="$(cat /tmp/install_dir)" && \
    OS_FLAG="$(cat /tmp/os_flag)" && \
    cmake -S . -B build/build_linux_dl \
        -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR" \
        -DDOWNLOAD_ONNX=OFF \
        -DUSE_CONAN=ON \
        -DOS="$OS_FLAG" \
        -DCMAKE_BUILD_TYPE=Release \
        -DDOWNLOAD_MODELS_AND_IMAGES=ON

# Copy pybind11 binding source (separate layer — changes here skip the OFIQ rebuild)
COPY python_binding/ ./python_binding/

# ----- Build pybind11 Python binding -----
RUN INSTALL_DIR="$(cat /tmp/install_dir)" && \
    cmake -S python_binding/ -B build/pybind \
        -DCMAKE_BUILD_TYPE=Release \
        -DOFIQ_INSTALL_DIR="/src/$INSTALL_DIR" \
        -DOFIQ_SOURCE_DIR=/src \
        -Dpybind11_DIR="$(python3 -c 'import pybind11; print(pybind11.get_cmake_dir())')" \
        -DCMAKE_INSTALL_PREFIX=/src/install_pybind \
    && cmake --build build/pybind -j"$(nproc)" \
    && cmake --install build/pybind

# =============================================================================
# Stage 2: Runtime — slim image with only what's needed to serve
# =============================================================================
FROM ubuntu:22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libstdc++6 \
    python3 python3-pip \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy OFIQ shared libraries (libofiq_lib.so + libonnxruntime.so.1.18.1)
# Use glob-friendly copy: the install dir name varies by arch
COPY --from=builder /src/install_*/Release/lib/ /app/lib/

# Copy pybind11 module (.cpython-*.so)
COPY --from=builder /src/install_pybind/lib/ /app/lib/

# Copy model files and config
COPY --from=builder /src/data/ /app/data/

# Runtime environment
ENV LD_LIBRARY_PATH=/app/lib
ENV OFIQ_LIB_DIR=/app/lib
ENV OFIQ_CONFIG_DIR=/app/data
ENV OFIQ_CONFIG_FILE=ofiq_config.jaxn

# Install Python deps (requirements.txt copied first for layer caching)
COPY webservice/requirements.txt /app/webservice/requirements.txt
RUN pip3 install --no-cache-dir -r /app/webservice/requirements.txt

# Copy webservice code
COPY webservice/ /app/webservice/

# Non-root user for security
RUN groupadd --system ofiq && useradd --system --gid ofiq ofiq
USER ofiq

EXPOSE 8000

WORKDIR /app/webservice
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
