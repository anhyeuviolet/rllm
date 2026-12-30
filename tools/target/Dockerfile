# Build and test image for the target server (Linux, NVIDIA driver on the host).
# Nothing is installed on the host: the CUDA toolkit, NVRTC and Rust all live in this image.
# The host driver decides the newest CUDA release it accepts; keep CUDA_IMAGE at or below that.
ARG CUDA_IMAGE=nvidia/cuda:13.0.3-devel-ubuntu24.04
FROM ${CUDA_IMAGE}

ARG RUST_VERSION=1.100.0
ENV RUSTUP_HOME=/opt/rustup \
    CARGO_HOME=/opt/cargo \
    PATH=/opt/cargo/bin:${PATH}

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl build-essential pkg-config \
 && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
  | sh -s -- -y --profile minimal --default-toolchain "${RUST_VERSION}" --component clippy,rustfmt \
 && rustc --version && cargo --version

WORKDIR /src
