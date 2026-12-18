#!/usr/bin/env python3
# Copyright 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# Modifications Copyright (c) 2024-2025 Advanced Micro Devices, Inc.
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import argparse
import multiprocessing
import os
import platform
import re

FLAGS = None

OPENVINO_VERSION_MAP = {
    "2026.0.0": (
        "2026.0",  # OpenVINO short version
        "2026.0.0.20965.c6d6a13a886",  # OpenVINO version with build number
    ),
    "2026.1.0": (
        "2026.1",  # OpenVINO short version
        "2026.1.0.21367.63e31528c62",  # OpenVINO version with build number
    ),
    "2026.2.0": (
        "2026.2",  # OpenVINO short version
        "2026.2.0.21903.52ddc073857",  # OpenVINO version with build number
    ),
    "2026.3.0": (
        "2026.3",  # OpenVINO short version
        "2026.3.0.22451.bd8d6542e3c",  # OpenVINO version with build number
    ),
    "2026.3.1": (
        "2026.3.1",  # OpenVINO short version
        "2026.3.1.22476.56d9685302d",  # OpenVINO version with build number
    ),
    "2026.4.1": (
        "2026.4.1",  # OpenVINO short version
        "2026.4.1.22982.07f9c262b05",  # OpenVINO version with build number
    ),
}


def usable_cpu_count():
    # Honor CPU affinity / cgroup pinning where available (Linux); fall back to
    # the logical core count on platforms without sched_getaffinity.
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return multiprocessing.cpu_count() or 1


def available_memory_gb():
    # Best-effort available RAM in GiB, or None if it cannot be determined.
    # Reads MemAvailable from /proc/meminfo (Linux); returns None elsewhere so
    # callers fall back to a CPU-only parallelism default.
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except (OSError, ValueError, IndexError):
        pass
    return None


# Memory budget the build is assumed to have for compilation. Parallelism is
# sized so the ONNX Runtime build's peak memory stays within this, leaving the
# rest of the host free and avoiding OOM on swap-less builders (see TRI-1550).
MAX_BUILD_MEMORY_GB = 64.0

# Approximate RAM headroom reserved per concurrent compiler slot.
MEM_GB_PER_SLOT = 2.0


def build_parallelism(nvcc_threads):
    # Cap ONNX Runtime build parallelism to avoid OOM on swap-less builders
    # (see TRI-1550). Bare `--parallel` expands to cpu_count(), which combined
    # with per-nvcc multi-arch compilation exhausts memory. Each concurrent
    # compiler slot is budgeted ~MEM_GB_PER_SLOT of RAM, and the product
    # `parallel_jobs * nvcc_threads` is bounded by that budget.
    #
    # The assumed memory budget is capped at MAX_BUILD_MEMORY_GB: we never plan
    # for more than that (so a big-RAM host doesn't over-subscribe), nor for
    # more than is actually available (so a small builder doesn't OOM). When the
    # available memory is unknown, we fall back to the MAX_BUILD_MEMORY_GB
    # assumption rather than to an unbounded core count.
    #
    # Computed at Dockerfile-generation time (same host that runs `docker
    # build`), matching server/build.py; the resulting values are baked into
    # the Dockerfile as literals so no shell logic runs in the build stage.
    cpus = usable_cpu_count()

    mem_gb = available_memory_gb()
    budget_gb = (
        min(mem_gb, MAX_BUILD_MEMORY_GB) if mem_gb is not None else MAX_BUILD_MEMORY_GB
    )

    mem_slots = max(1, int(budget_gb // MEM_GB_PER_SLOT))
    return max(1, min(cpus, mem_slots // max(1, nvcc_threads)))


def parse_cuda_arch_list(raw):
    """
    Parse CUDA_ARCH_LIST string to generate CUDA architecture codes:
    - Split by spaces, skip PTX and empty tokens.
    - Normalize 10.0 -> 100, 12.0 -> 120 (remove dots).
    - If code >= 100: use family (100f, 110f, 120f), no -real.
    - Else: use code-real.
    - If last element is below 100 (has -real), leave it without -real.
    - Join with ';'.

    Output format matches backend/cmake and is compatible with ONNX Runtime
    CMAKE_CUDA_ARCHITECTURES (which now supports -real and family 'f' suffix).
    """
    if not raw:
        return ""
    raw = raw.replace("PTX", "")
    tokens = raw.split()
    result = []
    for arch in tokens:
        arch = arch.strip()
        if not arch:
            continue
        arch_num_str = arch.replace(".", "")
        if not arch_num_str.isdigit():
            continue
        arch_num = int(arch_num_str)
        if arch_num >= 100:
            arch_major = arch_num // 10
            result.append(f"{arch_major}0f")
        else:
            result.append(f"{arch_num}-real")
    # If last element is below 100 (has -real), leave it without -real
    if result and result[-1].endswith("-real"):
        result[-1] = result[-1][: -len("-real")]
    return ";".join(result)


def target_platform():
    if FLAGS.target_platform is not None:
        return FLAGS.target_platform
    return platform.system().lower()


def migraphx_deb_identity(package_version):
    """Map build.py version tags to debian12 pool prefix + filename version.

    The pool uses amdrocm10-migraphx_2.19.0-1, not
    amdrocm-migraphx_2.19.0+rocm10.2.0 (that URL 404s).
    """
    v = package_version or ""
    if "2.19" in v or "rocm10.2" in v:
        return "amdrocm10-migraphx", "2.19.0-1"
    if "2.18" in v:
        return "amdrocm10-migraphx", "2.18.0-1"
    if "2.17" in v or "rocm10.0" in v:
        return "amdrocm-migraphx", "2.17.0+rocm10.0.0"
    return "amdrocm10-migraphx", v if v else "2.19.0-1"


def dockerfile_common():
    df = """
ARG BASE_IMAGE={}
ARG ONNXRUNTIME_VERSION={}
ARG ONNXRUNTIME_REPO=https://github.com/microsoft/onnxruntime
ARG ONNXRUNTIME_BUILD_CONFIG={}
""".format(
        FLAGS.triton_container, FLAGS.ort_version, FLAGS.ort_build_config
    )

    if FLAGS.ort_openvino is not None:
        df += """
ARG ONNXRUNTIME_OPENVINO_VERSION={}
""".format(
            FLAGS.ort_openvino
        )

    df += """
FROM ${BASE_IMAGE}
WORKDIR /workspace
"""
    return df


def dockerfile_for_linux(output_file):
    df = dockerfile_common()
    df += """
# Ensure apt-get won't prompt for selecting options
ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV CMAKE_POLICY_VERSION_MINIMUM=3.5

# The Onnx Runtime dockerfile is the collection of steps in
# https://github.com/microsoft/onnxruntime/tree/master/dockerfiles

"""
    # Consider moving rhel logic to its own function e.g., dockerfile_for_rhel
    # if the changes become more substantial.
    if target_platform() == "rhel":
        df += """

RUN dnf install -y \\
        ca-certificates \\
        curl \\
        git \\
        gnupg \\
        openssl-devel \\
        python3.12-devel \\
        wget \\
        zip

ENV PATH="/opt/_internal/pipx/shared/bin:$PATH"
RUN pip3 install \\
       cmake==3.31.10 \\
       numpy \\
       packaging \\
       patchelf==0.17.2 \\
       setuptools \\
       wheel>=0.35.1

"""

        if os.getenv("CCACHE_REMOTE_ONLY") and os.getenv("CCACHE_REMOTE_STORAGE"):
            df += """

RUN curl -o /tmp/ccache.tar.gz -L https://github.com/ccache/ccache/releases/download/v4.12.3/ccache-4.12.3.tar.gz && \\
    tar -xzf /tmp/ccache.tar.gz -C /tmp && \\
    cmake -D CMAKE_BUILD_TYPE=Release -S /tmp/ccache-4.12.3 -B /tmp/build && \\
    cmake --build /tmp/build -j$(nproc) -t install && \\
    rm -rf /tmp/ccache.tar.gz /tmp/ccache-4.12.3 /tmp/build

ENV CCACHE_REMOTE_ONLY="true" \\
    CCACHE_REMOTE_STORAGE="{}" \\
    CMAKE_CXX_COMPILER_LAUNCHER="ccache" \\
    CMAKE_C_COMPILER_LAUNCHER="ccache" \\
    CMAKE_CUDA_COMPILER_LAUNCHER="ccache" \\
    VERBOSE=1

RUN ccache -p
""".format(
                os.getenv("CCACHE_REMOTE_STORAGE")
            )
    else:
        if os.getenv("CCACHE_REMOTE_ONLY") and os.getenv("CCACHE_REMOTE_STORAGE"):
            df += """
ENV CCACHE_REMOTE_ONLY="true" \\
    CCACHE_REMOTE_STORAGE="{}" \\
    CMAKE_CXX_COMPILER_LAUNCHER="ccache" \\
    CMAKE_C_COMPILER_LAUNCHER="ccache" \\
    CMAKE_CUDA_COMPILER_LAUNCHER="ccache" \\
    VERBOSE=1

RUN apt-get update \\
      && apt-get install -y --no-install-recommends ccache && ccache -p \\
      && rm -rf /var/lib/apt/lists/*
""".format(
                os.getenv("CCACHE_REMOTE_STORAGE")
            )

        df += """

RUN apt-get update && apt-get install -y --no-install-recommends \\
        build-essential \\
        ca-certificates \\
        curl \\
        git \\
        gnupg \\
        gnupg1 \\
        libcurl4-openssl-dev \\
        libssl-dev \\
        python3-dev \\
        python3-pip \\
        software-properties-common \\
        wget \\
        zip

RUN pip3 install \\
       cmake==3.31.10 \\
       numpy \\
       packaging \\
       patchelf==0.17.2 \\
       wheel>=0.35.1

ENV VERBOSE=1
"""

    # ROCm: pip-install MIGraphX + ORT (no source build)
    if FLAGS.enable_rocm:
        df += """
# ROCm 10.2.0 RC1 omits this file; some tools expect /^X.Y.Z-.*$/
RUN mkdir -p /opt/rocm/.info && echo '10.2.0-0' > /opt/rocm/.info/version
RUN apt-get update && \\
    apt-get install -y --no-install-recommends \\
        ca-certificates curl git python3-dev python3-pip python3-venv \\
        patchelf wget \\
    && rm -rf /var/lib/apt/lists/*
"""

    if FLAGS.ort_openvino is not None:
        df += """
# Install OpenVINO
ARG ONNXRUNTIME_OPENVINO_VERSION
ENV INTEL_OPENVINO_DIR=/opt/intel/openvino_${ONNXRUNTIME_OPENVINO_VERSION}
"""
        df += """
ARG OPENVINO_SHORT_VERSION={}
ARG OPENVINO_VERSION_WITH_BUILD_NUMBER={}
""".format(
            OPENVINO_VERSION_MAP[FLAGS.ort_openvino][0],
            OPENVINO_VERSION_MAP[FLAGS.ort_openvino][1],
        )

        # Openvino changed the filename of the toolkit in 2025.0.0 so we need to detect this for
        # the release we want to install
        openvino_folder_name = "UNKNOWN_FOLDER_NAME"
        openvino_toolkit_filename = "UNKNOWN_FILENAME"
        if OPENVINO_VERSION_MAP[FLAGS.ort_openvino][0].split(".")[0] >= "2025":
            openvino_folder_name = (
                "openvino_toolkit_ubuntu24_${OPENVINO_VERSION_WITH_BUILD_NUMBER}_x86_64"
            )
            openvino_toolkit_filename = openvino_folder_name + ".tgz"
        else:
            openvino_folder_name = "l_openvino_toolkit_ubuntu24_${OPENVINO_VERSION_WITH_BUILD_NUMBER}_x86_64"
            openvino_toolkit_filename = openvino_folder_name + ".tgz"

        df += """
# Step 1: Download and install core components
# Ref: https://docs.openvino.ai/2024/get-started/install-openvino/install-openvino-archive-linux.html#step-1-download-and-install-the-openvino-core-components
RUN curl -L https://storage.openvinotoolkit.org/repositories/openvino/packages/${{OPENVINO_SHORT_VERSION}}/linux/{} --output openvino_${{ONNXRUNTIME_OPENVINO_VERSION}}.tgz && \
    tar -xf openvino_${{ONNXRUNTIME_OPENVINO_VERSION}}.tgz && \
    mkdir -p ${{INTEL_OPENVINO_DIR}} && \
    mv {}/* ${{INTEL_OPENVINO_DIR}} && \
    rm openvino_${{ONNXRUNTIME_OPENVINO_VERSION}}.tgz && \
    (cd ${{INTEL_OPENVINO_DIR}}/install_dependencies && \
        ./install_openvino_dependencies.sh -y) && \
    ln -s ${{INTEL_OPENVINO_DIR}} ${{INTEL_OPENVINO_DIR}}/../openvino_`echo ${{ONNXRUNTIME_OPENVINO_VERSION}} | awk '{{print substr($0,0,4)}}'`

# Step 2: Configure the environment
# Ref: https://docs.openvino.ai/2024/get-started/install-openvino/install-openvino-archive-linux.html#step-2-configure-the-environment
ENV OpenVINO_DIR=$INTEL_OPENVINO_DIR/runtime/cmake
ENV LD_LIBRARY_PATH=$INTEL_OPENVINO_DIR/runtime/lib/intel64:$LD_LIBRARY_PATH
ENV PKG_CONFIG_PATH=$INTEL_OPENVINO_DIR/runtime/lib/intel64/pkgconfig
ENV PYTHONPATH=$INTEL_OPENVINO_DIR/python/python3.12:$INTEL_OPENVINO_DIR/python/python3:$PYTHONPATH
""".format(
            openvino_toolkit_filename, openvino_folder_name
        )

    # ROCm 10.2.0: install MIGraphX then ONNX Runtime MIGraphX EP from AMD pip.
    # https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/migraphx.html
    # https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/onnxruntime.html
    if FLAGS.enable_rocm:
        df += """
RUN pip3 install --no-cache-dir wheel
RUN pip3 install --no-cache-dir \\
      --index-url https://stable.repo.amd.com/rocm/migraphx/whl-next/ \\
      --extra-index-url https://pypi.org/simple \\
      "migraphx==2.19.0+rocm10.2.0"
RUN pip3 install --no-cache-dir \\
      --extra-index-url https://stable.repo.amd.com/rocm/onnxruntime/whl-next/ \\
      "onnxruntime-ep-migraphx==1.0.0+rocm10.2.0"

RUN SP=$(python3 -c "import site; print(site.getsitepackages()[0])") && \\
    ORT_SO=$(ls $SP/onnxruntime/capi/libonnxruntime.so.* | head -1) && \\
    ln -sf "$ORT_SO" $SP/onnxruntime/capi/libonnxruntime.so.1 && \\
    ln -sf "$ORT_SO" $SP/onnxruntime/capi/libonnxruntime.so && \\
    echo "ORT_SO=$ORT_SO SP=$SP" && \\
    python3 -c "import onnxruntime as ort, onnxruntime_ep_migraphx as m; print('providers_before_register', ort.get_available_providers()); print('ep_names', m.get_ep_names()); print('ep_libs', m.get_library_paths())"
"""
    ## TEMPORARY: Using the tensorrt-8.0 branch until ORT 1.9 release to enable ORT backend with TRT 8.0 support.
    # For ORT versions 1.8.0 and below the behavior will remain same. For ORT version 1.8.1 we will
    # use tensorrt-8.0 branch instead of using rel-1.8.1
    # From ORT 1.9 onwards we will switch back to using rel-* branches
    elif FLAGS.ort_version == "1.8.1":
        df += """
#
# ONNX Runtime build
#
ARG ONNXRUNTIME_VERSION
ARG ONNXRUNTIME_REPO
ARG ONNXRUNTIME_BUILD_CONFIG

RUN git clone -b tensorrt-8.0 --recursive ${ONNXRUNTIME_REPO} onnxruntime && \
    (cd onnxruntime && git submodule update --init --recursive)
       """
    # Use the tensorrt-8.5ea branch to use Tensor RT 8.5a to use the built-in tensorrt parser
    elif FLAGS.ort_version == "1.12.1":
        df += """
#
# ONNX Runtime build
#
ARG ONNXRUNTIME_VERSION
ARG ONNXRUNTIME_REPO
ARG ONNXRUNTIME_BUILD_CONFIG

RUN git clone -b tensorrt-8.5ea --recursive ${ONNXRUNTIME_REPO} onnxruntime && \
    (cd onnxruntime && git submodule update --init --recursive)
       """
    else:
        df += """
#
# ONNX Runtime build
#
ARG ONNXRUNTIME_VERSION
ARG ONNXRUNTIME_REPO
ARG ONNXRUNTIME_BUILD_CONFIG

RUN git clone -b rel-${ONNXRUNTIME_VERSION} --recursive ${ONNXRUNTIME_REPO} onnxruntime
        """

    # Skip onnx-tensorrt tag and build for ROCm (using pre-built)
    if not FLAGS.enable_rocm:
        if FLAGS.onnx_tensorrt_tag != "":
            df += """
    RUN (cd /workspace/onnxruntime/cmake/external/onnx-tensorrt && git fetch origin {}:ortrefbranch && git checkout ortrefbranch)
    """.format(
                FLAGS.onnx_tensorrt_tag
            )

    ep_flags = ""
    if FLAGS.enable_gpu:
        ep_flags = "--use_cuda"
        if FLAGS.cuda_version is not None:
            ep_flags += ' --cuda_version "{}"'.format(FLAGS.cuda_version)
        if FLAGS.cuda_home is not None:
            ep_flags += ' --cuda_home "{}"'.format(FLAGS.cuda_home)
        if FLAGS.cudnn_home is not None:
            ep_flags += ' --cudnn_home "{}"'.format(FLAGS.cudnn_home)
        if FLAGS.ort_tensorrt:
            ep_flags += " --use_tensorrt"
            if FLAGS.ort_version >= "1.12.1":
                ep_flags += " --use_tensorrt_builtin_parser"
            if FLAGS.tensorrt_home is not None:
                ep_flags += ' --tensorrt_home "{}"'.format(FLAGS.tensorrt_home)

    if os.name == "posix":
        if os.getuid() == 0:
            ep_flags += " --allow_running_as_root"

    if FLAGS.ort_openvino is not None:
        ep_flags += " --use_openvino CPU"

    # ONNX Runtime CMAKE_CUDA_ARCHITECTURES expects plain numeric codes (no -real, no f suffix)
    if os.uname().machine != "x86_64":
        cuda_archs = "80-real;86-real;90-real;100f;110f;120f"
    elif os.getenv("CUDA_ARCH_LIST") is not None:
        print(f"[INFO] Defined CUDA_ARCH_LIST: {os.getenv('CUDA_ARCH_LIST')}")
        cuda_archs = parse_cuda_arch_list(os.getenv("CUDA_ARCH_LIST"))
        print(f"[INFO] Set ONNX Runtime to use CUDA architectures to: {cuda_archs}")
    else:
        cuda_archs = "75-real;80-real;86-real;90-real;100f;110f;120f"

    # Skip build.sh for ROCm (using pre-built)
    if not FLAGS.enable_rocm:
        df += """
WORKDIR /workspace/onnxruntime
ARG COMMON_BUILD_ARGS="--config ${{ONNXRUNTIME_BUILD_CONFIG}} --skip_submodule_sync --build_shared_lib \
    --compile_no_warning_as_error --build_dir /workspace/build --cmake_extra_defines CMAKE_CUDA_ARCHITECTURES='{}'  --cmake_extra_defines CMAKE_POLICY_VERSION_MINIMUM=3.5 --build_wheel"
""".format(
            cuda_archs
        )

        # Cap ONNX Runtime build parallelism to avoid OOM on swap-less builders
        # (see TRI-1550). Values are computed in Python and baked in as literals so
        # the build stage stays free of shell logic (portable across Debian/RHEL).
        nvcc_threads = 2
        ort_jobs = build_parallelism(nvcc_threads)
        print(
            "[INFO] ONNX Runtime build parallelism: --parallel {} --nvcc_threads {} "
            "(usable cores {}, MemAvailable {})".format(
                ort_jobs,
                nvcc_threads,
                usable_cpu_count(),
                "{:.1f} GB".format(available_memory_gb())
                if available_memory_gb() is not None
                else "unknown",
            )
        )
        df += """
RUN ./build.sh ${{COMMON_BUILD_ARGS}} --parallel {} --nvcc_threads {} --update --build {}
""".format(
            ort_jobs, nvcc_threads, ep_flags
        )

    # ROCm: Copy built ONNX Runtime artifacts to /opt/onnxruntime
    if FLAGS.enable_rocm:
        df += """
#
# Stage C++ artifacts for the Triton onnxruntime backend
#
WORKDIR /workspace
RUN mkdir -p /opt/onnxruntime/lib /opt/onnxruntime/include /opt/onnxruntime/bin /opt/onnxruntime/test

# Stage ORT + MIGraphX shared libraries from the pip install into /opt/onnxruntime
RUN SP=$(python3 -c "import site; print(site.getsitepackages()[0])") && \\
    CAPI=$SP/onnxruntime/capi && \\
    DST=/opt/onnxruntime/lib && \\
    cp -a $CAPI/libonnxruntime.so* $DST/ 2>/dev/null || true && \\
    cp -a $CAPI/libonnxruntime_providers_*.so* $DST/ 2>/dev/null || true && \\
    find $SP $SP/migraphx_libs /opt/rocm/lib -maxdepth 4 \\
      \\( -name 'libmigraphx*.so*' -o -name '*onnxruntime_ep*.so*' \\) \\
      -exec cp -a {} $DST/ \\; 2>/dev/null || true && \\
    ls -l $DST && \\
    test -n "$(ls $DST/libonnxruntime.so.* 2>/dev/null)" && \\
    cd $DST && \\
    ORT_SO=$(ls libonnxruntime.so.* | head -1) && \\
    ln -sfn $ORT_SO libonnxruntime.so.1 && \\
    ln -sfn $ORT_SO libonnxruntime.so && \\
    echo 1.29.0 > /opt/onnxruntime/ort_onnx_version.txt && \\
    printf '%s\\n' $CAPI $SP/migraphx_libs $DST > /etc/ld.so.conf.d/triton-ort.conf && \\
    ldconfig && \\
    ls -l $DST

# C/C++ headers are not in the pip wheel. Copy tools/ort_headers/1.29.0/
# (same layout as rocm10.2_r26.10). C++ headers are required to compile
# onnxruntime-ep-amdgpu. build.py must not hipify this folder: hipify-perl
# rewrites any *.h that mentions cuda.
COPY tools/ort_headers/1.29.0/ /opt/onnxruntime/include/
RUN test -f /opt/onnxruntime/include/onnxruntime_cxx_api.h && \\
    grep -q 'include <algorithm>' /opt/onnxruntime/include/onnxruntime_cxx_inline.h && \\
    ls -l /opt/onnxruntime/include /opt/onnxruntime/lib

RUN cd /opt/onnxruntime/lib && \\
    for i in `find . -mindepth 1 -maxdepth 1 -type f -name '*\\.so*'`; do \\
        patchelf --set-rpath '$ORIGIN' $i || true; \\
    done
"""
        # pip onnxruntime-ep-migraphx is the unfixed wheel (no PREWARM_STAGING /
        # PRIVATE_CAPTURE_STREAM). When --migraphx-ep-repo is set, rebuild
        # libmigraphx-ep.so from that git ref and overlay it.
        if FLAGS.migraphx_ep_repo:
            pkg_prefix, pkg_file_ver = migraphx_deb_identity(
                FLAGS.migraphx_package_version
            )
            df += """
#
# Rebuild libmigraphx-ep.so from --migraphx-ep-repo / --migraphx-ep-branch.
# amdrocm10-migraphx-dev provides find_package(migraphx). ROCm 10 installs
# that cmake package under /opt/rocm/extras-10, not /opt/rocm/lib/cmake.
# After overlay, patchelf $ORIGIN so the plugin finds libmigraphx_c.so.3 next
# to itself in backends/onnxruntime (extras-10 is not in the final image).
#
ARG MIGRAPHX_PACKAGE_URL={pkg_url}
ARG MIGRAPHX_PACKAGE_PREFIX={pkg_prefix}
ARG MIGRAPHX_PACKAGE_VERSION={pkg_file_ver}
ARG MIGRAPHX_EP_REPO={ep_repo}
ARG MIGRAPHX_EP_BRANCH={ep_branch}
ARG MIGRAPHX_EP_CACHE_BUST
ARG ONNXRUNTIME_BUILD_CONFIG={ort_config}
RUN mkdir -p /opt/onnxruntime/lib/cmake/onnxruntime && \\
    printf '%s\\n' \\
      'get_filename_component(_ort_root "${{CMAKE_CURRENT_LIST_DIR}}/../../.." ABSOLUTE)' \\
      'add_library(onnxruntime::onnxruntime SHARED IMPORTED)' \\
      'set_target_properties(onnxruntime::onnxruntime PROPERTIES' \\
      ' IMPORTED_LOCATION "${{_ort_root}}/lib/libonnxruntime.so"' \\
      ' INTERFACE_INCLUDE_DIRECTORIES "${{_ort_root}}/include")' \\
      > /opt/onnxruntime/lib/cmake/onnxruntime/onnxruntimeConfig.cmake
RUN set -e && \\
    (command -v curl >/dev/null 2>&1 || (apt-get update && apt-get install -y --no-install-recommends curl ca-certificates git)) && \\
    cd /tmp && \\
    PKG_VER_URL="$(printf '%s' "${{MIGRAPHX_PACKAGE_VERSION}}" | sed 's/+/%2B/g')" && \\
    echo "Downloading ${{MIGRAPHX_PACKAGE_PREFIX}}_${{MIGRAPHX_PACKAGE_VERSION}} from ${{MIGRAPHX_PACKAGE_URL}}" && \\
    curl -fSL -o ${{MIGRAPHX_PACKAGE_PREFIX}}_${{MIGRAPHX_PACKAGE_VERSION}}_amd64.deb ${{MIGRAPHX_PACKAGE_URL}}/${{MIGRAPHX_PACKAGE_PREFIX}}_${{PKG_VER_URL}}_amd64.deb && \\
    curl -fSL -o ${{MIGRAPHX_PACKAGE_PREFIX}}-dev_${{MIGRAPHX_PACKAGE_VERSION}}_amd64.deb ${{MIGRAPHX_PACKAGE_URL}}/${{MIGRAPHX_PACKAGE_PREFIX}}-dev_${{PKG_VER_URL}}_amd64.deb && \\
    (dpkg -i --force-depends /tmp/${{MIGRAPHX_PACKAGE_PREFIX}}_*.deb /tmp/${{MIGRAPHX_PACKAGE_PREFIX}}-dev_*.deb || (apt-get update && apt-get install -f -y)) && \\
    rm -f /tmp/${{MIGRAPHX_PACKAGE_PREFIX}}*.deb && \\
    find /opt/rocm \\( -name 'migraphx-config.cmake' -o -name 'migraphxConfig.cmake' \\) | tee /tmp/migraphx_cmake_files.txt && \\
    if [ ! -s /tmp/migraphx_cmake_files.txt ]; then echo "ERROR: migraphx-config.cmake not found under /opt/rocm after dpkg"; exit 1; fi
RUN echo "MIGraphX plugin EP cache-bust token: ${{MIGRAPHX_EP_CACHE_BUST}}" && \\
    set -e && \\
    (command -v git >/dev/null 2>&1 || (apt-get update && apt-get install -y --no-install-recommends git ca-certificates)) && \\
    cd /workspace && rm -rf onnxruntime-ep-amdgpu && git init onnxruntime-ep-amdgpu && \\
    git -C onnxruntime-ep-amdgpu remote add origin ${{MIGRAPHX_EP_REPO}} && \\
    git -C onnxruntime-ep-amdgpu fetch --depth 1 origin ${{MIGRAPHX_EP_BRANCH}} && \\
    git -C onnxruntime-ep-amdgpu checkout --detach FETCH_HEAD && \\
    git -C onnxruntime-ep-amdgpu submodule update --init --recursive && \\
    cd onnxruntime-ep-amdgpu && \\
    pip3 install --no-cache-dir --upgrade ninja "packaging>=24.2" cmake==4.2.3 && \\
    MGX_EP_CMAKE_BIN=$(python3 -c "import cmake, os; print(os.path.join(os.path.dirname(cmake.__file__), 'data', 'bin'))") && \\
    export PATH="$MGX_EP_CMAKE_BIN:$PATH" && \\
    export CXXFLAGS="-D__HIP_PLATFORM_AMD__=1 -w -I/opt/rocm/include" && \\
    if [ -f /opt/rocm/extras-10/lib/cmake/migraphx/migraphx-config.cmake ]; then \\
      MGX_HOME=/opt/rocm/extras-10; \\
    elif [ -f /opt/rocm/lib/cmake/migraphx/migraphx-config.cmake ]; then \\
      MGX_HOME=/opt/rocm; \\
    else \\
      echo "ERROR: migraphx-config.cmake not in extras-10 or /opt/rocm/lib/cmake/migraphx"; \\
      cat /tmp/migraphx_cmake_files.txt || true; \\
      exit 1; \\
    fi && \\
    echo "Using MIGraphX cmake package at $MGX_HOME" && \\
    ./build.sh --config ${{ONNXRUNTIME_BUILD_CONFIG}} \\
      --cmake_generator Ninja \\
      --cmake_path "$MGX_EP_CMAKE_BIN/cmake" \\
      --onnxrt_home /opt/onnxruntime \\
      --use_migraphx \\
      --migraphx_home "$MGX_HOME" \\
      --compile_no_warning_as_error \\
      --parallel $(nproc) \\
      --build_dir build.EP.MGX \\
      --hip_path /opt/rocm && \\
    if [ ! -f build.EP.MGX/${{ONNXRUNTIME_BUILD_CONFIG}}/src/migraphx/libmigraphx-ep.so ]; then \\
      echo "ERROR: MIGraphX plugin EP build failed; libmigraphx-ep.so not found"; \\
      exit 1; \\
    fi && \\
    cp build.EP.MGX/${{ONNXRUNTIME_BUILD_CONFIG}}/src/migraphx/libmigraphx-ep.so /opt/onnxruntime/lib/ && \\
    patchelf --set-rpath '$ORIGIN' /opt/onnxruntime/lib/libmigraphx-ep.so && \\
    SP=$(python3 -c "import site; print(site.getsitepackages()[0])") && \\
    mkdir -p $SP/onnxruntime_ep_migraphx && \\
    cp /opt/onnxruntime/lib/libmigraphx-ep.so $SP/onnxruntime_ep_migraphx/libmigraphx-ep.so && \\
    echo "MIGraphX plugin EP rebuilt from ${{MIGRAPHX_EP_REPO}} @ ${{MIGRAPHX_EP_BRANCH}}"
""".format(
                pkg_url=FLAGS.migraphx_package_url,
                pkg_prefix=pkg_prefix,
                pkg_file_ver=pkg_file_ver,
                ep_repo=FLAGS.migraphx_ep_repo,
                ep_branch=FLAGS.migraphx_ep_branch,
                ort_config=FLAGS.ort_build_config,
            )
        # Write dockerfile and return early for ROCm
        with open(output_file, "w") as dfile:
            dfile.write(df)
            return

    df += """
#
# Copy all artifacts needed by the backend to /opt/onnxruntime
#
WORKDIR /opt/onnxruntime
RUN cp /workspace/onnxruntime/LICENSE . \\
    && cat /workspace/onnxruntime/cmake/external/onnx/VERSION_NUMBER > ort_onnx_version.txt

# ONNX Runtime headers, libraries and binaries
WORKDIR /opt/onnxruntime/include
RUN cp /workspace/onnxruntime/include/onnxruntime/core/session/onnxruntime_c_api.h . \\
    && cp /workspace/onnxruntime/include/onnxruntime/core/session/onnxruntime_session_options_config_keys.h . \\
    && cp /workspace/onnxruntime/include/onnxruntime/core/providers/cpu/cpu_provider_factory.h . \\
    && cp /workspace/onnxruntime/include/onnxruntime/core/session/onnxruntime_ep_c_api.h . \\
    && cp /workspace/onnxruntime/include/onnxruntime/core/session/onnxruntime_error_code.h .

WORKDIR /opt/onnxruntime/lib
RUN cp /workspace/build/${ONNXRUNTIME_BUILD_CONFIG}/libonnxruntime_providers_shared.so . \\
    && cp /workspace/build/${ONNXRUNTIME_BUILD_CONFIG}/libonnxruntime.so .

WORKDIR /opt/onnxruntime/bin
RUN cp /workspace/build/${ONNXRUNTIME_BUILD_CONFIG}/onnxruntime_perf_test . \\
    && cp /workspace/build/${ONNXRUNTIME_BUILD_CONFIG}/onnx_test_runner . \\
    && chmod a+x *
"""

    if FLAGS.enable_gpu:
        df += """
RUN cp /workspace/build/${ONNXRUNTIME_BUILD_CONFIG}/libonnxruntime_providers_cuda.so \
       /opt/onnxruntime/lib
"""

    if FLAGS.ort_tensorrt:
        df += """
# TensorRT specific headers and libraries
RUN cp /workspace/build/${ONNXRUNTIME_BUILD_CONFIG}/libonnxruntime_providers_tensorrt.so \
       /opt/onnxruntime/lib
"""

    if FLAGS.ort_openvino is not None:
        df += """
# OpenVino specific headers and libraries
RUN cp -r ${INTEL_OPENVINO_DIR}/docs/licensing /opt/onnxruntime/LICENSE.openvino

RUN cp /workspace/onnxruntime/include/onnxruntime/core/providers/openvino/openvino_provider_factory.h \
       /opt/onnxruntime/include

RUN apt-get update && apt-get install -y --no-install-recommends libtbb12

RUN cp /workspace/build/${ONNXRUNTIME_BUILD_CONFIG}/libonnxruntime_providers_openvino.so \
       /opt/onnxruntime/lib && \
    cp ${INTEL_OPENVINO_DIR}/runtime/lib/intel64/libopenvino.so.${ONNXRUNTIME_OPENVINO_VERSION} \
       /opt/onnxruntime/lib && \
    cp ${INTEL_OPENVINO_DIR}/runtime/lib/intel64/libopenvino_c.so.${ONNXRUNTIME_OPENVINO_VERSION} \
       /opt/onnxruntime/lib && \
    cp ${INTEL_OPENVINO_DIR}/runtime/lib/intel64/libopenvino_intel_cpu_plugin.so \
       /opt/onnxruntime/lib && \
    cp ${INTEL_OPENVINO_DIR}/runtime/lib/intel64/libopenvino_ir_frontend.so.${ONNXRUNTIME_OPENVINO_VERSION} \
       /opt/onnxruntime/lib && \
    cp ${INTEL_OPENVINO_DIR}/runtime/lib/intel64/libopenvino_onnx_frontend.so.${ONNXRUNTIME_OPENVINO_VERSION} \
       /opt/onnxruntime/lib && \
    cp /usr/lib/x86_64-linux-gnu/libtbb.so.* /opt/onnxruntime/lib

RUN OV_SHORT_VERSION=`echo ${ONNXRUNTIME_OPENVINO_VERSION} | awk '{ split($0,a,"."); print substr(a[1],3) a[2] a[3] }'` && \
    (cd /opt/onnxruntime/lib && \
        chmod a-x * && \
        ln -s libopenvino.so.${ONNXRUNTIME_OPENVINO_VERSION} libopenvino.so.${OV_SHORT_VERSION} && \
        ln -s libopenvino.so.${ONNXRUNTIME_OPENVINO_VERSION} libopenvino.so && \
        ln -s libopenvino_c.so.${ONNXRUNTIME_OPENVINO_VERSION} libopenvino_c.so.${OV_SHORT_VERSION} && \
        ln -s libopenvino_c.so.${ONNXRUNTIME_OPENVINO_VERSION} libopenvino_c.so && \
        ln -s libopenvino_ir_frontend.so.${ONNXRUNTIME_OPENVINO_VERSION} libopenvino_ir_frontend.so.${OV_SHORT_VERSION} && \
        ln -s libopenvino_ir_frontend.so.${ONNXRUNTIME_OPENVINO_VERSION} libopenvino_ir_frontend.so && \
        ln -s libopenvino_onnx_frontend.so.${ONNXRUNTIME_OPENVINO_VERSION} libopenvino_onnx_frontend.so.${OV_SHORT_VERSION} && \
        ln -s libopenvino_onnx_frontend.so.${ONNXRUNTIME_OPENVINO_VERSION} libopenvino_onnx_frontend.so)
"""
    # Linking compiled ONNX Runtime libraries to their corresponding versioned libraries
    df += """
RUN cd /opt/onnxruntime/lib \
        && ln -s libonnxruntime.so libonnxruntime.so.1 \
        && ln -s libonnxruntime.so.1 libonnxruntime.so.${ONNXRUNTIME_VERSION}
"""
    df += """
RUN cd /opt/onnxruntime/lib && \
    for i in `find . -mindepth 1 -maxdepth 1 -type f -name '*\\.so*'`; do \
        patchelf --set-rpath '$ORIGIN' $i; \
    done

# For testing copy ONNX custom op library and model
RUN mkdir -p /opt/onnxruntime/test && \
    cp /workspace/build/${ONNXRUNTIME_BUILD_CONFIG}/libcustom_op_library.so \
       /opt/onnxruntime/test && \
    cp /workspace/build/${ONNXRUNTIME_BUILD_CONFIG}/testdata/custom_op_library/custom_op_test.onnx \
       /opt/onnxruntime/test
"""
    df += """
CMD ["/bin/bash"]
"""

    with open(output_file, "w") as dfile:
        dfile.write(df)


def preprocess_gpu_flags():
    if not FLAGS.enable_rocm:
        if "CUDNN_VERSION" in os.environ:
            if FLAGS.cudnn_home is None:
                FLAGS.cudnn_home = "/usr"

        if FLAGS.cuda_home is None:
            FLAGS.cuda_home = "/usr/local/cuda"

        if (FLAGS.cuda_home is None) or (FLAGS.cudnn_home is None):
            print("error: linux build requires --cudnn-home and --cuda-home")

    if FLAGS.tensorrt_home is None:
        if target_platform() == "rhel":
            if platform.machine().lower() == "aarch64":
                FLAGS.tensorrt_home = "/usr/local/cuda/targets/sbsa-linux/"
            else:
                FLAGS.tensorrt_home = "/usr/local/cuda/targets/x86_64-linux/"
        else:
            FLAGS.tensorrt_home = "/usr/src/tensorrt"

    # ROCm defaults
    if FLAGS.enable_rocm:
        if FLAGS.rocm_home is None:
            FLAGS.rocm_home = "/opt/rocm"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--triton-container",
        type=str,
        required=True,
        help="Triton base container to use for ORT build.",
    )
    parser.add_argument("--ort-version", type=str, required=True, help="ORT version.")
    parser.add_argument(
        "--output", type=str, required=True, help="File to write Dockerfile to."
    )
    parser.add_argument(
        "--enable-gpu", action="store_true", required=False, help="Enable GPU support"
    )
    parser.add_argument(
        "--ort-build-config",
        type=str,
        default="Release",
        choices=["Debug", "Release", "RelWithDebInfo"],
        help="ORT build configuration.",
    )
    parser.add_argument(
        "--target-platform",
        required=False,
        default=None,
        help='Target for build, can be "linux" or "rhel". If not specified, build targets the current platform.',
    )

    parser.add_argument(
        "--cuda-version", type=str, required=False, help="Version for CUDA."
    )
    parser.add_argument(
        "--cuda-home", type=str, required=False, help="Home directory for CUDA."
    )
    parser.add_argument(
        "--cudnn-home", type=str, required=False, help="Home directory for CUDNN."
    )
    parser.add_argument(
        "--ort-openvino",
        type=str,
        required=False,
        help="Enable OpenVino execution provider using specified OpenVINO version.",
    )
    parser.add_argument(
        "--ort-tensorrt",
        action="store_true",
        required=False,
        help="Enable TensorRT execution provider.",
    )
    parser.add_argument(
        "--tensorrt-home", type=str, required=False, help="Home directory for TensorRT."
    )
    parser.add_argument(
        "--onnx-tensorrt-tag", type=str, default="", help="onnx-tensorrt repo tag."
    )
    parser.add_argument(
        "--trt-version",
        type=str,
        default=os.environ.get("TRT_VERSION", ""),
        help="TRT version.",
    )

    # ROCm/MIGraphX arguments
    parser.add_argument(
        "--enable-rocm", action="store_true", required=False, help="Enable ROCm GPU support"
    )
    parser.add_argument(
        "--rocm-version", type=str, required=False, help="Version for ROCm."
    )
    parser.add_argument(
        "--rocm-home", type=str, required=False, help="Home directory for ROCm."
    )
    parser.add_argument(
        "--ort-migraphx",
        action="store_true",
        required=False,
        help="Enable MIGraphX execution provider.",
    )
    parser.add_argument(
        "--onnxruntime-repo",
        type=str,
        default="https://github.com/ROCm/onnxruntime",
        help="ONNX Runtime (ROCm) git repo URL for build-from-source.",
    )
    parser.add_argument(
        "--onnxruntime-branch",
        type=str,
        default="target_batch_compile",
        help="ONNX Runtime (ROCm) git branch for build-from-source.",
    )
    parser.add_argument(
        "--migraphx-repo",
        type=str,
        default="https://github.com/ROCm/AMDMIGraphX.git",
        help="MIGraphX git repo URL for build-from-source.",
    )
    parser.add_argument(
        "--migraphx-branch",
        type=str,
        default="release/rocm-rel-7.2",
        help="MIGraphX git branch for build-from-source.",
    )
    parser.add_argument(
        "--migraphx-package-url",
        type=str,
        default="https://stable.repo.amd.com/rocm/migraphx/packages/debian12/pool/main",
        help="Base URL of the prebuilt amdrocm-migraphx .deb pool.",
    )
    parser.add_argument(
        "--migraphx-package-version",
        type=str,
        default="2.19.0+rocm10.2.0",
        help="Version tag from build.py; mapped to the debian12 pool filename.",
    )
    parser.add_argument(
        "--migraphx-ep-repo",
        type=str,
        default="",
        help="onnxruntime-ep-amdgpu git URL. When set, rebuild libmigraphx-ep.so "
        "from this repo instead of keeping the pip wheel.",
    )
    parser.add_argument(
        "--migraphx-ep-branch",
        type=str,
        default="",
        help="onnxruntime-ep-amdgpu git branch, tag, or commit.",
    )

    FLAGS = parser.parse_args()
    if FLAGS.enable_gpu or FLAGS.enable_rocm:
        preprocess_gpu_flags()

    print(f"[INFO] Print stored values used for {FLAGS.output} generation")
    for name, value in sorted(vars(FLAGS).items()):
        print("  {}: {}".format(name, value))

    dockerfile_for_linux(FLAGS.output)
