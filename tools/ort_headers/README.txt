ONNX Runtime 1.29.0 public C and C++ headers. The ROCm build installs ORT
from a pip wheel, which does not ship these headers, and
raw.githubusercontent.com/microsoft/onnxruntime is not reachable from
every build host. tools/gen_ort_dockerfile.py copies 1.29.0/ into the
image instead. The C++ headers (onnxruntime_cxx_api.h and friends) are
required to compile onnxruntime-ep-amdgpu. Do not hipify this folder:
hipify-perl rewrites any *.h that mentions cuda.

The directory name is the ORT version. It must match the wheel pin and
the "1.29.0" written to ort_onnx_version.txt in gen_ort_dockerfile.py.
These headers report ORT_API_VERSION 29.

LICENSE is the MIT license from the onnxruntime 1.29.0 wheel
(onnxruntime/LICENSE). The headers are Copyright (c) Microsoft Corporation.
