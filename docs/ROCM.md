# Experimental AMD ROCm support

Linux ROCm uses the existing PyTorch partition engine. Capability reporting distinguishes HIP from NVIDIA CUDA through `torch.version.hip`; PyTorch still requires `cuda:0` as the device name. Windows ROCm, large production models, and other GPU/runtime combinations have not been qualified.

## Setup

First confirm your GPU and host driver against [AMD's compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html). `rocminfo` must enumerate the GPU, and the process needs access to `/dev/kfd` and its `/dev/dri/renderD*` node. Arch Linux results are local validation, not an AMD-supported distribution claim.

Keep the CPU environment and install a matching ROCm PyTorch build separately. For the ROCm 10.2 runtime used here:

```sh
uv venv .venv-rocm --python 3.12
# The ROCm SDK wheels are large; keep the cache on a disk with sufficient space.
export UV_CACHE_DIR="$PWD/.venv-rocm/.uv-cache"
export PIP_CACHE_DIR="$PWD/.venv-rocm/.pip-cache"
# uv 0.14 rejects the SDK's amdclang++ entry point; pip accepts this wheel.
uv pip install --python .venv-rocm/bin/python pip
.venv-rocm/bin/python -m pip install 'rocm-sdk-core==10.2.0' \
  --index-url https://download.pytorch.org/whl/rocm10.2
uv pip install --python .venv-rocm/bin/python \
  'torch==2.16.0+rocm10.2' --index-url https://download.pytorch.org/whl/rocm10.2
uv pip install --python .venv-rocm/bin/python -e '.[compute,dev]' \
  'torch==2.16.0+rocm10.2' 'transformers==5.27.1'
.venv-rocm/bin/python -c 'import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())'
```

Choose a different wheel/runtime pair when required by your hardware; the CPU and NVIDIA installers do not select ROCm automatically. See [PyTorch HIP semantics](https://docs.pytorch.org/docs/2.16/notes/hip.html) for the API conventions.

Run the CLI or UI from this environment:

```sh
.venv-rocm/bin/python -m oblit_swarm.cli verify-gpu-limits --target-pct 50
.venv-rocm/bin/python -m oblit_swarm.cli gui
```

The Debian launcher also accepts `OBLIT_PYTHON` pointing to this environment's absolute Python path. No system Python, driver, or kernel changes are performed by these commands.

For local desktop use, start with 2 CPU cores, a 4 GiB GPU allocator cap, and a 50% pacing target after verification. Leave RAM and VRAM available for the desktop; the `ram_gb` setting controls task admission, not a process memory cap. The small test models below do not require large-model downloads or allocations.

## Limits and validation

The selected VRAM limit applies to PyTorch's caching allocator. It does not cap all driver/library allocations or reserve memory against other processes. A failure to apply the allocator cap stops execution. Small selected limits are not rounded up to 5% of physical VRAM.

ROCm uses synchronized inter-layer duty-cycle pacing. NVIDIA MPS settings are ignored. The verification command checks measured duty cycle; it does not establish a hardware scheduling quota or promise a fixed percentage of total GPU utilization. The desktop UI requires successful pacing verification before accepting a partial GPU share.

Tests include detection with mocked HIP/CUDA runtimes, allocator failure handling, an isolated allocation that must exceed the selected cap, CPU-versus-GPU float32 output for all five supported architectures, and a mixed-device Qwen2 tournament with coordinator restart, export, and reload verification.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv-rocm/bin/python -m pytest -q --tb=short
```

The packaging test additionally needs `dpkg-deb`. CPU CI checks detection and failure behavior; GPU tests require a CUDA or ROCm device and skip on CPU runners. Keep the existing float32 default and witness tolerances when qualifying another GPU.

### Local result — December 26, 2026

- Radeon AI PRO R9700 (`gfx1201`, 31.86 GiB), Arch Linux, installed ROCm 10.2 runtime.
- Python 3.12.16, PyTorch `2.16.0+rocm10.2` (HIP component `7.17.26434`), Transformers 5.27.1: **207 passed, no skips**, including five GPU architecture comparisons, allocator rejection, pacing, and the mixed CPU/GPU tournament with restart/export/reload.
- CPU environment: PyTorch `2.14.1+cpu`, Transformers 5.14.1: **200 passed, 7 GPU-only cases skipped**. Resource tests also pass after the final import-handling cleanup.
- The ROCm environment passes `uv pip check`. Both CPU CI matrix jobs passed on the published integration baseline; feature-branch CI still needs a published commit.

Logs are temporary local artifacts at `/tmp/oblit-rocm-gpu-tests.log` and `/tmp/oblit-rocm-cpu-tests.log`. These results cover small synthetic models on one AMD card. They do not qualify other AMD GPUs, Windows, large production models, or NVIDIA hardware.

## Upstream coordination

Issues, open PRs, issue comments, and inline review comments were checked on December 26, 2026. There was no AMD/ROCm proposal; GitHub Discussions is disabled. This branch builds on the existing [float32 PR #33](https://github.com/shitcoinsherpa/oblit-swarm/pull/33) and the other validated integration prerequisites. It does not replace [precision issue #15](https://github.com/shitcoinsherpa/oblit-swarm/issues/15) or [installer issue #30](https://github.com/shitcoinsherpa/oblit-swarm/issues/30).

The ROCm draft should target the fork's integration branch until the upstream prerequisites land, so its review diff contains only AMD-related changes. Upstream had no contribution guide or PR template at the time of this check. Changes stay scoped, preserve author history, and include tests and explicit qualification limits.
