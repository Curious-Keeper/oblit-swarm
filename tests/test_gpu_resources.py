"""Backend reporting and participant limits must work on both CUDA and HIP builds."""

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from oblit_swarm.resources import ResourceLimits, apply_runtime_limits, detect_host_capabilities
from oblit_swarm.worker import SwarmWorker
from oblit_swarm.workflows import build_applicability_matrix


@pytest.fixture
def gpu_runtime(monkeypatch):
    runtime = SimpleNamespace(
        version=SimpleNamespace(hip="10.2", cuda=None),
        cuda=SimpleNamespace(
            is_available=Mock(return_value=True),
            get_device_properties=Mock(return_value=SimpleNamespace(name="Test GPU", total_memory=32 * 1024**3)),
            mem_get_info=Mock(return_value=(30 * 1024**3, 32 * 1024**3)),
            set_per_process_memory_fraction=Mock(),
        ),
        set_num_threads=Mock(),
    )
    monkeypatch.setitem(sys.modules, "torch", runtime)
    monkeypatch.setattr("oblit_swarm.resources.os.sched_setaffinity", Mock(), raising=False)
    return runtime


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
@pytest.mark.parametrize("mps_env", [False, True])
def test_backend_reporting_does_not_treat_rocm_as_nvidia(gpu_runtime, monkeypatch, tmp_path, backend, mps_env):
    gpu_runtime.version.hip = "10.2" if backend == "rocm" else None
    gpu_runtime.version.cuda = "13.0" if backend == "cuda" else None
    monkeypatch.delenv("CUDA_MPS_PIPE_DIRECTORY", raising=False)
    if mps_env:
        monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", "/tmp/test-mps")
    gpu = detect_host_capabilities(tmp_path)["gpu"]
    assert gpu["available"] is True
    assert gpu["backend"] == backend
    assert gpu["runtime_version"] == ("10.2" if backend == "rocm" else "13.0")
    assert gpu["vram_total_gb"] == 32.0
    assert gpu["partial_compute_verified"] is False
    expected = "cuda_mps_thread_pct+duty_cycle" if backend == "cuda" and mps_env else "duty_cycle_pacing"
    assert gpu["partial_compute_mechanism"] == expected


def test_hip_build_without_a_visible_gpu_reports_cpu(gpu_runtime, tmp_path):
    gpu_runtime.cuda.is_available.return_value = False
    gpu = detect_host_capabilities(tmp_path)["gpu"]
    assert gpu["available"] is False
    assert gpu["backend"] == "cpu"
    assert gpu["enforced_limits"] == []


@pytest.mark.parametrize("hip", [None, "10.2"])
def test_memory_fraction_does_not_exceed_small_selected_limit(gpu_runtime, hip):
    gpu_runtime.version.hip = hip
    applied = apply_runtime_limits(ResourceLimits(gpu_vram_gb=0.25))
    expected = 0.25 / 32
    gpu_runtime.cuda.set_per_process_memory_fraction.assert_called_once_with(expected, 0)
    assert applied["vram_fraction"] == expected


def test_gpu_memory_cap_failure_stops_before_unbounded_work(gpu_runtime):
    gpu_runtime.cuda.set_per_process_memory_fraction.side_effect = RuntimeError("unsupported allocator")
    with pytest.raises(RuntimeError, match="cannot apply the selected GPU memory limit"):
        apply_runtime_limits(ResourceLimits(gpu_vram_gb=1))


def test_cpu_mode_does_not_set_a_gpu_memory_cap(gpu_runtime):
    assert apply_runtime_limits(ResourceLimits(gpu_vram_gb=0))["vram_fraction"] is None
    gpu_runtime.cuda.set_per_process_memory_fraction.assert_not_called()


@pytest.mark.parametrize("limit, expected", [(0, "cpu"), (1, "cuda:0")])
def test_rocm_worker_uses_pytorch_cuda_device_names(limit, expected):
    worker = SimpleNamespace(
        device_override=None, limits=ResourceLimits(gpu_vram_gb=limit),
        capabilities={"gpu": {"available": True, "backend": "rocm"}},
    )
    assert SwarmWorker._choose_device(worker) == expected


def test_rocm_applicability_is_explicitly_experimental():
    records = {row["backend"]: row for row in build_applicability_matrix("qwen2", "tournament")}
    assert records["rocm"]["supported"] is True
    assert records["rocm"]["experimental"] is True
    assert records["cuda"]["experimental"] is False
    unsupported = build_applicability_matrix("mamba", "tournament")
    assert all(row["supported"] is False and row["experimental"] is False for row in unsupported)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_allocator_actually_refuses_allocations_above_the_selected_limit():
    # Isolate the deliberate OOM and allocator configuration from other GPU tests.
    script = """
import torch
from oblit_swarm.resources import ResourceLimits, apply_runtime_limits
applied = apply_runtime_limits(ResourceLimits(gpu_vram_gb=0.25))
assert applied['vram_fraction'] > 0
small = torch.ones(1024, device='cuda')
assert small.sum().item() == 1024
try:
    too_large = torch.empty(512 * 1024**2, dtype=torch.uint8, device='cuda')
except torch.OutOfMemoryError:
    pass
else:
    raise AssertionError('allocator exceeded the selected 256 MiB limit')
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
