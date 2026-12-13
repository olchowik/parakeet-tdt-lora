# NeMo's fast TDT loss crashing with a segfault (and the fix)

**Symptom.** Training NVIDIA Parakeet TDT with NeMo on a cloud GPU: the process dies inside the loss with a
segmentation fault and **no Python traceback**. Switching NeMo to its pure-PyTorch fallback
(`loss_name: tdt_pytorch`) "fixes" it, but that fallback is four nested Python loops:
~42 s per batch on an H100, and exactly as slow on an L40S (the GPU is waiting for Python).

**Cause.** Two CUDA runtimes in one environment. The image pinned `numba==0.61.2`, whose CUDA support bundles
CUDA 12.4, while `pip install nemo_toolkit[asr]` pulled a PyTorch built for CUDA 13. NeMo's numba kernels
(`TDTLossNumba`) then crash when they touch PyTorch's CUDA memory.

**Fix.** Don't pin numba; use the separate `numba-cuda` package for CUDA 12, with matching CUDA bindings, on a
plain image (no CUDA toolkit base image needed: NVVM etc. come from pip wheels):

```bash
apt-get install -y libsndfile1 ffmpeg git
pip install "nemo_toolkit[asr]" "numba-cuda[cu12]" "cuda-bindings>=12.9.8,<13"
```

As a Modal image:

```python
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libsndfile1", "ffmpeg", "git")
         .pip_install("nemo_toolkit[asr]", "huggingface_hub[hf_xet]",
                      "numba-cuda[cu12]", "cuda-bindings>=12.9.8,<13"))
```

This resolved (Dec 2026) to torch 2.9.1+cu128, numba 0.68.1, numba-cuda 0.30.4. Result: NeMo's default
`tdt` loss runs at **~18 ms per batch** on an L4 (after a ~7 s one-off JIT compile), with the same values as the
PyTorch reference.

**How it was found.** A small smoke script built four images (the old pin; `numba-cuda` alone;
`numba-cuda` + `cuda-bindings`; the same on a plain Debian image), ran one loss forward/backward on each, and
printed the versions of torch / numba / numba-cuda / the CUDA runtime each one loaded. Cost: about $0.25 of GPU
time. Lesson: when a fast path segfaults, check for mixed CUDA runtimes before falling back to a slow path.
