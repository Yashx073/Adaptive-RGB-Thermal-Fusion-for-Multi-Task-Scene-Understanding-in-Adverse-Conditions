# Environment Log — Phase 0 (FLIR ADAS v2)

## Hardware (verified)
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB VRAM
- Driver: NVIDIA 620.70.06 (CUDA UMD 13.5 via nvidia-smi)
- CPU: AMD Ryzen 7 4800H with Radeon Graphics
- RAM: 15 GiB
- CUDA toolchain: cu128 (PyTorch wheels)

## Software (verified, `.venv` at repo root, Python 3.13.5)
- PyTorch: 2.11.0+cu128 — `torch.cuda.is_available() = True`, device = RTX 3050 Laptop GPU
- torchvision: 0.26.0+cu128

## `pip freeze`
```
cuda-bindings==12.9.7
cuda-pathfinder==1.6.0
cuda-toolkit==12.8.1
filelock==4.2.4
fsspec==2026.9.0
iniconfig==2.3.1
Jinja2==3.1.6
MarkupSafe==3.0.3
mpmath==1.3.0
networkx==3.7
numpy==2.5.5
nvidia-cublas-cu12==12.8.4.1
nvidia-cuda-cupti-cu12==12.8.90
nvidia-cuda-nvrtc-cu12==12.8.93
nvidia-cuda-runtime-cu12==12.8.90
nvidia-cudnn-cu12==9.19.0.56
nvidia-cufft-cu12==11.3.3.83
nvidia-cufile-cu12==1.13.1.3
nvidia-curand-cu12==10.3.9.90
nvidia-cusolver-cu12==11.7.3.90
nvidia-cusparse-cu12==12.5.8.93
nvidia-cusparselt-cu12==0.7.1
nvidia-nccl-cu12==2.28.9
nvidia-nvjitlink-cu12==12.8.93
nvidia-nvshmem-cu12==3.4.5
nvidia-nvtx-cu12==12.8.90
packaging==26.4
pillow==13.0.0
pluggy==1.7.0
Pygments==2.21.0
pytest==9.2.0
PyYAML==6.0.4
setuptools==78.1.0
sympy==1.14.0
torch==2.11.0+cu128
torchvision==0.26.0+cu128
triton==3.6.0
typing_extensions==4.16.0
wheel==0.48.0
```

## Notes
- Dependencies installed into repo-local `.venv` (rebuilt; the pre-existing `.venv` was a broken stub pointing to another user's home directory).
- GPU training confirmed via logs: PyTorch reports CUDA available on the RTX 3050 Laptop GPU. No training has been run yet; this log records the environment only.
