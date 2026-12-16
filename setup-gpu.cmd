@echo off
cd /d "%~dp0"
if not exist .env\Scripts\python.exe (
 echo Run start.cmd first to install the application
 exit /b 1
)
.env\Scripts\python -m pip install --upgrade --target .env\gpu --no-deps onnxruntime-gpu==1.22.0 nvidia-cublas-cu12==12.9.2.10 nvidia-cudnn-cu12==9.10.2.21 nvidia-cuda-runtime-cu12==12.9.79 nvidia-cufft-cu12==11.4.1.4 nvidia-cuda-nvrtc-cu12==12.9.86 nvidia-ml-py==13.620.70
