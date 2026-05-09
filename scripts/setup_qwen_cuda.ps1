param(
    [string]$VenvPath = ".venv-qwen-cuda",
    [switch]$InstallUnsloth
)

$ErrorActionPreference = "Stop"

py -3.11 -m venv $VenvPath
$python = Join-Path $VenvPath "Scripts\python.exe"

& $python -m pip install --upgrade pip setuptools wheel
& $python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
& $python -m pip install -r training\requirements-qwen.txt

if ($InstallUnsloth) {
    & $python -m pip install --upgrade --force-reinstall --no-cache-dir unsloth unsloth_zoo
}

@'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("cuda", torch.version.cuda)
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
'@ | & $python -
