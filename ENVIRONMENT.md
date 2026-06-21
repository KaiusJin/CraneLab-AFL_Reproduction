# Environment Setup

This project uses a repository-local virtual environment. Do not commit `.venv/`.

## Python

The current working environment was created with Python `3.12.13`:

```bash
/Users/kaius/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 -m venv .venv
```

Activate it with:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
.venv/bin/python -m pip install -r requirements.txt
```

## Verification

Run the matrix-only AFL verification:

```bash
.venv/bin/python experiments/00_dummy_verify.py
```

Check image-stack dependencies:

```bash
.venv/bin/python - <<'PY'
import numpy
import torch
import torchvision

print("numpy", numpy.__version__)
print("torch", torch.__version__)
print("torchvision", torchvision.__version__)
print("mps_available", torch.backends.mps.is_available())
PY
```

In the normal sandbox, `mps_available` may be `False`. In the authorized local execution environment, full CIFAR-10 feature extraction successfully used `--device mps`. Experiments should still support CPU as the fallback.
