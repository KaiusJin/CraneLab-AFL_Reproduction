# AFL Reproduction

This repository reproduces the core algorithm from `AFL: A Single-Round Analytic Approach for Federated Learning with Pre-trained Models`.

The current implementation focuses on the AFL algorithm itself:

1. frozen pre-trained ResNet-18 feature extraction,
2. client-side ridge analytic training,
3. server-side Absolute Aggregation Law,
4. RI recovery,
5. comparison against centralized analytic training.

## Environment

See [ENVIRONMENT.md](ENVIRONMENT.md).

Quick setup:

```bash
/Users/kaius/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Stage 1: Matrix Verification

```bash
.venv/bin/python experiments/00_dummy_verify.py
```

Current result:

```text
AA Law vs centralized relative error: 2.90e-14
sufficient-statistics vs centralized relative error: 1.45e-15
```

## Stage 2: Feature Extraction

CIFAR-10 small smoke cache:

```bash
.venv/bin/python experiments/01_extract_features.py \
  --dataset cifar10 \
  --no-download \
  --device cpu \
  --max-train 1024 \
  --max-test 256 \
  --batch-size 64 \
  --output cache/features/cifar10_resnet18_smoke_1024.npz
```

CIFAR-10 full cache:

```bash
.venv/bin/python experiments/01_extract_features.py \
  --dataset cifar10 \
  --no-download \
  --device mps \
  --batch-size 256 \
  --output cache/features/cifar10_resnet18_full.npz
```

Current full cache:

```text
train samples: 50000
test samples: 10000
feature dim: 512
backbone: torchvision ResNet-18 IMAGENET1K_V1
```

CIFAR-100 full cache:

```bash
.venv/bin/python experiments/01_extract_features.py \
  --dataset cifar100 \
  --no-download \
  --device mps \
  --batch-size 256 \
  --output cache/features/cifar100_resnet18_full.npz
```

Current CIFAR-100 full cache:

```text
train samples: 50000
test samples: 10000
feature dim: 512
backbone: torchvision ResNet-18 IMAGENET1K_V1
```

## Stage 3: CIFAR-10 AFL Results

Centralized analytic classifier:

```bash
.venv/bin/python experiments/02_centralized_eval.py \
  --features cache/features/cifar10_resnet18_full.npz
```

Current result:

```text
train accuracy: 85.748%
test accuracy: 84.450%
```

AFL commands:

```bash
.venv/bin/python experiments/03_run_afl.py \
  --features cache/features/cifar10_resnet18_full.npz \
  --num-clients 100 \
  --partition dirichlet \
  --alpha 0.1 \
  --gamma 1
```

```bash
.venv/bin/python experiments/03_run_afl.py \
  --features cache/features/cifar10_resnet18_full.npz \
  --num-clients 100 \
  --partition sharding \
  --shards-per-client 2 \
  --gamma 1
```

Current CIFAR-10 results:

| Partition | Setting | AFL Test Accuracy | Centralized Test Accuracy | Relative Error |
| --- | ---: | ---: | ---: | ---: |
| IID | 100 clients | 84.45% | 84.45% | 3.18e-10 |
| Dirichlet | alpha=0.1 | 84.45% | 84.45% | 2.44e-10 |
| Dirichlet | alpha=0.05 | 84.45% | 84.45% | 2.61e-10 |
| Sharding | s=4 | 84.45% | 84.45% | 2.68e-10 |
| Sharding | s=2 | 84.45% | 84.45% | 1.89e-10 |

This reproduces the key AFL behavior: the single-round aggregated model matches centralized analytic training and is invariant to these client partitions.

## Notes

The paper reports `80.75%` for CIFAR-10 with ResNet-18. This run obtains `84.45%`, likely because the current reproduction uses the latest available `torchvision` ResNet-18 weights and transforms rather than the exact original repository environment. The algorithmic claim is reproduced: AFL and centralized analytic training match under IID and non-IID partitions.

## Stage 4: CIFAR-100 AFL Results

Centralized analytic classifier:

```bash
.venv/bin/python experiments/02_centralized_eval.py \
  --features cache/features/cifar100_resnet18_full.npz
```

Current result:

```text
train accuracy: 63.710%
test accuracy: 61.100%
```

Current CIFAR-100 AFL results:

| Partition | Setting | AFL Test Accuracy | Centralized Test Accuracy | Relative Error |
| --- | ---: | ---: | ---: | ---: |
| Dirichlet | alpha=0.1 | 61.10% | 61.10% | 3.50e-10 |
| Dirichlet | alpha=0.01 | 61.10% | 61.10% | 2.82e-10 |
| Sharding | s=10 | 61.10% | 61.10% | 2.87e-10 |
| Sharding | s=5 | 61.10% | 61.10% | 2.40e-10 |

The paper reports `58.56%` for CIFAR-100 with ResNet-18. This reproduction obtains `61.10%`; as with CIFAR-10, the important reproduced claim is the equality between AFL and centralized analytic training across partitions.
