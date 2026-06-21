# AFL 完整复现计划大纲

## 1. 复现定位

本项目复现论文 `AFL: A Single-Round Analytic Approach for Federated Learning with Pre-trained Models`。复现重点不是工业缺陷数据，也不是从零训练大模型，而是验证 AFL 在 frozen pre-trained backbone 场景下提出的解析式联邦学习流程：

1. client 端用冻结预训练 backbone 提取特征。
2. client 端用 least squares / ridge regression 一次性求 analytic classifier。
3. server 端用 Absolute Aggregation Law 单轮聚合。
4. 用 RI process 解决 client 本地矩阵 rank-deficient 或 ill-conditioned 问题。
5. 验证聚合结果对数据划分、non-IID 程度和 client 数量基本不敏感。

完整复现目标分为四层：

1. 数学正确性复现：证明 AFL 聚合结果与 centralized analytic training 等价或数值接近。
2. 核心实验复现：在 CIFAR-10 上复现 frozen ResNet-18 + AFL 的主结果。
3. 论文表格复现：尽量覆盖 Table 1、Table 2、Table 3、Table 4 中 AFL 相关结果。
4. baseline 复现：在资源允许时复现 FedAvg、FedProx、MOON、FedGen、FedDyn、FedNTD、FedDisco 等对照方法。

## 2. 对外部 AI 建议的修正

附件中的建议大方向正确：AFL 的核心是矩阵闭式解，而不是复杂训练技巧。但需要更精确地区分三种实现层级：

1. `sufficient statistics` 聚合：利用 `sum(X_k^T X_k)` 和 `sum(X_k^T Y_k)` 直接恢复 centralized solution。这个版本最容易写对，适合 sanity check。
2. 论文 AA Law 聚合：使用论文公式递推聚合 `W_agg,k^r`，这是正式复现 Algorithm 1 必须实现的版本。
3. 官方代码对照：如果官方 repo 可用，应跑通官方配置，用来核对参数、backbone、partition 和实验结果，但本项目仍应保留自己的最小可读实现。

因此，不能只实现 sufficient statistics 后就声称完整复现 AFL；它只能证明数学等价性，正式复现必须包含 AA Law + RI recovery。

## 3. 论文算法拆解

### 3.1 特征提取

每个 client 使用相同的 frozen backbone：

```text
x_k,j = f_backbone(X_k,j, Theta)
```

其中 `Theta` 不训练。对第 `k` 个 client：

```text
X_k in R^(N_k x d)
Y_k in R^(N_k x C)
```

`d` 是 embedding 维度，`C` 是类别数。

### 3.2 本地解析训练

原始 least squares：

```text
W_k = X_k^dagger Y_k
```

实际复现优先使用 RI/ridge 版本：

```text
C_k^r = X_k^T X_k + gamma I
W_k^r = (C_k^r)^(-1) X_k^T Y_k
```

默认：

```text
gamma = 1
```

实现时必须避免显式求逆，优先用 `torch.linalg.solve` 或 `scipy.linalg.solve`。

### 3.3 Server 端聚合

实现两个聚合器：

1. Sanity check 聚合器：

```text
C_sum = sum_k (C_k^r - gamma I)
B_sum = sum_k C_k^r W_k^r
W = solve(C_sum, B_sum)
```

2. 论文 AA Law 聚合器：

```text
W_agg,k^r = W_agg * W_agg,k-1^r + W_k * W_k^r
C_agg,k^r = C_agg,k-1^r + C_k^r
W_agg,K = solve(C_agg,K^r - K gamma I, C_agg,K^r W_agg,K^r)
```

注意：AA Law 中的权重矩阵要严格按论文公式实现，并用小矩阵测试验证与 sufficient statistics 版本一致。

## 4. 完整实验矩阵

### 4.1 必做实验 A：Dummy Data 数学验证

目的：证明实现没有公式错误。

配置：

```text
num_samples: 1,000 或更小
feature_dim: 32, 128
num_classes: 10
num_clients: 2, 5, 10, 100
gamma: 1
partition: random split
```

指标：

```text
||W_sufficient - W_central||_F
||W_aa_law - W_central||_F
||W_aa_law - W_sufficient||_F
```

成功标准：误差达到 `1e-5` 到 `1e-7` 量级，具体取决于 float32/float64。

### 4.2 必做实验 B：CIFAR-10 主复现

目的：复现论文主现象。

配置：

```text
dataset: CIFAR-10
backbone: ImageNet pre-trained ResNet-18
classifier: analytic linear head
num_clients: 100
gamma: 1
partition: Dirichlet alpha=0.1, alpha=0.05; Sharding s=4, s=2
```

论文参考结果：

```text
CIFAR-10 + ResNet-18 + AFL: 80.75%
```

指标：

```text
top-1 accuracy
||W_AFL - W_central||_F
feature extraction time
local solve time
aggregation time
```

### 4.3 应做实验 C：Partition Invariance

目的：验证 AFL 不受数据异质性影响。

配置：

```text
dataset: CIFAR-100
num_clients: 100
partition: IID, Dirichlet alpha=1, 0.1, 0.01, 0.005
```

论文 Table 2 现象：

```text
AFL accuracy 基本保持不变
FedAvg 随 alpha 变小明显下降
```

如果算力不足，可先用 CIFAR-10 做相同实验，再把 CIFAR-100 作为增强目标。

### 4.4 应做实验 D：Client Number Invariance

目的：验证 client 数量增加时 AFL 结果不变。

配置：

```text
dataset: CIFAR-100 或 CIFAR-10
num_clients: 100, 500, 1000
partition: Dirichlet alpha=0.1
```

记录：

```text
accuracy
aggregation time
memory usage
failed clients or empty clients count
```

注意：client 数量过大时，单个 client 样本数可能小于 feature dimension，必须依赖 RI process。

### 4.5 应做实验 E：RI Process Ablation

目的：复现 Table 3 的核心结论，即 RI recovery 可以消除 gamma 对最终结果的影响。

配置：

```text
gamma: 0, 0.1, 1, 10, 100
num_clients: 100, 500, 1000
dataset: CIFAR-100 或 CIFAR-10
```

比较：

```text
with RI recovery
without RI recovery
```

预期：

1. `gamma = 0` 在大 client 数量下可能失败或不稳定。
2. 没有 RI recovery 时，gamma 越大 accuracy 偏移越明显。
3. 有 RI recovery 时，不同 gamma 的最终结果应基本一致。

### 4.6 可选实验 F：Backbone Ablation

目的：复现 Table 4。

配置：

```text
backbone: ResNet-18, VGG11, ViT-B-16
dataset: CIFAR-10, CIFAR-100, Tiny-ImageNet
```

论文参考：

```text
ResNet-18: CIFAR-10 80.75, CIFAR-100 58.56, Tiny-ImageNet 54.67
VGG11:     CIFAR-10 82.72, CIFAR-100 60.43, Tiny-ImageNet 54.73
ViT-B-16:  CIFAR-10 93.92, CIFAR-100 75.45, Tiny-ImageNet 82.02
```

此部分主要受模型下载、显存/内存和特征提取时间影响。

### 4.7 困难实验 G：完整 Baseline 对比

目的：复现 Table 1 中所有方法。

方法：

```text
FedAvg
FedProx
MOON
FedGen
FedDyn
FedNTD
FedDisco
AFL
```

数据：

```text
CIFAR-10
CIFAR-100
Tiny-ImageNet
```

partition：

```text
Dirichlet NIID-1
Sharding NIID-2
```

风险：这些 baseline 需要多轮通信、多次训练和大量调参，不适合作为第一阶段目标。若时间有限，只做 FedAvg baseline 即可。

## 5. 数据集计划

不需要工业产品损伤数据库。完整论文复现优先使用公开数据：

1. CIFAR-10：第一主数据集。
2. CIFAR-100：验证 Table 1/2/3 更重要。
3. Tiny-ImageNet：完整复现时加入。

工业缺陷数据只适合作为额外应用实验，例如 MVTec AD、NEU Surface Defect、DAGM、PCB defect。它不能替代论文原始复现实验。

## 6. 工程结构

建议结构：

```text
AFL_Reproduction/
├── AFL.pdf
├── README.md
├── REPRODUCTION_PLAN.md
├── requirements.txt
├── configs/
│   ├── dummy.yaml
│   ├── cifar10_resnet18.yaml
│   ├── cifar100_resnet18.yaml
│   └── tinyimagenet_resnet18.yaml
├── src/
│   ├── afl/
│   │   ├── local.py
│   │   ├── aggregate.py
│   │   ├── ri.py
│   │   └── verify.py
│   ├── data/
│   │   ├── datasets.py
│   │   ├── partitions.py
│   │   └── transforms.py
│   ├── models/
│   │   └── backbones.py
│   ├── utils/
│   │   ├── metrics.py
│   │   ├── seed.py
│   │   └── logging.py
│   └── baselines/
│       └── fedavg.py
├── experiments/
│   ├── 00_dummy_verify.py
│   ├── 01_extract_features.py
│   ├── 02_run_afl.py
│   ├── 03_partition_invariance.py
│   ├── 04_ri_ablation.py
│   └── 05_fedavg_baseline.py
├── cache/
│   └── features/
├── results/
│   ├── tables/
│   ├── figures/
│   └── logs/
└── report.md
```

特征提取必须缓存，否则重复实验会浪费大量时间。

## 7. 实现顺序

### Stage 0: 论文和官方代码对照

1. 提取并整理论文 Algorithm 1、Theorem 1、Theorem 2。
2. 查找官方 repo 的参数、默认 backbone、partition 实现和运行脚本。
3. 记录与本地复现不同的地方。

### Stage 1: 纯矩阵 AFL

1. 实现 local ridge solve。
2. 实现 centralized analytic solve。
3. 实现 sufficient statistics aggregation。
4. 实现 AA Law recursive aggregation。
5. 写 dummy data 单元测试。

### Stage 2: 图像特征管线

1. 加载 CIFAR-10。
2. 加载 frozen ResNet-18。
3. 提取 train/test features。
4. 缓存 features 和 labels。
5. 验证 centralized analytic classifier accuracy。

### Stage 3: AFL 主实验

1. 实现 IID partition。
2. 实现 Dirichlet partition。
3. 实现 sharding partition。
4. 跑 CIFAR-10 AFL。
5. 对比 `W_AFL` 和 `W_central`。

### Stage 4: 完整 AFL 实验

1. CIFAR-100。
2. client number invariance。
3. RI ablation。
4. backbone ablation。
5. Tiny-ImageNet。

### Stage 5: Baseline

1. 先实现或复用 FedAvg。
2. 再决定是否扩展 FedProx、MOON、FedDyn 等。
3. Baseline 结果应单独标注训练轮数、学习率、local epochs 和是否与论文完全一致。

## 8. 评估指标

必须记录：

```text
top-1 accuracy
Frobenius norm: ||W_AFL - W_central||_F
relative error: ||W_AFL - W_central||_F / ||W_central||_F
local training time
server aggregation time
communication rounds
uploaded matrix size per client
```

建议记录：

```text
condition number of C_k
number of empty clients
samples per client statistics
feature dimension
dtype: float32 or float64
random seed
```

## 9. 成功标准

最低成功：

1. dummy data 上 `W_AFL` 与 `W_central` 数值一致。
2. CIFAR-10 上完整跑通 frozen backbone + AFL。
3. 不同 partition 下 AFL 结果基本一致。

中等成功：

1. CIFAR-10 结果接近论文 `80.75%`。
2. CIFAR-100 上复现 partition invariance。
3. RI ablation 复现 gamma 可恢复现象。

完整成功：

1. 复现 Table 1 中 AFL 的 CIFAR-10/CIFAR-100/Tiny-ImageNet 结果。
2. 复现 Table 2、Table 3、Table 4 的核心趋势。
3. 至少包含 FedAvg baseline。
4. 报告中清楚说明与原论文结果的偏差来源。

## 10. 风险与应对

1. 官方 repo 环境不可复现：保留自实现版本，并记录依赖差异。
2. 预训练模型下载失败：使用 torchvision 本地缓存，必要时先跑 dummy data 和已缓存 backbone。
3. CIFAR-10 accuracy 低于论文：检查 transform、feature normalization、bias term、ridge gamma、backbone eval mode。
4. AA Law 数值不稳定：先用 float64，小矩阵验证，再切换到 float32。
5. client 太多导致空 client：partition 时记录并处理空 client，或保证每个 client 至少一个样本。
6. Tiny-ImageNet 太慢：降级为 CIFAR-100 完整实验。
7. baseline 训练成本过高：只保留 FedAvg，并把其他方法列为未复现限制。

## 11. 最终报告结构

```text
1. Paper Summary
2. AFL Mathematical Formulation
3. Implementation Details
4. Dummy Data Verification
5. CIFAR-10 Main Results
6. Partition Invariance
7. RI Process Ablation
8. Optional Baseline Comparison
9. Difference from Original Paper
10. Limitations and Future Work
```

报告要明确区分：

1. 哪些是完全复现论文设置。
2. 哪些是资源受限下的近似复现。
3. 哪些是额外 sanity check。
4. 哪些实验没有完成以及原因。

## 12. 当前执行建议

虽然上面是完整版路线图，实际执行仍建议从 `Stage 1` 开始。只要纯矩阵 AFL 和 CIFAR-10 主实验跑通，就已经覆盖论文最关键的 claim；后面的 CIFAR-100、Tiny-ImageNet 和全部 baseline 可以按时间和算力逐步推进。
