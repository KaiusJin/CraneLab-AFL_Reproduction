# AFL 复现报告

## 1. 复现目标

本文复现 `AFL: A Single-Round Analytic Approach for Federated Learning with Pre-trained Models` 的核心算法。重点不是复现所有传统 FL baseline，而是验证 AFL 的主要数学与实验 claim：

1. 冻结预训练 backbone，将图像样本映射为固定特征。
2. 每个 client 本地用 ridge / least-squares 解析解训练线性分类头。
3. server 用 Absolute Aggregation Law 单轮聚合 client 的解析解。
4. 用 RI recovery 去除 regularization intermediary 引入的偏差。
5. 验证 AFL 结果与 centralized analytic training 数值一致，并对 partition、non-IID 程度和 client 数量不敏感。

## 2. 算法实现

对于第 `k` 个 client，冻结 backbone 后得到特征矩阵和 one-hot 标签：

```text
X_k in R^(N_k x d)
Y_k in R^(N_k x C)
```

本地 RI/ridge 解析训练：

```text
C_k^r = X_k^T X_k + gamma I
W_k^r = (C_k^r)^(-1) X_k^T Y_k
```

server 端实现了两种聚合：

1. sufficient-statistics sanity check，用 `sum(X_k^T X_k)` 和 `sum(X_k^T Y_k)` 直接恢复 centralized solution。
2. 论文正式版本 AA Law 递推聚合，并在最后执行 RI recovery：

```text
W_agg,K = (C_agg,K^r - K gamma I)^(-1) C_agg,K^r W_agg,K^r
```

矩阵求解实现避免显式求逆，使用 `numpy.linalg.solve` / `numpy.linalg.lstsq`。

## 3. 实验设置

环境：

```text
Python 3.12.13
numpy 2.4.6
torch 2.12.1
torchvision 0.27.1
```

数据与模型：

```text
datasets: CIFAR-10, CIFAR-100
backbone: torchvision ResNet-18 IMAGENET1K_V1
feature dimension: 512
classifier: analytic linear head
gamma: 1 unless otherwise stated
```

特征提取结果：

```text
CIFAR-10: 50000 train, 10000 test
CIFAR-100: 50000 train, 10000 test
```

## 4. Dummy Matrix Verification

在随机 full-rank synthetic data 上验证 AFL 矩阵实现：

```text
AA Law vs centralized relative error: 2.90e-14
sufficient-statistics vs centralized relative error: 1.45e-15
```

这说明 AA Law + RI recovery 的矩阵实现与 centralized analytic solution 在数值误差范围内一致。

## 5. CIFAR-10 结果

Centralized analytic classifier：

```text
train accuracy: 85.748%
test accuracy: 84.450%
```

| Partition | Setting | AFL Test Accuracy | Centralized Test Accuracy | Relative Error |
| --- | ---: | ---: | ---: | ---: |
| IID | 100 clients | 84.45% | 84.45% | 3.18e-10 |
| Dirichlet | alpha=0.1 | 84.45% | 84.45% | 2.44e-10 |
| Dirichlet | alpha=0.05 | 84.45% | 84.45% | 2.61e-10 |
| Sharding | s=4 | 84.45% | 84.45% | 2.68e-10 |
| Sharding | s=2 | 84.45% | 84.45% | 1.89e-10 |

论文报告 CIFAR-10 + ResNet-18 的 AFL accuracy 为 `80.75%`。本复现得到 `84.45%`，绝对值更高；主要原因可能是当前 `torchvision` 版本、ResNet-18 权重和 transforms 与论文官方环境不完全一致。但 AFL 与 centralized analytic training 完全一致的核心现象已复现。

## 6. CIFAR-100 结果

Centralized analytic classifier：

```text
train accuracy: 63.710%
test accuracy: 61.100%
```

| Partition | Setting | AFL Test Accuracy | Centralized Test Accuracy | Relative Error |
| --- | ---: | ---: | ---: | ---: |
| Dirichlet | alpha=0.1 | 61.10% | 61.10% | 3.50e-10 |
| Dirichlet | alpha=0.01 | 61.10% | 61.10% | 2.82e-10 |
| Sharding | s=10 | 61.10% | 61.10% | 2.87e-10 |
| Sharding | s=5 | 61.10% | 61.10% | 2.40e-10 |

论文报告 CIFAR-100 + ResNet-18 的 AFL accuracy 为 `58.56%`。本复现得到 `61.10%`，同样高于论文数值，但 AFL 与 centralized analytic training 的等价性、partition invariance 现象一致。

## 7. RI / Gamma Ablation

在 CIFAR-100、Dirichlet `alpha=0.1` 上测试 RI recovery：

| Clients | Gamma | With RI | Without RI |
| ---: | ---: | ---: | ---: |
| 100 | 0 | 1.10% | 1.10% |
| 100 | 0.1 | 61.10% | 61.12% |
| 100 | 1 | 61.10% | 61.10% |
| 100 | 10 | 61.10% | 60.84% |
| 100 | 100 | 61.10% | 58.54% |
| 500 | 0 | 0.98% | 0.98% |
| 500 | 1 | 61.10% | 60.95% |
| 500 | 100 | 61.10% | 54.62% |
| 1000 | 1 | 61.10% | 60.84% |
| 1000 | 100 | 61.10% | 52.52% |

结论：正的 `gamma` 可以稳定本地求解；RI recovery 可以去除正则项造成的最终模型偏差。`gamma=0` 在多 client 场景下数值无效，因为许多 client 的样本数小于 512 维特征，局部协方差矩阵 rank-deficient。

## 8. Client-Number Invariance

CIFAR-100、Dirichlet `alpha=0.1`、`gamma=1`：

| Clients | AFL Test Accuracy | Centralized Test Accuracy | Relative Error | Client Samples |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 61.10% | 61.10% | 3.50e-10 | 228-957 |
| 500 | 61.10% | 61.10% | 9.96e-10 | 36-224 |
| 1000 | 61.10% | 61.10% | 1.34e-09 | 15-142 |

client 数量从 100 增加到 1000 后，单个 client 的样本数明显减少，但 AFL 最终模型仍保持不变。

## 9. Data-Heterogeneity Invariance

CIFAR-100、100 clients、`gamma=1`：

| Partition | AFL Test Accuracy | Centralized Test Accuracy | Relative Error | Client Samples |
| --- | ---: | ---: | ---: | ---: |
| IID | 61.10% | 61.10% | 3.91e-10 | 500-500 |
| Dirichlet alpha=1 | 61.10% | 61.10% | 4.00e-10 | 404-655 |
| Dirichlet alpha=0.1 | 61.10% | 61.10% | 3.50e-10 | 228-957 |
| Dirichlet alpha=0.01 | 61.10% | 61.10% | 2.82e-10 | 5-1579 |
| Dirichlet alpha=0.005 | 61.10% | 61.10% | 2.78e-10 | 3-1476 |

随着 Dirichlet `alpha` 变小，数据异质性显著增强，但 AFL 输出仍与 centralized analytic training 一致。

## 10. 与原论文的差异

已复现：

1. local ridge analytic training。
2. server AA Law recursive aggregation。
3. RI recovery。
4. CIFAR-10 / CIFAR-100 的 AFL partition invariance。
5. CIFAR-100 的 RI/gamma ablation、client-number invariance、data-heterogeneity invariance。

主要差异：

1. 未严格复现官方 repo 的 exact environment，因此 accuracy 绝对值与论文表格不同。
2. 当前没有复现 Tiny-ImageNet。
3. 当前没有复现 FedAvg、FedProx、MOON、FedDyn 等 baseline。
4. 当前只使用 ResNet-18，没有复现 VGG11 / ViT-B-16 backbone ablation。

## 11. 结论

本复现已经覆盖 AFL 的核心算法 claim：在 frozen pre-trained backbone + analytic linear classifier 场景下，AFL 可以通过单轮解析聚合得到与 centralized analytic training 数值一致的模型。实验显示该结果对 IID/non-IID partition、Dirichlet 异质性程度和 client 数量变化保持不变；RI recovery 也成功消除了 ridge regularization 在聚合结果中的偏差。
