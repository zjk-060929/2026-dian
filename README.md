# 2026 算法方向春招试题项目实现

本仓库已经整理到可直接提交状态，包含：

1. 三个必做模块的完整源码与可运行脚本
2. 真实实验结果与可视化产物
3. `smoke` 预实验与真实主实验两套结果
4. 完整实验报告 `Markdown + PDF`
5. 实验报告模板
6. 单元测试
7. 可选增强项：`GDN vs ViT` 基准脚本

## 1. 题目完成情况

### 1.1 MLP 与 Iris 三分类

- 使用 `nn.Module` 实现了一隐藏层 `IrisMLP`
- 手写实现了 `Softmax`
- 手写实现了基于概率值的交叉熵
- 完成了训练循环、测试划分、准确率评估和曲线保存

对应文件：

- `src/spring2026_algorithms/mlp/model.py`
- `src/spring2026_algorithms/mlp/pipeline.py`
- `scripts/run_iris.py`
- `configs/iris.yaml`

### 1.2 Standard MHA / KV Cache / GQA

- 实现了标准 `StandardMHA`
- 实现了 `past_key_values` 缓存逻辑
- 完成了长度 `10 -> 15` 的 KV Cache 递增验证
- 实现了统一版 `GroupedQueryAttention`
- 通过 `num_kv_heads` 同时支持 `MHA / GQA / MQA`

对应文件：

- `src/spring2026_algorithms/attention/standard.py`
- `src/spring2026_algorithms/attention/gqa.py`
- `src/spring2026_algorithms/attention/demo.py`
- `scripts/demo_attention.py`
- `configs/attention.yaml`

### 1.3 Gated DeltaNet 与 Fashion-MNIST

- 实现了基础版 `GatedDeltaNet` 递归核心算子
- 实现了视觉序列化输入 `PatchEmbedding`
- 实现了 `GDN Block + LayerNorm + MLP` 分类主干
- 完成了 Fashion-MNIST 训练、评估、曲线可视化
- 完成了位置编码消融实验
- 完成了递归等效性验证

对应文件：

- `src/spring2026_algorithms/gdn/layers.py`
- `src/spring2026_algorithms/gdn/model.py`
- `src/spring2026_algorithms/gdn/data.py`
- `src/spring2026_algorithms/gdn/engine.py`
- `scripts/train_fashion_gdn.py`
- `scripts/eval_fashion_gdn.py`
- `scripts/check_gdn_equivalence.py`
- `configs/gdn_fashion_main.yaml`
- `configs/gdn_fashion_no_pos.yaml`
- `configs/gdn_fashion_smoke.yaml`

### 1.4 可选增强

- 增加了 `ViT` 基线模型
- 增加了 `GDN vs ViT` 基准脚本
- 支持在有 GPU 时统计 `Peak VRAM`
- 在无 GPU 时回退为 CPU 推理延迟 benchmark

对应文件：

- `src/spring2026_algorithms/baselines/vit.py`
- `scripts/benchmark_gdn_vs_vit.py`

## 2. 当前目录中的关键交付物

建议你提交时重点保留这些文件：

- [README.md](E:/Kechuang/Dian/README.md)
- [实验报告.md](E:/Kechuang/Dian/实验报告.md)
- [实验报告.pdf](E:/Kechuang/Dian/实验报告.pdf)
- [实验报告模板.md](E:/Kechuang/Dian/实验报告模板.md)
- [提交清单.md](E:/Kechuang/Dian/提交清单.md)
- [pyproject.toml](E:/Kechuang/Dian/pyproject.toml)
- [requirements.txt](E:/Kechuang/Dian/requirements.txt)
- [src](E:/Kechuang/Dian/src)
- [scripts](E:/Kechuang/Dian/scripts)
- [configs](E:/Kechuang/Dian/configs)
- [tests](E:/Kechuang/Dian/tests)
- [artifacts](E:/Kechuang/Dian/artifacts)

## 3. 环境要求

- Python `>= 3.13`
- Windows PowerShell 已验证
- CPU 可运行全部代码
- GPU 不是必须

依赖：

- `torch`
- `torchvision`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `pyyaml`
- `reportlab`
- `tqdm`

安装命令：

```powershell
python -m pip install -r requirements.txt
```

运行前建议：

```powershell
$env:PYTHONPATH = "$PWD\\src"
```

## 4. 复现实验

### 4.1 运行测试

```powershell
$env:PYTHONPATH = "$PWD\\src"
python -m unittest discover -s tests -v
```

### 4.2 运行 Iris 实验

```powershell
$env:PYTHONPATH = "$PWD\\src"
python scripts\\run_iris.py
```

输出：

- `artifacts/iris_mlp/iris_mlp.pt`
- `artifacts/iris_mlp/results.json`
- `artifacts/iris_mlp/training_curves.png`

### 4.3 运行 Attention 演示

```powershell
$env:PYTHONPATH = "$PWD\\src"
python scripts\\demo_attention.py
```

输出：

- `artifacts/attention/attention_demo.json`

### 4.4 运行 GDN 主实验

如果 fresh clone 后本地还没有 `Fashion-MNIST` 原始文件，先执行：

```powershell
$env:PYTHONPATH = "$PWD\\src"
python scripts\\fetch_fashion_mnist_mirror.py
```

然后再运行主实验：

```powershell
$env:PYTHONPATH = "$PWD\\src"
python scripts\\train_fashion_gdn.py
```

默认脚本使用：

- `configs/gdn_fashion_main.yaml`

输出：

- `artifacts/fashion_gdn_real_main/best_gdn.pt`
- `artifacts/fashion_gdn_real_main/results.json`
- `artifacts/fashion_gdn_real_main/training_curves.png`

### 4.5 运行 GDN 评估

```powershell
$env:PYTHONPATH = "$PWD\\src"
python scripts\\eval_fashion_gdn.py
```

### 4.6 运行 GDN 无位置编码对照实验

```powershell
$env:PYTHONPATH = "$PWD\\src"
python scripts\\train_fashion_gdn.py --config configs\\gdn_fashion_no_pos.yaml
```

### 4.7 运行 GDN 等效性验证

```powershell
$env:PYTHONPATH = "$PWD\\src"
python scripts\\check_gdn_equivalence.py
```

输出：

- `artifacts/gdn_equivalence/equivalence.json`

### 4.8 运行 GDN smoke 预实验

```powershell
$env:PYTHONPATH = "$PWD\\src"
python scripts\\train_fashion_gdn.py --config configs\\gdn_fashion_smoke.yaml
```

输出：

- `artifacts/fashion_gdn_smoke/best_gdn.pt`
- `artifacts/fashion_gdn_smoke/results.json`
- `artifacts/fashion_gdn_smoke/training_curves.png`

### 4.9 运行 GDN vs ViT 基准

```powershell
$env:PYTHONPATH = "$PWD\\src"
python scripts\\benchmark_gdn_vs_vit.py
```

输出：

- `artifacts/gdn_vs_vit_benchmark/benchmark.json`

## 5. 配置文件说明

### `configs/iris.yaml`

Iris 主实验配置。

### `configs/attention.yaml`

Attention / KV Cache / GQA 演示配置。

### `configs/gdn_fashion_main.yaml`

实验报告中使用的真实 Fashion-MNIST 主实验配置：

- `batch_size: 256`
- `epochs: 10`
- `hidden_dim: 32`
- `num_blocks: 2`
- `patch_size: 7`
- `use_positional_embedding: true`

### `configs/gdn_fashion_no_pos.yaml`

用于位置编码消融对照实验。

### `configs/gdn_fashion_smoke.yaml`

用于 `smoke` 预实验和离线烟雾测试，特点是：

- 训练集 / 验证集 / 测试集只取很小子集
- 限制训练/验证/测试 batch 数
- 下载失败时会回退到 `FakeData`
- 用来快速验证代码链路和可视化是否正常

## 6. 数据准备

主实验配置默认假设 `data/FashionMNIST/raw/` 下已经存在四个原始文件。  
如果本地没有数据，推荐直接运行：

```powershell
$env:PYTHONPATH = "$PWD\\src"
python scripts\\fetch_fashion_mnist_mirror.py
```

该脚本会从稳定镜像下载并自动解压：

- `train-images-idx3-ubyte.gz`
- `train-labels-idx1-ubyte.gz`
- `t10k-images-idx3-ubyte.gz`
- `t10k-labels-idx1-ubyte.gz`

下载完成后即可直接运行 `GDN` 主实验。

## 7. 本地已验证结果

### 7.1 单元测试

已通过 `9/9` 个测试，覆盖：

- 手写 Softmax 输出合法性
- MHA 输出 shape
- KV Cache 长度增长
- GQA/MQA/MHA 统一接口 shape
- GDN 递归输出 shape
- GDN 全序列前向与逐步递归等效
- FashionGDNClassifier 输出 shape
- ViT baseline 输出 shape

### 7.2 Iris

本地结果：

- 最终测试准确率：`93.33%`
- 最佳测试准确率：`100.00%`
- 最佳 epoch：`17`

文件：

- `artifacts/iris_mlp/results.json`

### 7.3 Attention

本地验证结果：

- `StandardMHA` 输入输出形状一致：`(2, 8, 32) -> (2, 8, 32)`
- KV Cache 长度从 `10` 增长到 `15`
- `MHA / GQA / MQA` 三种结构均验证通过

文件：

- `artifacts/attention/attention_demo.json`

### 7.4 GDN smoke 预实验

`smoke` 预实验不是正式结论，而是实验三开始前的快速预验证。它使用真实 Fashion-MNIST 的小规模切片，若数据不可用则回退到 `FakeData`，主要用于确认：

- 模型前向/反向是否正常
- loss 和 acc 是否朝合理方向变化
- 训练曲线是否正常生成

当前 `smoke` 结果：

- epoch 数：`5`
- 最佳验证准确率：`21.88%`
- 测试准确率：`12.50%`

文件：

- `artifacts/fashion_gdn_smoke/results.json`
- `artifacts/fashion_gdn_smoke/training_curves.png`

### 7.5 GDN 主实验

真实 Fashion-MNIST 主实验结果：

- 训练轮数：`10`
- 最佳验证准确率：`85.83%`
- 测试准确率：`85.26%`
- 测试损失：`0.4032`

文件：

- `artifacts/fashion_gdn_real_main/results.json`
- `artifacts/fashion_gdn_real_main/training_curves.png`

### 7.6 GDN 位置编码消融

对照结果：

- 开启位置编码：测试准确率 `85.26%`
- 关闭位置编码：测试准确率 `84.08%`
- 提升：`+1.18` 个百分点

文件：

- `artifacts/fashion_gdn_real_no_pos/results.json`

### 7.7 GDN 等效性验证

结果：

- `max_output_diff = 0.0`
- `max_state_diff = 0.0`

文件：

- `artifacts/gdn_equivalence/equivalence.json`

### 7.8 GDN vs ViT 基准

当前机器无 GPU，因此脚本输出的是 CPU 推理延迟；如果在 CUDA 环境运行，同一脚本会自动统计 `Peak VRAM`。

当前一次 CPU 基准结果如下：

| Patch Size | Seq Len | GDN Params | ViT Params | GDN Latency (ms) | ViT Latency (ms) |
| --- | --- | --- | --- | --- | --- |
| 14 | 4 | 24046 | 23914 | 1.5893 | 0.6887 |
| 7 | 16 | 19726 | 19594 | 4.0876 | 1.0367 |
| 4 | 49 | 19726 | 19594 | 11.2339 | 1.1889 |
| 2 | 196 | 24046 | 23914 | 35.9922 | 0.7325 |
| 1 | 784 | 42766 | 42634 | 139.6288 | 1.7697 |

说明：

- 当前 GDN 是基础递归实现，使用 Python 循环逐步扫描序列
- 当前 ViT 基线调用的是 PyTorch 优化后的 Transformer 内核
- 因此在 CPU 上，理论复杂度优势还没有转化为实际速度优势
- 这正说明题目 3-3 中“并行加速 / chunkwise”优化的重要性

文件：

- `artifacts/gdn_vs_vit_benchmark/benchmark.json`

## 8. 报告与提交材料

你现在可以直接提交以下两份核心文档：

- [实验报告.pdf](E:/Kechuang/Dian/实验报告.pdf)
- [实验报告.md](E:/Kechuang/Dian/实验报告.md)

如果还要修改 PDF，可重新执行：

```powershell
$env:PYTHONPATH = "$PWD\\src"
python scripts\\export_experiment_report_pdf.py
```

## 9. 参考资料

- 题目指定论文：Gated Delta Networks: Improving Mamba2 with Delta Rule
- arXiv: `2412.06464`
- 链接：[https://arxiv.org/abs/2412.06464](https://arxiv.org/abs/2412.06464)
