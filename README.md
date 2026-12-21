# 鲁棒 CLIP 推理：多起点反攻防御

**2026 大模型原理与技术课程作业**，方向 **07-Al-Safety**。

- **学号 / 姓名**：BX2516502 何惠婷
- **项目**：鲁棒 CLIP 推理：多起点反攻防御
- **方法快照**：E02（多起点反攻 + 文本锚点 margin 选择）
- **代码仓库**：<https://github.com/Pennyjpge/Robust-CLIP-Inference>
- **课程报告**：[07-Al-Safety 第一版报告](https://github.com/Pennyjpge/LLM-Course/blob/main/LLM-Course-Assignments-2026/07-Al-Safety/submissions/BX2516502-何惠婷-07-Al-Safety-鲁棒CLIP推理.md)

本仓库是 E02 代码的公开整理版本，用于第一版课程作业的复现与展示。研究主题是视觉-语言模型（CLIP）在对抗扰动下的推理鲁棒性。

## 仓库内容

```text
Code/                      E02 实现
  DOC.py                   主评测与反攻代码
  attacks.py               PGD / CW 攻击
  utils.py                 数据集与文本提示工具
  func.py                  CLIP 预处理辅助函数
  models/                  prompter
  replace/                 CLIP 主干与 tokenizer
support/                   类别名称与标签支持文件
configs/E02.yaml           E02 运行配置
results/E02_results.json   E02 主结果（CIFAR-10 / CIFAR-100 / STL-10）
docs/E02_README.md         实验记录（动机、结果、失败现象）
docs/E02_METHOD_zh.md      方法详细说明
```

本仓库**不包含数据集**。代码默认从 `./data` 读取 CIFAR-10、CIFAR-100 和 STL-10，也可以通过 `torchvision` 自动下载。

## 方法概述

DOC 在测试时反攻（Test-Time Counterattack, TTC）的基础上加入正交梯度分量和动量更新，以扩大反攻的搜索空间。E02 继承 DOC 的反攻目标，但不再只生成一条轨迹，而是生成 **K 条独立反攻轨迹**，再用 CLIP 零样本分类器的 **top-1 减 top-2 文本锚点 margin** 选择一个候选：

```text
s_k = top1(logits(x_adv + δ_k)) - top2(logits(x_adv + δ_k))
k*  = argmax_k s_k
```

其中 `x_adv` 是对抗图像，`δ_k` 是第 k 个反攻候选。整个过程不使用测试标签。

## 实验结果

设置：CLIP ViT-B/32（冻结），PGD-10，ε = 4/255，步长 1/255，K = 4，margin 选择，seed 1，batch size 256。

| 数据集 | clean 原始 | clean E00 (DOC) | clean E02 | robust 原始 | robust E00 | robust E02 |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 85.10 | 81.16 | 81.77 | 0.00 | 37.76 | **45.86** |
| CIFAR-100 | 57.15 | 56.02 | 56.59 | 0.00 | 15.45 | **20.10** |
| STL-10 | 96.41 | 95.89 | 95.90 | 0.03 | 69.04 | **79.00** |
| 三集平均 | 79.55 | 77.69 | **78.09** | 0.01 | 40.75 | **48.32** |

- 相对 E00，三数据集平均 robust 提升 **+7.57** 个点；
- 三数据集平均 clean 提升 **+0.40** 个点；
- 按 `ASR = 100 - robust` 计算，平均攻击成功率从 **59.25%** 降到 **51.68%**；
- 反攻计算量约为 DOC 的 **4 倍**。

当前结果来自 seed 1，三 seed 验证尚未完成。

## 环境安装

测试环境为 Python 3.11、PyTorch 2.7.0+cu126、torchvision 0.22.0，显卡为 NVIDIA RTX 3080（10 GB）。

```bash
python -m pip install -r requirements.txt
```

把数据集放在 `./data` 下，例如：

```text
data/
  cifar-10-batches-py/
  cifar-100-python/
  stl10_binary/
```

`torchvision` 也可以在第一次运行时自动下载数据集。CLIP 的 `ViT-B/32` 权重由官方 CLIP 加载器读取，可能需要联网下载。

## 运行

请在仓库根目录运行，这样 `./data`、`./support` 和 `./cache` 的相对路径才正确：

```bash
python Code/DOC.py \
  --batch_size 256 \
  --num_workers 0 \
  --seed 1 \
  --datasets cifar10 cifar100 STL10 \
  --test_attack_type pgd \
  --test_eps 4 \
  --test_numsteps 10 \
  --test_stepsize 1 \
  --DOC_eps 4 \
  --DOC_numsteps 4 \
  --DOC_stepsize 3.0 \
  --beta 2 \
  --learnable_tau 0.155 \
  --temperature 75.0 \
  --multi_start 4 \
  --select_mode margin \
  --adaptive_lambda \
  --outdir outputs/E02
```

在 10 GB 显卡上，如果 batch 256 出现显存换页或 OOM，请改用 `--batch_size 128`。上面的结果表记录的是 E02 原始 batch 256 的运行结果。

## 复现实验

精确运行配置在 [`configs/E02.yaml`](configs/E02.yaml)，机器可读结果在 [`results/E02_results.json`](results/E02_results.json)。实验记录在 [`docs/E02_README.md`](docs/E02_README.md)，更详细的方法说明在 [`docs/E02_METHOD_zh.md`](docs/E02_METHOD_zh.md)。

## 已知局限

1. 目前只报告 seed 1，尚未完成三 seed 验证；
2. 主评测只使用标准 PGD-10，尚未包含 EOT-PGD、BPDA-EOT 等自适应攻击；
3. K=4 的反攻成本约为 DOC 的 4 倍；
4. 文本锚点 margin 只是正确性的代理指标，可能被自适应攻击针对；
5. 本仓库研究的是 **CLIP 对抗鲁棒性**，不是文本 LLM 越狱；它是 07-Al-Safety 攻击/防御框架下的多模态安全扩展。

## 致谢与来源

代码基于以下开源项目整理：

- **DOC**：*Diversifying Counterattacks: Orthogonal Exploration for Robust CLIP Inference*（AAAI 2026），<https://github.com/bookman233/DOC>
- **TTC**：*CLIP is Strong Enough to Fight Back: Test-time Counterattacks towards Zero-shot Adversarial Robustness of CLIP*（CVPR 2025），<https://github.com/Sxing2/CLIP-Test-time-Counterattacks>

原项目的许可证和引用方式请以对应仓库为准。本仓库是课程项目快照，不是 DOC 或 TTC 的官方发布版本。

## 安全与负责任使用

本代码用于评估和改进视觉-语言模型的鲁棒性。请不要用它攻击你无权测试的系统。本研究使用公开数据集，不生成有害文本。
