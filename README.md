# Robust CLIP Inference: Multi-Start Counterattack

Course assignment repository for **2026 大模型原理与技术**, direction **07-Al-Safety**.

- **Student**: BX2516502 何惠婷
- **Project**: 鲁棒 CLIP 推理：多起点反攻防御
- **Method snapshot**: E02 (multi-start counterattack + text-anchor margin selection)
- **Repository**: <https://github.com/Pennyjpge/Robust-CLIP-Inference>
- **Report**: submitted in the course repository under `LLM-Course-Assignments-2026/07-Al-Safety/submissions/`

This repository is a clean, public snapshot of the E02 code used in the first version of the assignment. It is intended for research and education on the adversarial robustness of vision-language models.

## What this repository contains

```text
Code/                  E02 implementation
  DOC.py               main evaluation and counterattack code
  attacks.py           PGD / CW attacks
  utils.py             dataset and prompt utilities
  func.py              CLIP preprocessing helpers
  models/              prompters
  replace/             CLIP backbone and tokenizer
support/               class-name and label support files
configs/E02.yaml       E02 run configuration
results/E02_results.json  E02 main result (CIFAR-10 / CIFAR-100 / STL-10)
docs/E02_README.md     experiment notes (motivation, results, failure modes)
docs/E02_METHOD_zh.md  detailed method description in Chinese
```

Datasets are **not** included. The code expects `./data` to contain CIFAR-10, CIFAR-100 and STL-10, or to download them through `torchvision`.

## Method in one paragraph

DOC improves test-time counterattack (TTC) by adding an orthogonal gradient component and a momentum update to the counterattack PGD. E02 keeps DOC's counterattack objective but generates **K independent counterattack trajectories** and selects one candidate using the **top-1 minus top-2 text-anchor margin** of CLIP's zero-shot classifier. No test labels are used.

The selection score is

```text
s_k = top1(logits(x_adv + δ_k)) - top2(logits(x_adv + δ_k))
k*  = argmax_k s_k
```

where `x_adv` is the adversarial image and `δ_k` is the k-th counterattack candidate.

## Results

Settings: CLIP ViT-B/32 (frozen), PGD-10, ε = 4/255, step size = 1/255, K = 4, margin selection, seed 1, batch size 256.

| Dataset | clean original | clean E00 (DOC) | clean E02 | robust original | robust E00 | robust E02 |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 85.10 | 81.16 | 81.77 | 0.00 | 37.76 | **45.86** |
| CIFAR-100 | 57.15 | 56.02 | 56.59 | 0.00 | 15.45 | **20.10** |
| STL-10 | 96.41 | 95.89 | 95.90 | 0.03 | 69.04 | **79.00** |
| Average | 79.55 | 77.69 | **78.09** | 0.01 | 40.75 | **48.32** |

- Average robust gain over E00: **+7.57** points.
- Average clean gain over E00: **+0.40** points.
- Attack success rate `ASR = 100 - robust`: average **59.25% → 51.68%** from E00 to E02.
- Cost: counterattack computation is about **4× DOC**.

The result is from one seed (seed 1). Three-seed verification is future work.

## Setup

Tested with Python 3.11, PyTorch 2.7.0+cu126, torchvision 0.22.0, and an NVIDIA RTX 3080 (10 GB).

```bash
python -m pip install -r requirements.txt
```

Then place the datasets under `./data`, for example:

```text
data/
  cifar-10-batches-py/
  cifar-100-python/
  stl10_binary/
```

`torchvision` can also download them on first use. The CLIP `ViT-B/32` weights are loaded by the official CLIP loader and may be downloaded automatically.

## Run

Run from the repository root so `./data`, `./support` and `./cache` resolve correctly:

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

On a 10 GB GPU, if batch 256 triggers memory paging or OOM, use `--batch_size 128`. The result table above records the original E02 run with batch 256.

## Reproducing the reported result

The exact E02 run configuration is in [`configs/E02.yaml`](configs/E02.yaml), and the machine-readable result is in [`results/E02_results.json`](results/E02_results.json). The experiment notes are in [`docs/E02_README.md`](docs/E02_README.md); a longer Chinese method note is in [`docs/E02_METHOD_zh.md`](docs/E02_METHOD_zh.md).

## Known limitations

1. Only seed 1 is reported; three-seed validation is not complete.
2. The main evaluation uses standard PGD-10; adaptive attacks such as EOT-PGD and BPDA-EOT are not included in this version.
3. K=4 counterattack costs about 4× DOC.
4. The text-anchor margin is a proxy for correctness; it may be vulnerable to adaptive attackers.
5. This repository studies **CLIP adversarial robustness**, not text-LLM jailbreak. It is a multimodal-safety extension of the 07-Al-Safety attack/defense framework.

## Attribution

The code builds on the open-source implementations of:

- **DOC**: *Diversifying Counterattacks: Orthogonal Exploration for Robust CLIP Inference* (AAAI 2026), <https://github.com/bookman233/DOC>
- **TTC**: *CLIP is Strong Enough to Fight Back: Test-time Counterattacks towards Zero-shot Adversarial Robustness of CLIP* (CVPR 2025), <https://github.com/Sxing2/CLIP-Test-time-Counterattacks>

Please refer to the original repositories for their licenses and citation information. This repository is a course-project snapshot and is not an official release of either project.

## Safety and responsible use

This code is for evaluating and improving the robustness of vision-language models. Do not use it to attack systems you do not own or have permission to test. The study uses public datasets and does not generate harmful text.
