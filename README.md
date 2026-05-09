# MHW Expert Model — Demo

> Full CPT → Merge → SFT → Inference pipeline for a 7B domain-adapted language model, training and serving on a single consumer GPU (RTX 4060 Laptop, 8 GB VRAM). End-to-end runtime: ~3 hours.

> 在单张消费级 GPU(RTX 4060 Laptop,8 GB 显存)上完成 7B 领域模型的 CPT → Merge → SFT → 推理评测全流程,端到端约 3 小时。

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Base Model](https://img.shields.io/badge/Base-Qwen2.5--7B--Instruct-purple)
![Method](https://img.shields.io/badge/Method-QLoRA%20%7C%20LoRA%20Merge%20%7C%20SFT-orange)
![Framework](https://img.shields.io/badge/Framework-unsloth%20%7C%20transformers%20%7C%20peft-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## Highlights / 亮点

- **End-to-end pipeline on 8 GB consumer GPU** — From raw domain corpus to deployable LoRA adapter, no cloud, no A100.
  在 8 GB 消费级 GPU 上跑通从原始语料到可部署 LoRA adapter 的完整链路,无云端,无 A100。

- **Two-stage domain adaptation** — Continued Pre-Training (CPT) on domain corpus → fp16 base merge → Supervised Fine-Tuning (SFT) on instruction data, each stage with measured loss curves.
  两阶段领域适配:CPT 注入领域知识 → fp16 基座合并 → SFT 对齐指令格式,每阶段都有 loss 曲线。

- **15.8 tok/s sustained inference** — 4-bit + LoRA serving on the same 8 GB card, peak VRAM 5.85 GB during generation.
  推理稳态 15.8 tok/s,峰值显存 5.85 GB,留足余量做并行服务。

- **Engineering-grade artifacts** — Each script is self-contained with status checkpointing, fault tolerance, and post-stage validation.
  每个脚本独立可运行,带状态点、产物校验、异常持久化,工程级而非 notebook 级。

- **Cross-library compatibility battle-tested** — Diagnosed and resolved 3 distinct cross-library issues across `transformers v5.5` / `unsloth 2026.5` / `peft × accelerate` (see `docs/ENGINEERING_NOTES.md`).
  跨库兼容性实战经验:诊断并解决 3 类 transformers/unsloth/peft×accelerate 兼容问题(详见 `docs/ENGINEERING_NOTES.md`)。

---

## Pipeline / 管线

```
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  Stage 1 — CPT   │ →  │ Stage 2 — Merge  │ →  │  Stage 3 — SFT   │ →  │ Stage 4 — Perf   │
│                  │    │                  │    │                  │    │                  │
│  4-bit base      │    │  fp16 + LoRA     │    │  4-bit merged    │    │  4-bit + SFT     │
│  + LoRA r=32     │    │  → fp16 merged   │    │  + LoRA r=32     │    │    LoRA          │
│                  │    │                  │    │                  │    │                  │
│  76 steps        │    │  CPU offload     │    │  1014 steps      │    │  8 sanity QA     │
│  ~50 min         │    │  ~11 min         │    │  ~115 min        │    │  ~2 min          │
│                  │    │                  │    │                  │    │                  │
│  ppl 1.77        │    │  14.20 GB fp16   │    │  eval_loss 0.28  │    │  15.8 tok/s      │
└──────────────────┘    └──────────────────┘    └──────────────────┘    └──────────────────┘
```

---

## Performance / 性能数据

| Stage | Time | Peak VRAM | Result |
|-------|------|-----------|--------|
| CPT  | 50.3 min | 7.29 GB | train_loss 0.80 / eval_loss 0.57 / **ppl 1.77** |
| Merge | 11 min | (CPU + swap) | **14.20 GB fp16** model, validated config |
| SFT  | 114.5 min | 7.29 GB | train_loss 0.41 / **eval_loss 0.28** |
| Inference | 1.8 min | **5.85 GB** | **15.8 tok/s**, 165 ms first-token (warm) |
| **Total** | **~3 hours** | | Domain-adapted 7B LM, single 4060 Laptop |

---

## Sample Outputs / 输出样例

See [`examples/sample_outputs.md`](examples/sample_outputs.md) for representative model generations.
完整样例见 [`examples/sample_outputs.md`](examples/sample_outputs.md)。

---

## Tech Stack / 技术栈

| Layer | Component |
|-------|-----------|
| Base model | Qwen2.5-7B-Instruct |
| Adaptation | LoRA r=32 α=64, 7 target modules (`q,k,v,o,gate,up,down`) |
| Training framework | unsloth 2026.5.2 (4-bit QLoRA) |
| Merge framework | HF transformers + peft `merge_and_unload` |
| Optimizer | paged_adamw_8bit, bf16 mixed precision |
| Memory tricks | gradient_checkpointing, CPU offload via `low_cpu_mem_usage`, `safe_serialization` sharding |
| Inference | unsloth 4-bit + peft adapter, greedy decoding |

---

## Hardware / 硬件

| Item | Spec |
|------|------|
| GPU | NVIDIA RTX 4060 Laptop, **8 GB VRAM** |
| RAM | 16 GB DDR5 |
| Storage | NVMe SSD (≥ 30 GB free recommended) |
| OS | Windows 11, Python 3.12, CUDA 12.4, PyTorch 2.6.0 |

---

## Project Structure / 项目结构

```
mhw-expert-model-demo/
├── README.md                  # This file
├── LICENSE                    # MIT
├── scripts/                   # Training pipeline (5 self-contained Python scripts)
│   ├── inspect_data.py        # Data exploration and weighting strategy
│   ├── train_cpt.py           # Stage 1 — Continued pre-training
│   ├── merge_cpt.py           # Stage 2 — LoRA merge to fp16 base
│   ├── train_sft.py           # Stage 3 — Supervised fine-tuning
│   └── inference_perf.py      # Stage 4 — Sanity QA + perf metrics
├── docs/
│   ├── PIPELINE.md            # Detailed stage-by-stage design
│   └── ENGINEERING_NOTES.md   # Bug stories and cross-library resolutions
├── examples/
│   └── sample_outputs.md      # Curated model generations
└── results/
    ├── training_log_cpt.md    # CPT hyperparameters + final metrics
    └── training_log_sft.md    # SFT hyperparameters + final metrics
```

---

## Getting Started / 上手

This repository contains training infrastructure code. **Model weights and training data are not distributed.** To reproduce, you will need:

本仓库提供训练基础设施代码,**不分发模型权重和训练语料**。复现需要:

1. **Base model** — Qwen2.5-7B-Instruct from HuggingFace
2. **Domain corpus** — domain-specific raw text (CPT) + instruction-style QA pairs (SFT)
3. **Environment** — `pip install unsloth transformers peft accelerate trl bitsandbytes`
4. **Hardware** — ≥ 8 GB CUDA-capable GPU, ≥ 16 GB system RAM

Edit `WORK_DIR` at the top of each script to point to your local paths, then run sequentially:

修改每个脚本顶部的 `WORK_DIR` 指向本地路径,顺序执行:

```bash
python scripts/inspect_data.py    # Explore corpus, decide weighting
python scripts/train_cpt.py       # ~50 min on RTX 4060
python scripts/merge_cpt.py       # ~11 min, CPU-bound
python scripts/train_sft.py       # ~115 min on RTX 4060
python scripts/inference_perf.py  # ~2 min, sanity check
```

Each script writes a `STATUS.json` checkpoint so you can resume after a crash.

---

## Engineering Notes / 工程笔记

Three notable cross-library issues encountered and resolved during the build:

1. **`transformers v5.5` breaking change** — `Trainer(tokenizer=...)` removed in favor of `processing_class=...`
2. **`unsloth.save_pretrained_merged("merged_16bit")` silently broken** — Saved 4-bit + LoRA wrapper instead of fp16; bypassed via HF + peft path
3. **`peft × accelerate` `device_map="auto"` incompatibility** — `TypeError: unhashable type: 'set'` from `get_balanced_memory`; resolved by CPU-only fp16 load

Full diagnosis and fixes in [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md).
完整诊断与修复见 [`docs/ENGINEERING_NOTES.md`](docs/ENGINEERING_NOTES.md)。

---

## License / 许可

MIT — see [`LICENSE`](LICENSE).

Monster Hunter: World is a trademark of CAPCOM. This repository contains
training infrastructure code only; no game data or model weights are
distributed.

《怪物猎人:世界》商标归 CAPCOM 所有。本仓库仅包含训练基础设施代码,不分发游戏数据或模型权重。
