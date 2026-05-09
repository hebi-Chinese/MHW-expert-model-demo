# -*- coding: utf-8 -*-
"""
MHW CPT 训练 — Stage 1
- 基座: Qwen2.5-7B-Instruct (4-bit QLoRA)
- 数据: pretrain_data/mhw_zh_full_pretrain.txt (1.88MB / 720K tokens)
- 加权: 招式列表 1.8x / 素材掉落 0.4x / 其余 1.0x
- 输出: 06_训练好的模型/mhw_expert/cpt/ (LoRA adapter)
- 决策记录见脚本头注释
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

# ---------- 配置 ----------
WORK_DIR = Path(r"D:\AI训练师")
BASE_MODEL = WORK_DIR / "02_基础模型" / "Qwen2.5-7B-Instruct"
PRETRAIN_FILE = WORK_DIR / "pretrain_data" / "mhw_zh_full_pretrain.txt"
OUT_DIR = WORK_DIR / "06_训练好的模型" / "mhw_expert"
ADAPTER_DIR = OUT_DIR / "cpt"
LOG_PATH = OUT_DIR / "training_log_cpt.md"
STATUS_PATH = OUT_DIR / "STATUS.json"
CACHE_DIR = WORK_DIR / "training_data" / "cache"

# 超参 (Claude 决策, 理由在 training_log_cpt.md 写出)
SEQ_LEN = 2048
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LR = 5e-5
EPOCHS = 2
WARMUP_RATIO = 0.03
MICRO_BATCH = 1
GRAD_ACCUM = 8
HOLDOUT_RATIO = 0.12
SEED = 42

# 加权策略
WEIGHT_RULES = [
    ("招式列表", 1.8),
    ("素材掉落", 0.4),
]
DEFAULT_WEIGHT = 1.0

OUT_DIR.mkdir(parents=True, exist_ok=True)
ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def write_status(stage: str, **extra) -> None:
    payload = {
        "stage": stage,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **extra,
    }
    STATUS_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def classify_paragraph(p: str) -> float:
    """根据段落内容判断加权倍数。"""
    for keyword, weight in WEIGHT_RULES:
        if keyword in p:
            return weight
    return DEFAULT_WEIGHT


def build_weighted_paragraphs(text: str) -> tuple[list[str], dict]:
    """
    切段 + 加权。
    - 1.8x: 100% 第一份 + 80% 第二份 (期望 1.8 份)
    - 0.4x: 40% 概率保留
    - 1.0x: 100% 一份
    """
    rng = random.Random(SEED)
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    weighted: list[str] = []
    counts = {"1.8x": 0, "1.0x": 0, "0.4x_keep": 0, "0.4x_drop": 0}

    for p in paras:
        w = classify_paragraph(p)
        if w == 1.8:
            weighted.append(p)
            if rng.random() < 0.8:
                weighted.append(p)
            counts["1.8x"] += 1
        elif w == 0.4:
            if rng.random() < 0.4:
                weighted.append(p)
                counts["0.4x_keep"] += 1
            else:
                counts["0.4x_drop"] += 1
        else:
            weighted.append(p)
            counts["1.0x"] += 1

    rng.shuffle(weighted)
    stats = {
        "raw_paragraphs": len(paras),
        "after_weighting": len(weighted),
        "category_counts": counts,
    }
    return weighted, stats


def tokenize_and_pack(paras: list[str], tokenizer, seq_len: int) -> list[list[int]]:
    """所有段落拼接,token 化,切成 seq_len 块,丢弃尾部不足块。"""
    text = "\n\n".join(paras)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    eos_id = tokenizer.eos_token_id
    if eos_id is not None:
        ids.append(eos_id)
    blocks = []
    for i in range(0, len(ids), seq_len):
        blk = ids[i : i + seq_len]
        if len(blk) == seq_len:
            blocks.append(blk)
    return blocks


def main() -> int:
    t_start = datetime.now(timezone.utc)
    write_status("cpt_starting", base=str(BASE_MODEL))

    # --- 1. 加载基座 ---
    from unsloth import FastLanguageModel

    print(f"[CPT] loading base 4-bit: {BASE_MODEL}", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(BASE_MODEL),
        max_seq_length=SEQ_LEN,
        dtype=None,
        load_in_4bit=True,
    )

    # --- 2. 套 LoRA ---
    print(f"[CPT] attaching LoRA r={LORA_R} alpha={LORA_ALPHA}", flush=True)
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        target_modules=LORA_TARGETS,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
        max_seq_length=SEQ_LEN,
    )

    # --- 3. 数据 ---
    print(f"[CPT] reading pretrain {PRETRAIN_FILE}", flush=True)
    raw_text = PRETRAIN_FILE.read_text(encoding="utf-8")
    weighted, weight_stats = build_weighted_paragraphs(raw_text)
    print(f"[CPT] weight stats: {weight_stats}", flush=True)

    holdout = max(1, int(len(weighted) * HOLDOUT_RATIO))
    train_paras = weighted[:-holdout]
    eval_paras = weighted[-holdout:]

    print(f"[CPT] tokenize+pack (seq_len={SEQ_LEN})", flush=True)
    train_blocks = tokenize_and_pack(train_paras, tokenizer, SEQ_LEN)
    eval_blocks = tokenize_and_pack(eval_paras, tokenizer, SEQ_LEN)
    print(f"[CPT] train_blocks={len(train_blocks)} eval_blocks={len(eval_blocks)}", flush=True)

    if len(train_blocks) == 0:
        print("[CPT] FATAL: no training blocks", flush=True)
        write_status("cpt_failed", reason="no_training_blocks")
        return 2
    if len(eval_blocks) == 0:
        # 至少留一块给 eval, 避免 trainer 报错
        eval_blocks = train_blocks[-1:]
        train_blocks = train_blocks[:-1]

    from datasets import Dataset

    def to_ds(blocks):
        return Dataset.from_list(
            [{"input_ids": b, "attention_mask": [1] * len(b), "labels": b} for b in blocks]
        )

    train_ds = to_ds(train_blocks)
    eval_ds = to_ds(eval_blocks)

    # --- 4. Trainer ---
    from transformers import (
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    total_steps = (len(train_ds) * EPOCHS) // (MICRO_BATCH * GRAD_ACCUM)
    print(f"[CPT] estimated total_steps={total_steps}", flush=True)

    args = TrainingArguments(
        output_dir=str(CACHE_DIR / "cpt_runtime"),
        per_device_train_batch_size=MICRO_BATCH,
        per_device_eval_batch_size=MICRO_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_ratio=WARMUP_RATIO,
        bf16=True,
        fp16=False,
        optim="paged_adamw_8bit",
        logging_steps=5,
        save_strategy="steps",
        save_steps=max(50, total_steps // 4) if total_steps > 0 else 50,
        save_total_limit=2,
        eval_strategy="steps",
        eval_steps=max(50, total_steps // 4) if total_steps > 0 else 50,
        report_to="none",
        seed=SEED,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        gradient_checkpointing=False,  # unsloth 已自管,关掉避免冲突
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        processing_class=tokenizer,
    )

    write_status("cpt_training", train_blocks=len(train_blocks), eval_blocks=len(eval_blocks))

    print("[CPT] starting trainer.train()", flush=True)
    train_result = trainer.train()

    # --- 5. Eval (perplexity) ---
    print("[CPT] running final eval", flush=True)
    eval_result = trainer.evaluate()
    eval_loss = float(eval_result.get("eval_loss", float("nan")))
    perplexity = math.exp(eval_loss) if not math.isnan(eval_loss) else float("nan")

    # --- 6. Save adapter ---
    print(f"[CPT] saving adapter to {ADAPTER_DIR}", flush=True)
    model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))

    # --- 7. Log ---
    t_end = datetime.now(timezone.utc)
    duration_min = (t_end - t_start).total_seconds() / 60.0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    log = f"""# CPT 训练日志

- 启动: {t_start.isoformat()}
- 结束: {t_end.isoformat()}
- 时长: {duration_min:.1f} 分钟
- 设备: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}
- 峰值 VRAM: {peak_vram_gb:.2f} GB

## 数据
- 原始段落: {weight_stats['raw_paragraphs']}
- 加权后段落: {weight_stats['after_weighting']}
- 类别计数: {weight_stats['category_counts']}
- 训练 block: {len(train_blocks)} (seq_len={SEQ_LEN})
- 验证 block: {len(eval_blocks)} (holdout {HOLDOUT_RATIO * 100:.0f}%)

## 超参
- LoRA: r={LORA_R} alpha={LORA_ALPHA} dropout={LORA_DROPOUT} targets={LORA_TARGETS}
- LR: {LR} cosine warmup={WARMUP_RATIO}
- Epochs: {EPOCHS}, micro_batch={MICRO_BATCH}, grad_accum={GRAD_ACCUM} → 有效 batch={MICRO_BATCH * GRAD_ACCUM}
- bf16, paged_adamw_8bit, unsloth gradient_checkpointing
- seed={SEED}

## 决策理由
- LR 5e-5: CPT 是 domain pretrain, 比 SFT 1e-4 低一档以保持基座知识不被覆盖
- 2 epochs: 720K tokens / seq=2048 ≈ 350 packed blocks, 1 epoch 仅 ~44 step 太短, 2 epoch 平衡欠拟合与遗忘
- LoRA r=32: 7B 模型 + 8GB VRAM 实测可承担, 比 r=16 表达力更强
- LoRA targets 全 7 个 (attn+mlp): full coverage, mlp 关键于知识存储
- holdout 12%: 在 10-15% 区间取中, 留够 perplexity 评估稳定性

## 训练结果
- 训练总 step: {train_result.global_step}
- 训练最终 loss: {train_result.training_loss:.4f}
- 验证 loss: {eval_loss:.4f}
- 验证 perplexity: {perplexity:.2f}
"""
    LOG_PATH.write_text(log, encoding="utf-8")
    print(f"[CPT] log written to {LOG_PATH}", flush=True)

    write_status(
        "cpt_done",
        adapter_dir=str(ADAPTER_DIR),
        training_loss=float(train_result.training_loss),
        eval_loss=eval_loss,
        perplexity=perplexity,
        peak_vram_gb=peak_vram_gb,
        next="merge_cpt.py",
    )
    print("[CPT] DONE", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"[CPT] FATAL EXCEPTION:\n{tb}", flush=True)
        try:
            write_status("cpt_failed", error=str(e)[:500], traceback=tb[-2000:])
        except Exception:
            pass
        sys.exit(1)
