# -*- coding: utf-8 -*-
"""
MHW SFT 训练 — Stage 3
- 基座: 06_训练好的模型/mhw_expert/cpt_merged (CPT 后的 fp16 模型)
- 数据: training_data/mhw_sft_from_data.json (2421) + mhw_v4_train.json (257, 加权 2.5x)
- 输出: 06_训练好的模型/mhw_expert/sft/ (SFT LoRA adapter)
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
SFT_BASE = WORK_DIR / "06_训练好的模型" / "mhw_expert" / "cpt_merged"
SFT_MAIN = WORK_DIR / "training_data" / "mhw_sft_from_data.json"
SFT_FINE = WORK_DIR / "training_data" / "mhw_v4_train.json"
OUT_DIR = WORK_DIR / "06_训练好的模型" / "mhw_expert"
ADAPTER_DIR = OUT_DIR / "sft"
LOG_PATH = OUT_DIR / "training_log_sft.md"
STATUS_PATH = OUT_DIR / "STATUS.json"
CACHE_DIR = WORK_DIR / "training_data" / "cache"

# 超参
SEQ_LEN = 2048
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LR = 1e-4
EPOCHS = 3
WARMUP_RATIO = 0.03
MICRO_BATCH = 1
GRAD_ACCUM = 8
HOLDOUT_RATIO = 0.12
SEED = 42
FINE_WEIGHT = 2.5  # 257 条精校混合权重 (brief 决策 4: 2-3x 取中)

ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

ALPACA_TEMPLATE_NO_INPUT = (
    "下面是描述任务的指令。请根据指令给出合适的回答。\n\n"
    "### 指令:\n{instruction}\n\n"
    "### 回答:\n{output}"
)
ALPACA_TEMPLATE_WITH_INPUT = (
    "下面是描述任务的指令,以及与之配对的输入。请根据指令和输入给出合适的回答。\n\n"
    "### 指令:\n{instruction}\n\n"
    "### 输入:\n{input}\n\n"
    "### 回答:\n{output}"
)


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


def load_records(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def format_record(r: dict) -> str:
    instr = (r.get("instruction") or "").strip()
    inp = (r.get("input") or "").strip()
    out = (r.get("output") or "").strip()
    if inp:
        return ALPACA_TEMPLATE_WITH_INPUT.format(instruction=instr, input=inp, output=out)
    return ALPACA_TEMPLATE_NO_INPUT.format(instruction=instr, output=out)


def build_dataset(tokenizer) -> tuple[list[dict], list[dict], dict]:
    rng = random.Random(SEED)
    main_recs = load_records(SFT_MAIN)
    fine_recs = load_records(SFT_FINE)

    # fine_weight=2.5: 100% 第一份 + 100% 第二份 + 50% 第三份
    weighted: list[dict] = list(main_recs)
    for r in fine_recs:
        weighted.append(r)
        weighted.append(r)
        if rng.random() < 0.5:
            weighted.append(r)

    rng.shuffle(weighted)
    holdout = max(1, int(len(weighted) * HOLDOUT_RATIO))
    train_recs = weighted[:-holdout]
    eval_recs = weighted[-holdout:]

    eos = tokenizer.eos_token or ""

    def to_features(recs):
        feats = []
        for r in recs:
            text = format_record(r) + eos
            ids = tokenizer(
                text,
                truncation=True,
                max_length=SEQ_LEN,
                add_special_tokens=False,
            )["input_ids"]
            feats.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": list(ids)})
        return feats

    train_feats = to_features(train_recs)
    eval_feats = to_features(eval_recs)

    stats = {
        "main_count": len(main_recs),
        "fine_count": len(fine_recs),
        "fine_weight": FINE_WEIGHT,
        "after_weighting": len(weighted),
        "train": len(train_feats),
        "eval": len(eval_feats),
        "max_len_seen": max((len(f["input_ids"]) for f in train_feats), default=0),
    }
    return train_feats, eval_feats, stats


def main() -> int:
    t_start = datetime.now(timezone.utc)

    if not SFT_BASE.exists():
        print(f"[SFT] FATAL: cpt_merged base not found at {SFT_BASE}", flush=True)
        write_status("sft_failed", reason="merged_base_missing")
        return 2

    write_status("sft_starting", base=str(SFT_BASE))

    from unsloth import FastLanguageModel

    print(f"[SFT] loading merged base 4-bit: {SFT_BASE}", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(SFT_BASE),
        max_seq_length=SEQ_LEN,
        dtype=None,
        load_in_4bit=True,
    )

    print(f"[SFT] attaching fresh LoRA r={LORA_R} alpha={LORA_ALPHA}", flush=True)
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

    print("[SFT] building dataset", flush=True)
    train_feats, eval_feats, ds_stats = build_dataset(tokenizer)
    print(f"[SFT] dataset stats: {ds_stats}", flush=True)

    from datasets import Dataset

    train_ds = Dataset.from_list(train_feats)
    eval_ds = Dataset.from_list(eval_feats)

    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding="longest",
        return_tensors="pt",
    )

    total_steps = (len(train_ds) * EPOCHS) // (MICRO_BATCH * GRAD_ACCUM)
    print(f"[SFT] estimated total_steps={total_steps}", flush=True)

    args = TrainingArguments(
        output_dir=str(CACHE_DIR / "sft_runtime"),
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
        logging_steps=10,
        save_strategy="steps",
        save_steps=max(100, total_steps // 4) if total_steps > 0 else 100,
        save_total_limit=2,
        eval_strategy="steps",
        eval_steps=max(100, total_steps // 4) if total_steps > 0 else 100,
        report_to="none",
        seed=SEED,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        gradient_checkpointing=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        processing_class=tokenizer,
    )

    write_status("sft_training", train=len(train_ds), eval=len(eval_ds))

    print("[SFT] starting trainer.train()", flush=True)
    train_result = trainer.train()

    print("[SFT] running final eval", flush=True)
    eval_result = trainer.evaluate()
    eval_loss = float(eval_result.get("eval_loss", float("nan")))

    print(f"[SFT] saving adapter to {ADAPTER_DIR}", flush=True)
    model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))

    t_end = datetime.now(timezone.utc)
    duration_min = (t_end - t_start).total_seconds() / 60.0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )

    log = f"""# SFT 训练日志

- 启动: {t_start.isoformat()}
- 结束: {t_end.isoformat()}
- 时长: {duration_min:.1f} 分钟
- 设备: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}
- 峰值 VRAM: {peak_vram_gb:.2f} GB
- 基座: {SFT_BASE} (CPT 已 merge)

## 数据
- main: {ds_stats['main_count']}
- fine (加权 {FINE_WEIGHT}x): {ds_stats['fine_count']}
- 加权后总数: {ds_stats['after_weighting']}
- 训练: {ds_stats['train']}, 验证: {ds_stats['eval']} (holdout {HOLDOUT_RATIO * 100:.0f}%)
- 最长样本 token: {ds_stats['max_len_seen']}

## 超参
- LoRA: r={LORA_R} alpha={LORA_ALPHA} dropout={LORA_DROPOUT} targets={LORA_TARGETS}
- LR: {LR} cosine warmup={WARMUP_RATIO}
- Epochs: {EPOCHS}, micro_batch={MICRO_BATCH}, grad_accum={GRAD_ACCUM} → 有效 batch={MICRO_BATCH * GRAD_ACCUM}
- bf16, paged_adamw_8bit, unsloth gradient_checkpointing
- seed={SEED}

## 决策理由
- LR 1e-4: SFT 用 standard LR, 比 CPT 5e-5 高一档以快速收敛指令对齐
- 3 epochs: 2421+~640 ≈ 3060 sample, 1 epoch ~382 step (effective), 3 epoch 给 instruction-following 充分收敛余量
- LoRA r=32 全量复用 CPT 配置: 一致超参便于对比
- fine 加权 2.5x: brief 决策 (2-3x 取中) — 高质量精校样本应主导但不要 dominate
- holdout 12%: 与 CPT 一致, 留够 eval loss 评估稳定性

## 训练结果
- 训练总 step: {train_result.global_step}
- 训练最终 loss: {train_result.training_loss:.4f}
- 验证 loss: {eval_loss:.4f}
"""
    LOG_PATH.write_text(log, encoding="utf-8")
    print(f"[SFT] log written to {LOG_PATH}", flush=True)

    write_status(
        "sft_done",
        adapter_dir=str(ADAPTER_DIR),
        training_loss=float(train_result.training_loss),
        eval_loss=eval_loss,
        peak_vram_gb=peak_vram_gb,
        next="inference_perf.py",
    )
    print("[SFT] DONE", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"[SFT] FATAL EXCEPTION:\n{tb}", flush=True)
        try:
            write_status("sft_failed", error=str(e)[:500], traceback=tb[-2000:])
        except Exception:
            pass
        sys.exit(1)
