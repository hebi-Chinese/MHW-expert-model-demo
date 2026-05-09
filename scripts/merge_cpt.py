# -*- coding: utf-8 -*-
"""
MHW CPT-SFT 衔接 — Stage 2
- 用 HF transformers + accelerate 的 disk-offload 路径加载 base fp16 (16GB RAM 卡)
- peft.merge_and_unload 真合并 LoRA, save_pretrained 输出 fp16 完整模型到 cpt_merged/
- 后续 SFT 以 cpt_merged 为基座, 再训一份新 LoRA
- 不走 unsloth.save_pretrained_merged: 2026.5.2 该 API 实测产出仍是 4bit + LoRA wrapper
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

WORK_DIR = Path(r"D:\AI训练师")
BASE_MODEL = WORK_DIR / "02_基础模型" / "Qwen2.5-7B-Instruct"
CPT_ADAPTER = WORK_DIR / "06_训练好的模型" / "mhw_expert" / "cpt"
MERGED_DIR = WORK_DIR / "06_训练好的模型" / "mhw_expert" / "cpt_merged"
OFFLOAD_DIR = WORK_DIR / "training_data" / "cache" / "merge_offload"
STATUS_PATH = WORK_DIR / "06_训练好的模型" / "mhw_expert" / "STATUS.json"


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


def main() -> int:
    if not CPT_ADAPTER.exists():
        print(f"[MERGE] FATAL: CPT adapter not found at {CPT_ADAPTER}", flush=True)
        write_status("merge_failed", reason="cpt_adapter_missing")
        return 2

    # 清理上次失败的产物 (防止文件混杂)
    if MERGED_DIR.exists():
        print(f"[MERGE] cleaning stale {MERGED_DIR}", flush=True)
        shutil.rmtree(MERGED_DIR)
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    OFFLOAD_DIR.mkdir(parents=True, exist_ok=True)

    write_status("merge_starting", base=str(BASE_MODEL), adapter=str(CPT_ADAPTER))

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    print(f"[MERGE] loading base fp16 fully on CPU (no device_map)", flush=True)
    print(f"[MERGE]   base = {BASE_MODEL}", flush=True)
    # 故意不用 device_map: peft.PeftModel.from_pretrained 在 base 有 hf_device_map 时
    # 会调 accelerate.get_balanced_memory, transformers 5.5 + accelerate 当前版本组合下
    # 该路径有 "TypeError: unhashable type: 'set'" 已知 bug.
    # low_cpu_mem_usage=True 流式加载减少峰值 RAM, 但 14GB fp16 在 16GB 系统下接近边界.
    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL),
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL))
    print(f"[MERGE] base loaded, attaching CPT adapter", flush=True)

    model = PeftModel.from_pretrained(model, str(CPT_ADAPTER))
    print(f"[MERGE] CPT adapter attached, calling merge_and_unload()", flush=True)

    model = model.merge_and_unload()
    print(f"[MERGE] merge done, saving fp16 to {MERGED_DIR}", flush=True)

    # safe_serialization=True 用 safetensors, max_shard_size=4GB 控制分片
    model.save_pretrained(
        str(MERGED_DIR),
        safe_serialization=True,
        max_shard_size="4GB",
    )
    tokenizer.save_pretrained(str(MERGED_DIR))
    print(f"[MERGE] save done", flush=True)

    # 校验: 产物必须是 fp16 (不应有 quantization_config), 且总大小应 ≈ 14GB
    config_path = MERGED_DIR / "config.json"
    if not config_path.exists():
        print(f"[MERGE] FATAL: config.json not found in merged dir", flush=True)
        write_status("merge_failed", reason="missing_config")
        return 3

    with open(config_path, "r", encoding="utf-8") as f:
        merged_config = json.load(f)
    if "quantization_config" in merged_config:
        print(f"[MERGE] FATAL: merged config still has quantization_config (merge failed)", flush=True)
        write_status("merge_failed", reason="quantization_config_present")
        return 4

    files = sorted(p.name for p in MERGED_DIR.iterdir())
    total_bytes = sum(p.stat().st_size for p in MERGED_DIR.iterdir() if p.is_file())
    total_gb = total_bytes / (1024**3)
    print(f"[MERGE] DONE. {len(files)} files, {total_gb:.2f} GB total", flush=True)

    if total_gb < 12.0:
        print(f"[MERGE] WARN: merged size {total_gb:.2f} GB < 12 GB, expected ~14 GB for fp16 7B", flush=True)
        write_status("merge_failed", reason=f"merged_size_too_small:{total_gb:.2f}GB")
        return 5

    write_status(
        "merge_done",
        merged_dir=str(MERGED_DIR),
        files=files,
        total_gb=round(total_gb, 2),
        next="train_sft.py",
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"[MERGE] FATAL EXCEPTION:\n{tb}", flush=True)
        try:
            write_status("merge_failed", error=str(e)[:500], traceback=tb[-2000:])
        except Exception:
            pass
        sys.exit(1)
