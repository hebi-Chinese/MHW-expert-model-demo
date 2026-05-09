# -*- coding: utf-8 -*-
"""
MHW 推理性能评估 — Stage 4
- 加载 cpt_merged + sft adapter
- 跑 sanity QA 5-10 条, 测吞吐 / 首字延迟 / 峰值 VRAM
- 输出: 06_训练好的模型/mhw_expert/inference_perf.json
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

WORK_DIR = Path(r"D:\AI训练师")
SFT_BASE = WORK_DIR / "06_训练好的模型" / "mhw_expert" / "cpt_merged"
SFT_ADAPTER = WORK_DIR / "06_训练好的模型" / "mhw_expert" / "sft"
PERF_PATH = WORK_DIR / "06_训练好的模型" / "mhw_expert" / "inference_perf.json"
STATUS_PATH = WORK_DIR / "06_训练好的模型" / "mhw_expert" / "STATUS.json"

SEQ_LEN = 2048
MAX_NEW_TOKENS = 256

SANITY_QUESTIONS = [
    "凶豺龙的头部弱点肉质是多少?",
    "雌火龙有多少个招式? 列出威力最高的 3 个。",
    "蛮颚龙的 HR 剥取材料有哪些?",
    "土砂龙对哪种属性最弱?",
    "飞雷龙的招式中威力 70 以上的有哪些?",
    "搔鸟可以破坏哪些部位?",
    "毒妖鸟的招式列表共多少个招式?",
    "草食龙的肉质数据中, 头部的斩击伤害是多少?",
]

ALPACA_TEMPLATE_NO_INPUT = (
    "下面是描述任务的指令。请根据指令给出合适的回答。\n\n"
    "### 指令:\n{instruction}\n\n"
    "### 回答:\n"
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


def main() -> int:
    if not SFT_BASE.exists() or not SFT_ADAPTER.exists():
        print(f"[PERF] FATAL: missing artifact (base={SFT_BASE.exists()}, adapter={SFT_ADAPTER.exists()})", flush=True)
        write_status("perf_failed", reason="artifact_missing")
        return 2

    write_status("perf_starting")

    from unsloth import FastLanguageModel

    print(f"[PERF] loading {SFT_BASE} 4-bit + SFT adapter", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(SFT_BASE),
        max_seq_length=SEQ_LEN,
        dtype=None,
        load_in_4bit=True,
    )
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, str(SFT_ADAPTER))
    FastLanguageModel.for_inference(model)

    sanity_qa = []
    first_token_lat_ms_list = []
    tokens_per_sec_list = []

    for i, q in enumerate(SANITY_QUESTIONS):
        prompt = ALPACA_TEMPLATE_NO_INPUT.format(instruction=q)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        prompt_len = inputs["input_ids"].shape[1]

        # First-token latency
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        with torch.no_grad():
            first = model.generate(
                **inputs,
                max_new_tokens=1,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        first_token_lat = (time.perf_counter() - t0) * 1000.0
        first_token_lat_ms_list.append(first_token_lat)

        # Full generation throughput
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        gen_time = time.perf_counter() - t0
        new_tokens = int(out.shape[1] - prompt_len)
        tps = new_tokens / gen_time if gen_time > 0 else 0.0
        tokens_per_sec_list.append(tps)

        text = tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)
        sanity_qa.append({
            "q": q,
            "a": text.strip(),
            "new_tokens": new_tokens,
            "first_token_ms": round(first_token_lat, 1),
            "tokens_per_sec": round(tps, 1),
        })
        print(f"[PERF] Q{i+1}: {new_tokens} tok @ {tps:.1f} t/s, first={first_token_lat:.0f}ms", flush=True)

    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )

    avg_tps = sum(tokens_per_sec_list) / max(len(tokens_per_sec_list), 1)
    avg_first = sum(first_token_lat_ms_list) / max(len(first_token_lat_ms_list), 1)

    perf = {
        "tokens_per_sec": round(avg_tps, 2),
        "first_token_latency_ms": round(avg_first, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "sanity_qa": sanity_qa,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "max_new_tokens": MAX_NEW_TOKENS,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    PERF_PATH.write_text(json.dumps(perf, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[PERF] written to {PERF_PATH}", flush=True)
    print(f"[PERF] avg {avg_tps:.1f} tok/s, first {avg_first:.0f}ms, peak VRAM {peak_vram_gb:.2f}GB", flush=True)

    write_status(
        "perf_done",
        perf_path=str(PERF_PATH),
        tokens_per_sec=round(avg_tps, 2),
        peak_vram_gb=round(peak_vram_gb, 2),
        next="ALL_DONE",
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"[PERF] FATAL EXCEPTION:\n{tb}", flush=True)
        try:
            write_status("perf_failed", error=str(e)[:500], traceback=tb[-2000:])
        except Exception:
            pass
        sys.exit(1)
