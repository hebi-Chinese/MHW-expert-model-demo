# -*- coding: utf-8 -*-
"""数据探查脚本：检查 CPT 和 SFT 数据的格式、大小、样本"""
import json
import os
import sys

WORK_DIR = r"D:\AI训练师"
out = {}

# --- CPT pretrain text ---
cpt_path = os.path.join(WORK_DIR, "pretrain_data", "mhw_zh_full_pretrain.txt")
cpt_size = os.path.getsize(cpt_path)
with open(cpt_path, "r", encoding="utf-8") as f:
    cpt_text = f.read()
cpt_chars = len(cpt_text)
# Split by double newline to see paragraph structure
cpt_paras = [p.strip() for p in cpt_text.split("\n\n") if p.strip()]
out["cpt"] = {
    "file_bytes": cpt_size,
    "total_chars": cpt_chars,
    "approx_tokens": int(cpt_chars * 0.75),  # rough CN estimate
    "num_paragraphs": len(cpt_paras),
    "sample_first_3": cpt_paras[:3],
    "sample_last_3": cpt_paras[-3:],
    "para_len_stats": {
        "min": min(len(p) for p in cpt_paras) if cpt_paras else 0,
        "max": max(len(p) for p in cpt_paras) if cpt_paras else 0,
        "median": sorted([len(p) for p in cpt_paras])[len(cpt_paras)//2] if cpt_paras else 0,
    }
}

# Check for section markers in CPT text
import re
# Look for patterns like "##" or section-like headers
section_markers = re.findall(r'^[#]{1,3}\s+.+', cpt_text[:5000], re.MULTILINE)
out["cpt"]["section_markers_sample"] = section_markers[:20]

# --- SFT main set (don't read full, just get stats) ---
sft_path = os.path.join(WORK_DIR, "training_data", "mhw_sft_from_data.json")
sft_size = os.path.getsize(sft_path)
with open(sft_path, "r", encoding="utf-8") as f:
    sft_data = json.load(f)
out["sft_main"] = {
    "file_bytes": sft_size,
    "num_records": len(sft_data),
    "keys": list(sft_data[0].keys()) if sft_data else [],
    "sample_first_2": sft_data[:2],
    "avg_instruction_len": sum(len(r.get("instruction","")) for r in sft_data) / max(len(sft_data),1),
    "avg_output_len": sum(len(r.get("output","")) for r in sft_data) / max(len(sft_data),1),
}

# --- SFT fine-tune set ---
sft_fine_path = os.path.join(WORK_DIR, "training_data", "mhw_v4_train.json")
sft_fine_size = os.path.getsize(sft_fine_path)
with open(sft_fine_path, "r", encoding="utf-8") as f:
    sft_fine_data = json.load(f)
out["sft_fine"] = {
    "file_bytes": sft_fine_size,
    "num_records": len(sft_fine_data),
    "keys": list(sft_fine_data[0].keys()) if sft_fine_data else [],
    "avg_instruction_len": sum(len(r.get("instruction","")) for r in sft_fine_data) / max(len(sft_fine_data),1),
    "avg_output_len": sum(len(r.get("output","")) for r in sft_fine_data) / max(len(sft_fine_data),1),
}

# --- Env check ---
out["env"] = {
    "python": sys.version,
    "torch_cuda": None,
    "gpu_name": None,
    "unsloth_installed": None,
    "peft_installed": None,
    "transformers_version": None,
}

try:
    import torch
    out["env"]["torch_cuda"] = torch.cuda.is_available()
    out["env"]["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
    out["env"]["torch_version"] = torch.__version__
    out["env"]["cuda_version"] = torch.version.cuda
except Exception as e:
    out["env"]["torch_error"] = str(e)

try:
    import unsloth
    out["env"]["unsloth_installed"] = True
    out["env"]["unsloth_version"] = getattr(unsloth, "__version__", "unknown")
except:
    out["env"]["unsloth_installed"] = False

try:
    import peft
    out["env"]["peft_installed"] = True
    out["env"]["peft_version"] = peft.__version__
except:
    out["env"]["peft_installed"] = False

try:
    import transformers
    out["env"]["transformers_version"] = transformers.__version__
except:
    out["env"]["transformers_version"] = "not installed"

# Write output
out_path = os.path.join(WORK_DIR, "05_训练脚本", "inspect_result.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print(f"Inspect done. Output at {out_path}")
