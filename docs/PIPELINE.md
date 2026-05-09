# Pipeline Design / 管线设计

Detailed stage-by-stage rationale for the four-stage training pipeline.
四阶段训练管线的逐阶段设计依据。

---

## Stage 1 — Continued Pre-Training (CPT)

### Goal / 目标

**EN**: Inject domain vocabulary, terminology, data layout patterns into the base 7B model without overwriting general language capability.

**ZH**: 把领域词表、术语、数据排布模式注入 7B 基座,同时不抹掉通用语言能力。

### Key Decisions / 关键决策

| Decision | Value | Rationale |
|----------|-------|-----------|
| Learning rate | `5e-5` | One tier below SFT's `1e-4` to preserve base knowledge / 比 SFT 标准 `1e-4` 低一档,避免基座遗忘 |
| Epochs | 2 | 720K tokens / seq=2048 ≈ 350 packed blocks; 1 epoch ~44 steps too short, 2 epochs balances under-fit and forgetting |
| LoRA rank | 32 | Empirically fits 8 GB VRAM with 7B + seq=2048 + grad_accum=8; r=16 underfits, r=64 OOMs |
| LoRA targets | All 7 (`q,k,v,o,gate,up,down`) | Full coverage; MLP modules are critical for knowledge storage |
| Holdout | 12% | Mid-range of 10-15%; gives stable perplexity signal |
| Quantization | 4-bit (QLoRA) | Required to fit 7B base in 8 GB VRAM |

### Output

- LoRA adapter saved to `cpt/`
- Training perplexity: **1.77** (low — model fits domain corpus well)
- Peak VRAM: 7.29 GB (8 GB envelope)

---

## Stage 2 — Merge

### Goal / 目标

**EN**: Fold the CPT LoRA back into the fp16 base, producing a standalone fp16 model that serves as the SFT starting point. This avoids stacking two LoRA adapters at SFT time.

**ZH**: 把 CPT 的 LoRA 真合并回 fp16 基座,产生独立的 fp16 模型,作为 SFT 的新起点。避免 SFT 时叠加两层 LoRA。

### Why Merge Before SFT / 为什么 SFT 前要 merge

1. **CPT and SFT are functionally different** — CPT is next-token prediction on raw corpus, SFT is instruction-following loss on Q-A pairs. They benefit from independent LoRA adapters.

   CPT 是原始语料的 next-token loss,SFT 是 Q-A 的指令对齐 loss,两个目标不同,各自的 LoRA 应该独立。

2. **Stacking adapters complicates inference** — Loading `base + cpt_adapter + sft_adapter` at inference time triples LoRA module count and adds latency.

   推理时叠加两层 adapter 会 triple LoRA 模块数,增加首字延迟。

3. **fp16 base can be re-quantized to 4-bit on-the-fly** by unsloth at SFT time, recovering memory budget for the second LoRA.

   fp16 基座可以在 SFT 时被 unsloth 现场重新量化为 4-bit,腾出显存给第二层 LoRA。

### Implementation Detail / 实现细节

The merge uses HF `transformers` + `peft.merge_and_unload()` rather than unsloth's `save_pretrained_merged()`. Reason: at unsloth `2026.5.2`, that API silently saves a 4-bit base + LoRA wrapper instead of true fp16 merge. See [`ENGINEERING_NOTES.md`](ENGINEERING_NOTES.md).

合并使用 HF `transformers` + `peft.merge_and_unload()`,不走 unsloth 的 `save_pretrained_merged()`。原因:在 unsloth 2026.5.2 上该 API 实际产出的是 4-bit base + LoRA wrapper,并非真的 fp16 合并。详见 [`ENGINEERING_NOTES.md`](ENGINEERING_NOTES.md)。

### Output

- Merged fp16 model: **14.20 GB**, 4 safetensors shards
- Validation: `config.json` does NOT contain `quantization_config` key (proves true fp16)
- Total size ≥ 12 GB sanity threshold (expected ~14 GB for 7B fp16)

---

## Stage 3 — Supervised Fine-Tuning (SFT)

### Goal / 目标

**EN**: Align the domain-pretrained model to instruction-following format using curated Q-A pairs.

**ZH**: 用精校 Q-A 数据把领域预训练后的模型对齐到指令遵循格式。

### Key Decisions / 关键决策

| Decision | Value | Rationale |
|----------|-------|-----------|
| Learning rate | `1e-4` | Standard SFT LR, one tier above CPT for fast instruction alignment |
| Epochs | 3 | 3065 weighted samples / 8 effective batch = ~382 steps/epoch; 3 epochs gives convergence margin |
| LoRA config | r=32 α=64, same 7 targets | Identical to CPT for direct comparison; reusing config simplifies analysis |
| Fine sample weighting | 2.5x | High-quality curated samples upweighted, but not dominant |
| Holdout | 12% | Same as CPT for consistency |

### Data Preparation / 数据准备

- Main set: 2421 instruction-output pairs
- Fine set: 257 high-quality manually curated pairs, weighted 2.5×
- After weighting: ~3065 effective samples → 2698 train + 367 eval

### Output

- LoRA adapter saved to `sft/`
- Final eval_loss: **0.28**
- Peak VRAM: 7.29 GB (consistent with CPT)
- Total steps: 1014, ~6.7s/step sustained

---

## Stage 4 — Inference Performance Evaluation

### Goal / 目标

**EN**: Measure throughput, first-token latency, and peak inference VRAM on the trained model. Sanity-check generation quality on representative domain queries.

**ZH**: 测吞吐、首字延迟、推理峰值显存。在领域代表性问题上做 sanity 生成质量检查。

### Setup

- Load `cpt_merged` as 4-bit base via unsloth
- Attach `sft` LoRA adapter via peft
- Switch to inference mode (`FastLanguageModel.for_inference`)
- 8 sanity questions × greedy decoding × `max_new_tokens=256`

### Metrics

| Metric | Value |
|--------|-------|
| Avg throughput | **15.8 tok/s** |
| First-token latency (warm) | ~165 ms |
| First-token latency (Q1 cold-start) | 5.3 s |
| Peak VRAM | **5.85 GB** |
| Device | NVIDIA RTX 4060 Laptop GPU |

### Output

- `inference_perf.json` with full metrics + per-question generation
- Curated sample outputs in `examples/sample_outputs.md`

---

## End-to-End Summary / 全流程小结

| Stage | Time | Output Size | Key Metric |
|-------|------|-------------|------------|
| CPT  | 50.3 min | LoRA adapter | ppl 1.77 |
| Merge | 11 min | 14.20 GB fp16 | quantization_config validated absent |
| SFT  | 114.5 min | LoRA adapter | eval_loss 0.28 |
| Perf | 1.8 min | metrics JSON | 15.8 tok/s, 5.85 GB VRAM |
| **Total** | **~3 hours** | | Single-GPU 7B domain LM |
