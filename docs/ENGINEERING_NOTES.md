# Engineering Notes / 工程笔记

Three notable cross-library issues encountered and resolved while building the pipeline. Each entry: symptom → root cause → fix → lesson.

构建管线时遇到的三类跨库兼容问题。每条记录:现象 → 根因 → 修复 → 经验。

---

## Issue 1 — `transformers v5.5` API Breaking Change

### Symptom / 现象

```
TypeError: Trainer.__init__() got an unexpected keyword argument 'tokenizer'
```

Triggered after model load, LoRA attach, and data tokenization all succeed — fails at `Trainer(...)` instantiation.

模型加载、LoRA attach、数据 tokenize 全部通过,卡在 `Trainer(...)` 实例化。

### Root Cause / 根因

`transformers v5.5` (released alongside the unsloth upgrade chain) formally **removed** the `tokenizer=` kwarg from `Trainer`, replacing it with `processing_class=`. Older versions emitted only a `FutureWarning`; v5.5 raises `TypeError`.

`transformers v5.5` 正式**移除** `Trainer` 的 `tokenizer=` 参数,改为 `processing_class=`。老版本只是 FutureWarning,新版本直接 TypeError。

### Fix / 修复

Two scripts × one line each:

```python
# Before
trainer = Trainer(model=..., tokenizer=tokenizer)
# After
trainer = Trainer(model=..., processing_class=tokenizer)
```

Affected: `train_cpt.py:237`, `train_sft.py:220`. Note that `DataCollatorForSeq2Seq(tokenizer=...)` is **unaffected** — only the `Trainer` API changed.

注:`DataCollatorForSeq2Seq(tokenizer=...)` 不受影响,只有 `Trainer` API 改了。

### Lesson / 经验

The `unsloth` upgrade chain pulls `transformers/trl/accelerate/torchao` to new versions in lockstep. Any `Trainer` code copied from older blog posts will hit this. Always check the active `transformers` major version before trusting `Trainer` examples.

unsloth 升级会连锁拉新 transformers/trl/accelerate/torchao 全套。任何从老博客 copy 的 Trainer 代码都会撞这个。在用 Trainer 前先查 transformers 主版本号。

---

## Issue 2 — `unsloth.save_pretrained_merged("merged_16bit")` Silently Broken

### Symptom / 现象

The merge script reports `stage=merge_done`, produces 5.48 GB of files, exits cleanly. But the downstream SFT script crashes immediately at model load:

```
RuntimeError: "normal_kernel_cuda" not implemented for 'Byte'
```

合并脚本报告 `merge_done`,产出 5.48 GB,正常退出。但下游 SFT 一启动就崩。

### Root Cause / 根因

Inspection of the produced `cpt_merged/config.json` reveals:

```json
{
  "quantization_config": {"load_in_4bit": true, ...}
}
```

Examining the safetensors keys:

- Standard weight keys (`model.layers.X.self_attn.k_proj.weight`) — **missing**
- LoRA wrapper keys (`base_layer.weight` / `lora_A.default.weight` / `lora_B.default.weight`) — **present**

The unsloth 2026.5.2 implementation of `save_pretrained_merged("path", save_method="merged_16bit")` did **not** dequantize the 4-bit base or fold in the LoRA delta. It simply serialized the `base_4bit + LoRA_wrapper` graph while labeling the output as `merged_16bit`. The API name and actual behavior diverge.

unsloth 2026.5.2 的这个 API 没有真做 4-bit dequant + LoRA fold-in,而是把 base 4-bit + LoRA wrapper 直接序列化了,对外却标榜 `merged_16bit`。API 名称和实际行为不一致。

### Fix / 修复

Bypass unsloth entirely. Use HF `transformers` to load fp16 base, then `peft.merge_and_unload()` to perform the true LoRA fold-in:

绕过 unsloth,改用 HF transformers 加载 fp16 基座,再用 `peft.merge_and_unload()` 真合并:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
)
model = PeftModel.from_pretrained(model, CPT_ADAPTER)
model = model.merge_and_unload()  # math: W_new = W_base + scaling * B @ A
model.save_pretrained(MERGED_DIR, safe_serialization=True, max_shard_size="4GB")
```

### Validation / 产物校验

The merge script now asserts:

合并脚本现在做两条产物校验:

1. `config.json` must NOT contain a `quantization_config` key (proves dequant happened)
   `config.json` 不应有 `quantization_config` 字段(证明做了 dequant)
2. Total artifact size ≥ 12 GB (fp16 7B is expected to be ~14 GB)
   总产物大小 ≥ 12 GB(fp16 的 7B 期望 14 GB 左右)

### Lesson / 经验

- Library API names are not contracts. When critical, **inspect the artifact** (`config.json`, file sizes, safetensor key names) — don't trust the function name.
  库的 API 名不是契约。关键路径要**检查产物**,不要相信函数名。

- `merge_and_unload()` is peft's authoritative merge API. The math: `W_new = W_base + (α/r) × B @ A`, then drop the LoRA modules. This is what produces a "looks like a normal HF model" artifact.
  `merge_and_unload()` 是 peft 的权威合并 API。数学就是 `W_new = W_base + (α/r) × B @ A`,然后扔掉 LoRA module。

- **Invariant for "is this merged?"**: a merged model should look indistinguishable from a regular HF base model. No quantization config, no LoRA module names, just plain weights.
  判断"merge 成没成功"的不变量:合并后的产物应该看起来跟一个普通 HF 基座一模一样。

---

## Issue 3 — `peft × accelerate × transformers v5` Incompatibility

### Symptom / 现象

After fixing Issue 2 by switching to `device_map="auto"` + `offload_folder` for memory-constrained loading, the second merge attempt crashes inside `PeftModel.from_pretrained`:

```
TypeError: unhashable type: 'set'
```

Stack trace points to `accelerate.get_balanced_memory()`.

### Root Cause / 根因

`peft.PeftModel.from_pretrained` checks if the base model has `hf_device_map` (set when `device_map="auto"` is used). If yes, it calls `accelerate.get_balanced_memory()` to redistribute the LoRA modules across devices.

`peft.PeftModel.from_pretrained` 看到 base 有 `hf_device_map` 属性时,调 `accelerate.get_balanced_memory()` 给 LoRA 重新分配设备。

`transformers v5.5` changed the internal format of `model._no_split_modules` (used by `get_balanced_memory` as part of its keying logic), making it no longer hashable in the way the current `accelerate` version expects. The two libraries' contracts diverged.

`transformers v5.5` 改了 `model._no_split_modules` 的内部格式,与当前 accelerate 版本的 `set(no_split_module_classes)` 调用不再兼容。两个库的接口契约错开了。

### Fix / 修复

Sidestep the broken code path entirely. Don't use `device_map="auto"` — load the fp16 base fully on CPU. peft then sees no `hf_device_map`, takes the simple path, and never calls `get_balanced_memory`.

不进入坏路径。不用 `device_map="auto"`,把 fp16 整体加载到 CPU。peft 看不到 `hf_device_map` 就走简单路径,不调 `get_balanced_memory`。

```python
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
    # NOTE: no device_map — avoids peft × accelerate get_balanced_memory bug
)
```

### Tradeoff / 代价

14 GB fp16 on a 16 GB RAM system is borderline; the merge phase touches swap. Empirically the full merge completed in 11 minutes — swap overhead was tolerable.

14 GB fp16 在 16 GB RAM 系统下贴边,合并阶段会用到 swap。实测 11 分钟跑完,swap 没拖太狠。

### Lesson / 经验

- Cross-library version compatibility issues (peft × accelerate × transformers) are harder to diagnose than single-library bugs because the interface contracts are **implicit**.
  跨库兼容问题比单库 bug 更难诊断,因为接口契约是隐式的。

- When library A calls library B with state X, sometimes the fastest fix is **"don't enter state X"** rather than fixing the actual incompatibility. The former is one line; the latter requires either a library upgrade or a vendored patch.
  当库 A 调库 B 处理状态 X 时,改用"不进入状态 X"的路径往往比修复真 bug 更快。前者一行代码,后者要升级库或打补丁。

- `low_cpu_mem_usage=True` is a streaming loader — peak loading RAM stays low even though the loaded model occupies its full size in RAM. This was the difference between "OOM during load" and "swap during steady-state".
  `low_cpu_mem_usage=True` 是流式加载器,加载阶段峰值 RAM 远低于模型 size,但加载完后还是常驻 RAM。这是 OOM-during-load 和 steady-state-swap 之间的差别。

---

## Meta-Lesson / 元经验

A modern Python ML stack in 2026 is **not** a single library — it is a 4-5 library system (`unsloth × transformers × peft × accelerate × bitsandbytes/torchao`) where each upgrade can cascade. The work that goes into running 7B training on consumer hardware is roughly:

2026 年的 Python ML 栈不是一个库,是 4-5 个库的系统(unsloth × transformers × peft × accelerate × bitsandbytes/torchao),任意一个升级都可能连锁。在消费级硬件上跑 7B 训练的工作量大致是:

- 30% — writing the actual training loop / 写真正的训练循环
- 70% — managing cross-library compatibility, memory budgeting, artifact validation, and recovery from silently broken APIs / 管跨库兼容、显存预算、产物校验、应对静默坏掉的 API
