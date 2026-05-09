# SFT 训练日志

- 启动: 2026-05-09T06:53:17.994233+00:00
- 结束: 2026-05-09T08:47:45.645933+00:00
- 时长: 114.5 分钟
- 设备: NVIDIA GeForce RTX 4060 Laptop GPU
- 峰值 VRAM: 7.29 GB
- 基座: D:\AI训练师\06_训练好的模型\mhw_expert\cpt_merged (CPT 已 merge)

## 数据
- main: 2421
- fine (加权 2.5x): 257
- 加权后总数: 3065
- 训练: 2698, 验证: 367 (holdout 12%)
- 最长样本 token: 2048

## 超参
- LoRA: r=32 alpha=64 dropout=0.05 targets=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
- LR: 0.0001 cosine warmup=0.03
- Epochs: 3, micro_batch=1, grad_accum=8 → 有效 batch=8
- bf16, paged_adamw_8bit, unsloth gradient_checkpointing
- seed=42

## 决策理由
- LR 1e-4: SFT 用 standard LR, 比 CPT 5e-5 高一档以快速收敛指令对齐
- 3 epochs: 2421+~640 ≈ 3060 sample, 1 epoch ~382 step (effective), 3 epoch 给 instruction-following 充分收敛余量
- LoRA r=32 全量复用 CPT 配置: 一致超参便于对比
- fine 加权 2.5x: brief 决策 (2-3x 取中) — 高质量精校样本应主导但不要 dominate
- holdout 12%: 与 CPT 一致, 留够 eval loss 评估稳定性

## 训练结果
- 训练总 step: 1014
- 训练最终 loss: 0.4051
- 验证 loss: 0.2836
