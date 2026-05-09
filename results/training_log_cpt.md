# CPT 训练日志

- 启动: 2026-05-09T03:51:44.185012+00:00
- 结束: 2026-05-09T04:41:59.744314+00:00
- 时长: 50.3 分钟
- 设备: NVIDIA GeForce RTX 4060 Laptop GPU
- 峰值 VRAM: 7.29 GB

## 数据
- 原始段落: 886
- 加权后段落: 889
- 类别计数: {'1.8x': 69, '1.0x': 730, '0.4x_keep': 40, '0.4x_drop': 47}
- 训练 block: 300 (seq_len=2048)
- 验证 block: 40 (holdout 12%)

## 超参
- LoRA: r=32 alpha=64 dropout=0.05 targets=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
- LR: 5e-05 cosine warmup=0.03
- Epochs: 2, micro_batch=1, grad_accum=8 → 有效 batch=8
- bf16, paged_adamw_8bit, unsloth gradient_checkpointing
- seed=42

## 决策理由
- LR 5e-5: CPT 是 domain pretrain, 比 SFT 1e-4 低一档以保持基座知识不被覆盖
- 2 epochs: 720K tokens / seq=2048 ≈ 350 packed blocks, 1 epoch 仅 ~44 step 太短, 2 epoch 平衡欠拟合与遗忘
- LoRA r=32: 7B 模型 + 8GB VRAM 实测可承担, 比 r=16 表达力更强
- LoRA targets 全 7 个 (attn+mlp): full coverage, mlp 关键于知识存储
- holdout 12%: 在 10-15% 区间取中, 留够 perplexity 评估稳定性

## 训练结果
- 训练总 step: 76
- 训练最终 loss: 0.8049
- 验证 loss: 0.5734
- 验证 perplexity: 1.77
