# Sample Outputs / 输出样例

Selected generations from the trained model on representative domain queries. Decoding: greedy, `max_new_tokens=256`, no system prompt, Alpaca-style instruction template.

模型在领域代表性问题上的精选输出。解码方式:贪心,`max_new_tokens=256`,无 system prompt,Alpaca 风格指令模板。

---

## Example 1 — Element Weakness Query / 属性弱点查询

**Q (中):** 土砂龙对哪种属性最弱?

**A:**
> 土砂龙对冰属性最弱,其次是对雷属性的弱点较明显。在战斗中可以优先使用冰属性武器进行攻击,能有效提高伤害输出。

**Notes / 说明:**
- Correctly identifies primary weakness (ice / 冰)
- Provides actionable combat guidance / 提供可操作的战斗建议
- Generation: 37 tokens, 15.9 tok/s, 169 ms first-token

---

## Example 2 — Filtered Move List / 招式过滤查询

**Q (中):** 飞雷龙的招式中威力 70 以上的有哪些?

**A:**
> 【飞雷龙威力70+招式】
> 1. 踩踏:威力75,近战受击61 HP,远程受击84 HP
> 2. 高台跳跃攻击:威力75,近战受击61 HP,远程受击84 HP
> 3. 空中プレス攻击:威力70,近战受击57 HP,远程受击78 HP

**Notes / 说明:**
- Correctly applies the `power ≥ 70` filter / 正确应用威力≥70的过滤条件
- Returns structured data with all relevant fields (power / melee damage / ranged damage)
  返回结构化数据,字段齐全(威力/近战伤害/远程伤害)
- Generation: 98 tokens, 16.4 tok/s, 166 ms first-token

---

## Example 3 — Breakable Parts Query / 可破坏部位查询

**Q (中):** 搔鸟可以破坏哪些部位?

**A:**
> 【搔鸟可破坏部位】
> - 头部:怯懦值200,伤痕值400
> - 躯干:怯懦值350
> - 左翅:怯懦值180,伤痕值180
> - 右翅:怯懦值180,伤痕值180
> - 左腿:怯懦值260
> - 右腿:怯懦值260
> - 尾巴:怯懦值200,切断值400
>
> 可切断部位:尾巴(需要斩击属性武器)。

**Notes / 说明:**
- Comprehensive enumeration of all breakable parts with numerical thresholds
  完整列出所有可破坏部位及数值阈值
- Identifies severable part and required weapon type / 标注可切断部位和所需武器类型
- Demonstrates retrieval-style fact recall on a complex multi-field query
  在多字段复合查询上展现检索式事实召回能力
- Generation: 131 tokens, 16.2 tok/s, 174 ms first-token

---

## Aggregate Statistics / 总体性能

| Metric | Value |
|--------|-------|
| Average throughput | 15.8 tok/s |
| First-token latency (warm) | ~165 ms |
| Peak inference VRAM | 5.85 GB |
| Decoding | Greedy (`do_sample=False`) |
| Device | NVIDIA RTX 4060 Laptop GPU (8 GB) |
