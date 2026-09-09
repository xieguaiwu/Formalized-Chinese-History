# Agent 批判性分析记录

**日期:** 2026-06-17  
**评审Agent:** Momus (批判评审) + Deep (深度分析)  
**背景:** Ralph Loop 1/25 — 方法论验证阶段完成后的关键评审

---

## Momus — 核心指控

> **"The project has proven that a model can fit data it generated itself, which is tautological."**

### 10项指控

| # | 指控 | 严重性 | 当前状态 |
|:--|:------|:------:|:--------:|
| 1 | **SBC 15% recovery, KS p=0** — 后验过于自信，85%真实参数在区间外 | 🔴 硬停止 | 未修复 |
| 2 | **合成→真实鸿沟被低估** — 从"已知系统"到"未知系统"不是线性跨越 | 🔴 存亡 | CTEXT API key 待申请 |
| 3 | **操作化缺口未触及** — "一体化程度=改革事件计数"本身是未经检验的理论 | 🔴 存亡 | 需历史学家 |
| 4 | **无非证伪标准** — 任何结果可事后解释为"理论确认"或"NLP误差" | 🟡 关键 | 待预注册 |
| 5 | **T=80不达崩塌阈值** — 脆性max=0.16 << B_crit=1.5，系统从不进入有趣区域 | 🟡 重大 | 需T=200-300 |
| 6 | **单链无收敛诊断** (R̂=NaN) | 🟡 重大 | v2_fixed尝试中 |
| 7 | **消融"证明"是镜像测试** — 证明的是代码同构性，不是理论正确性 | 🟡 关键 | 需跨理论消融 |
| 8 | **6层梯级测试的是模型复杂度，不是理论** | 🟡 关键 | T4→T5是唯一测试理论的一级，且是循环的 |
| 9 | **"参数恢复"混淆了拟合与学习** | 🟡 关键 | 需结构发现，不仅是参数恢复 |
| 10 | **理论烘烤赛null结果被误读为失败** | 🟡 关键 | 不可区分性本身是发现 |

### 5条必须做的改进

1. **诊断并修复SBC失败 (硬停止)** — 扫σ从0.001→0.1，宽先验，2+链
2. **用结构区分替代参数恢复作为主要指标** — 能否区分Jin vs Acemoglu?
3. **加构造验证研究** — 历史学家对整合强度评级 vs 事件计数代理
4. **加现实合成基准** — 从更复杂的模型生成数据，测试2D Jin模型
5. **预注册证伪标准**

---

## Deep — 核心分析

> **"The methodology is proven on synthetic data, but the project has zero evidence about real historical signal."**

### 已证明 (稳健)

| 发现 | 实验 | 可信度 |
|:-----|:-----|:------:|
| 理论约束SSM从合成数据恢复参数 | T4 vs T5对比 | ✅ 稳健 |
| 结构消融证明边必要性 | 删除衰减→γ崩溃58× | ✅ 稳健 |
| 半程预测 corr=1.0 | 40→80步外推 | ✅ 稳健 |
| 层次模型收敛 | T6 μρ=0.70→0.675 | ✅ 稳健 |

### 最大未知 (存亡威胁)

| 威胁 | 分解 | 状态 |
|:-----|:------|:----:|
| 真实文本的信噪比 | 记录偏差、操作化映射未经测试 | 待CTEXT key |
| 模型不可识别性 | CRITIQUE.md W4: 乘性交互+噪声观测 | SBC失败已预警 |
| HMC/离散潜在不兼容 | 计划中的Bernoulli C[t]无法采样 | 已规避，待解决 |
| 理论烘烤赛null结果不祥 | 5理论T=80不可区分 | 需真实数据 |

### 最小路径到真实数据

```
STAGE A (1-2天)          STAGE B (2-3周)        STAGE C (1-2周)
关键词计数               SikuBERT管道            全24史
  CTEXT + 字典匹配   →   事件提取 + KG   →     12朝代模型
  Go/No-Go标准:            Go/No-Go标准:         完全消融验证
  γ∈[0.001,0.01]?         ΔWAIC > 4?           
  ρ > 0.5?                over keyword baseline?
```

---

## 后续Agent任务指南

### 下一个Agent应该做什么?

1. **修复S2卡死的v2_fixed** — 杀PID 35494, 加 `init_to_median`, 设 `CUDA_VISIBLE_DEVICES=1`, 重启
2. **完成S1队列** — 等 T6+SBC → ralph2.py → 多链版
3. **跑关键词探针** — 在 S2 上运行 `scripts/keyword_first_contact.py` 看真实输出
4. **更新SBC** — 宽先验 (LogNormal(0,2)), 500/500 samples, 2链
5. **文档同步** — 将远程结果拉回本地

### 关键文件位置

| 文件 | 位置 |
|:-----|:------|
| 主实验 (S1) | `/root/fch/experiment_v2.py` |
| 多链版 (S2) | `/root/fch/experiment_v2_fixed.py` |
| 队列S1 | `/root/fch/queue_s1.sh` |
| 看门狗S2 | `/root/Formalized-Chinese-History/watchdog_s2.sh` |
| 关键词探针 | `/root/Formalized-Chinese-History/scripts/keyword_first_contact.py` |
| 理论烘烤赛结果 | `/root/fch/theory_bakeoff_results.json` |
| 当前Session上下文 | `results/SESSION_CONTEXT.md` |
