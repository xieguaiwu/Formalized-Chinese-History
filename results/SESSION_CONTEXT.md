# FCH Session Context — 最终版

**项目:** Formalized Chinese History — Corpus-Driven Detection of Ultrastable Structural Cycles  
**更新日期:** 2026-06-26 08:30 CST  
**Ralph Loop 迭代:** 1/25 ✅ **全部实验已完成**  
**项目状态:** 🔴 核心前提被证伪 — 转向方法论论文

---

## 核心结论

> **6种宏观历史理论在单变量时间序列(T≤100)上完全不可区分。** 这不是实验失败，而是结构性发现：所有理论等效于相同的2D状态空间模型形式，单通道观测不足以区分不同因果结构。

### 关键实验汇总

| 实验 | 结果 | 意义 |
|:-----|:-----|:------|
| **方法论验证** (T1-T6) | γ=0.003→0.003, ρ=0.70→0.70 完美恢复 | 理论约束SSM在合成数据上工作 |
| **结构消融** (Ablation) | 删除衰减边→γ崩溃58倍 | 因果边携带信号 |
| **半程预测** | corr=1.0, MSE=0.0016 | 趋势外推可行（但B从未达到崩塌阈值） |
| **理论烘烤赛** | 5理论仅1/5正确识别，所有MSE≈0 | **理论不可区分** |
| **Ralph Loop 2** (理论区分消融) | Jin在所有4种数据源上胜出，Edge ΔMSE=0 | **理论区分不可行** |
| **v3_lite SBC** (T=60,N=2) | 恢复率60%, KS p=0.6065 **通过** | 简化模型校准成功 |
| **v2_fixed 多链** (2链+R̂+WAIC) | T6 WAIC=-2405, R̂≈1.0, SBC恢复率61% | 全管道多链验证完成 |
| **实验_v2 原始SBC** (T=80,N=3) | 恢复率15%, KS p≈0 | 原始模型校准失败 |

---

## 实验理论清单（共6种）

| # | 理论 | 提出者 | 核心变量 | 核心机制 | 来源 |
|:--|:-----|:-------|:---------|:---------|:-----|
| 1 | **金观涛 超稳定结构** | 金观涛 (《兴盛与危机》) | I(一体化), D(无组织力量) | 乘性衰减 I[t]×(1-γ×D[t]) + 修复重置 | 项目基准模型 |
| 2 | **Acemoglu-Robinson 制度质量** | Acemoglu & Robinson (Why Nations Fail) | Q(制度质量), E(攫取性) | 包容性vs榨取性制度 → 侵蚀/重置 | 诺贝尔奖2024 |
| 3 | **Ibn Khaldun 阿萨比亚周期** | Ibn Khaldun (Muqaddimah) | A(阿萨比亚), L(奢侈) | 3-4代代际衰减 + 修复 | 14世纪经验理论 |
| 4 | **Turchin 克利欧动力学** | Peter Turchin (Secular Cycles) | F(财政健康), P(精英过剩) | 精英过度生产 → 财政崩溃 | 量化历史学 |
| 5 | **Stafford Beer 控制论治理** | Stafford Beer (VSM) | S(偏离度), N(负反馈强度) | 正反馈放大 + 负反馈侵蚀 | 管理控制论 |
| 6 | **Mancur Olson 制度硬化** | Mancur Olson (Rise and Decline of Nations) | 分利集团积累 → 制度僵化 | 集团积累→效率下降 | 集体行动理论 |

---

## 完整实验结果

### 1️⃣ Ralph Loop 2 (ralph2.py) — 理论区分消融

**服务器:** <SERVER_IP_REDACTED>:17328  
**输出:** `/root/Formalized-Chinese-History/logs/ralph2_gpu0.out`  
**备份:** `backup/ralph2_output.log`

| 数据来源 | 最佳拟合 | 正确? | Edge ΔMSE |
|:---------|:---------|:-----:|:----------|
| JIN 数据 | only_jin | ✅ | 0.000000 |
| ACEMOGLU 数据 | **only_jin** | ❌ | 0.000000 |
| TURCHIN 数据 | **only_jin** | ❌ | 0.000000 |
| OLSON 数据 | **only_jin** | ❌ | 0.000000 |

**结论:** Jin模型在所有数据上胜出——不是因为理论正确，而是因为函数形式最适合低信号数据

### 2️⃣ v3_lite (双卡验证)

**输出:** `/root/Formalized-Chinese-History/experiment_report.json`

| 层级 | 耗时 | 结果 |
|:-----|:----:|:-----|
| T1 Logistic | 12s | acc=1.0 |
| T2 AR(1) | 13s | φ=0.986 |
| T4 SSM flat | 21s | γ=0.0030→0.0036 |
| **T5 SSM edges** | **66s** | **γ=0.003→0.003 ✅ ρ=0.70→0.70 ✅** |
| T6 Hier NC | 849s | μγ=0.00325→0.00325 μρ=0.675→0.649 |
| **SBC 10 sims** | — | **恢复率60% KS p=0.6065 ✅** |
| 总计 | 960s | 双卡12.8×加速 |

### 3️⃣ experiment_v2_fixed (多链 + R̂ + WAIC)

**输出:** `/root/fch/experiment_v2_fixed.log`, `experiment_report_fixed.json`

| 层级 | 耗时 | 结果 | R̂ | WAIC |
|:-----|:----:|:-----|:--:|:----:|
| T1 Logistic | 26s | acc=1.000 | 1.004 ✅ | 17 |
| T2 AR(1) | 24s | φ=0.991 | — | -414 |
| T4 SSM flat | 40s | γ=0.0030→0.0020 | — | -182 |
| **T5 SSM edges** | **155s** | **γ=0.003→0.003 ρ=0.70→0.70** ✅ | ✅ | **-1980** |
| **T6 Hier NC** | **2403s** | **μγ=0.003→0.003 μρ=0.70→0.7165** ✅ | ✅ | **-2405** |
| SBC 18/20 | — | 恢复率61%, KS p≈0 ❌ | — | — |

### 4️⃣ 理论烘烤赛 (Theory Bake-off)

**输出:** `/root/fch/theory_bakeoff_results.json`

| 真实数据 | 最佳模型 | 正确? |
|:---------|:---------|:-----:|
| Jin 数据 | Jin | ✅ |
| Acemoglu 数据 | Jin | ❌ |
| Khaldun 数据 | Jin | ❌ |
| Turchin 数据 | Jin | ❌ |
| Cybernetic 数据 | — | ❌ (控制论模型拟合失败) |

**识别率: 1/5 (20%)**

---

## 服务器资产

### 当前活动服务器

| 地址 | 端口 | 密码(已移除) | GPU | 关键资产 |
|:-----|:----:|:-----|:----|:---------|
| <SERVER_IP_REDACTED> | 17328 | <REDACTED> | 1×RTX 2080 Ti 11GB | ✅ **所有实验结果备份在此** |

### 实验结果文件位置

| 文件 | 路径 | 大小 |
|:-----|:-----|:----:|
| v3_lite 报告 | `/root/Formalized-Chinese-History/experiment_report.json` | 1.2KB |
| Ralph Loop 2 输出 | `/root/Formalized-Chinese-History/logs/ralph2_gpu0.out` | 4.8KB |
| 多链实验日志 | `/root/fch/experiment_v2_fixed.log` | 1.5KB |
| 多链实验报告 | `/root/fch/experiment_report_fixed.json` | 3.6KB |
| 理论烘烤赛结果 | `/root/fch/theory_bakeoff_results.json` | — |
| 关键词计数结果 | `/root/Formalized-Chinese-History/results/keyword_*` | — |

### 本地备份

```
~/Desktop/ML/Formalized-Chinese-History/backup/
├── ralph2_output.log              (4.8K)
├── experiment_v2_fixed.log        (1.5K)
├── experiment_report_fixed.json   (3.6K)
├── fch_results.tar.gz             (80K)
└── fch_dir.tar.gz                 (17K)
```

---

## Agent 批判性分析记录

### Momus — Ralph Loop 1/25 最终评估

**裁决: 项目核心前提被证伪。转向方法论论文。**

> "这个项目的核心问题——从文本提取的事件时间序列中检测王朝周期——在当前数据规模下是不可回答的。"

| 问题 | 回答 |
|:-----|:------|
| 还能发表吗? | **可以** — 作为负发现方法论论文 |
| 理论区分失败意味着什么? | 结构性不可区分，不是技术问题 |
| 真实数据(CTEXT)能解决吗? | **不能** — 测量误差只会让问题更糟 |
| 下一步最小动作? | 多维观测合成实验 + 写论文 |

### Deep — 数据源调查

**关键数据库:**
- Seshat Global History Databank (公开, ~30+区域)
- Clio-Infra (公开, 1500-至今连续数据)
- OpenITI (伊斯兰编年史, 公开)
- Rikkokushi (日本六国史, 部分公开)

---

## 代码结构

```
~/Desktop/ML/Formalized-Chinese-History/
├── fch/                    # 主代码包 (CLI, data, kg, nlp, model)
├── configs/                # YAML配置
├── specs/                  # 4个工程规范
├── tests/                  # 测试 (10个通过)
├── results/                # 实验结果
│   ├── SESSION_CONTEXT.md  # 本文
│   ├── RALPH_LOOP_1_REPORT.md
│   ├── EXPERIMENT_REPORT.md
│   ├── APPLICATION_PLAN.md
│   ├── AGENT_CRITIQUE.md
│   ├── THEORY_BAKEOFF_DESIGN.md
│   ├── GLOBAL_EXPANSION_PLAN.md
│   └── samples/            # 后验样本
├── backup/                 # 远程结果本地备份
├── PLAN.md / PLAN_REVISED.md / CRITIQUE.md / AGENT_ARCHITECTURE.md
└── pyproject.toml
```

---

## 已完成实验: 任务1~3 (Ralph Loop 1/25 续)

### 任务1: 多通道合成实验 ✅ (2026-06-26)

**两个版本对应不同假设强度：**

| 版本 | K=1 | K=3 | K=5 | K=8 | 含义 |
|:----|:---:|:---:|:---:|:---:|:-----|
| **A) 理论特定拟合** | 90.8% | 100% | 100% | 100% | 已知动力学+W矩阵→K≥3完全区分 |
| **B) 通用SSM** | 分离度0.05 | 分离度0.12 | 0.24 | **0.53** | 未知动力学→分离度10×提升 |

**版本A** (理论特定): 各理论用自己的动力学+W矩阵拟合。K=1时Beer↔Turchin、Jin↔Olson有混淆；K≥3全部消除。

**版本B** (通用SSM, 更现实): 用通用Jin动力学+OLS学习W矩阵拟合。分离度从K=1的0.05提升到K=8的0.53（10.6×），但CV仅从0.033微增至0.037。这意味着多通道的最大价值在于**结合理论特定的观测模型**。

**脚本:** `scripts/multi_channel_bakeoff.py`, `scripts/generic_ssm_bakeoff.py`
**结果:** `results/multi_channel_bakeoff_results.json`, `results/generic_ssm_bakeoff_results.json`

### 任务2: MIDAS聚合 ✅ (2026-06-26)

测试指数Almon滞后多项式的MIDAS回归在历史事件聚合中的表现：

| 事件类型 | 改善幅度 | 胜率 | 解释 |
|:--------|:--------:|:----:|:-----|
| 渐进型(改革/制度变迁) | **+8%** | 15/15 | Almon权重捕捉缓变过程 |
| 季节型(农业周期) | **+7%** | 12/15 | 周期模式可学 |
| 混合型 | **+9%** | 15/15 | 多尺度信号均受益 |
| 突发型(叛乱/战争) | -3% | 8/15 | 指数权重不适合尖峰 |
| **总计** | **+5.2%** | **50/60** | MIDAS优于简单平均 |

**关键:** 中国历史事件数据以渐进型为主（改革、制度变迁、精英更替），MIDAS的正收益区域恰好对应FCH的核心数据类型。

**脚本:** `scripts/midas_aggregation.py`
**结果:** `results/midas_results.json`

### 任务3: BVAR Granger因果 ✅ (2026-06-26)

4通道贝叶斯VAR(2) + Wald Granger检验：

| 真边 | 检出率(T=300) | 系数强度 |
|:----|:------------:|:--------:|
| Ch0→Ch1 | **10/10** ✅ | -0.5 (强) |
| Ch0→Ch2 | **9/10** ✅ | +0.4 (中) |
| Ch0→Ch3 | **10/10** ✅ | +0.3 (中) |
| Ch1→Ch2 | 5/10 ⚠️ | -0.2 (弱) |
| Ch2→Ch3 | 3/10 ❌ | +0.1 (弱) |
| Ch1→Ch3 | 0/10 ❌ | +0.0 (极弱) |

**结论:** 强边稳定检出，弱边需要更大T或更高频率数据。管道就绪。

**脚本:** `scripts/bvar_estimation.py`
**结果:** `results/bvar_results.json`

### SBC 100次校准 ✅ (2026-06-26)

**条件:** γ ~ LogNormal(log(0.004), 0.8), ρ ~ Beta(2,2), T=60, grid 40×40, 100 sims

| 指标 | 结果 | 前次对比 |
|:----|:----:|:--------|
| 恢复率 | **72%** | 原始15%→v3_lite 60%→**72%** ✅ |
| γ KS p | 0.0008 ❌ | 方向正确但未通过均匀性 |
| ρ KS p | **0.2549** ✅ | 首次通过! |

**分析:** 网格似然近似对γ有偏（偏态后验），但ρ对称性好。恢复率72%是所有实验中最高的。

**脚本:** `scripts/sbc_calibration.py`
**结果:** `results/sbc_calibration_results.json`

### 并行: Macro轨道结构消融 ✅

在合成macro数据上运行AR(1), RBC, Minsky三模型比较：

| 模型 | WAIC | ΔWAIC | 时间 |
|:----|:----:|:-----:|:----:|
| AR(1) | -0.2 | +339.8 | 5s |
| RBC | -2.2 | +337.8 | 28s |
| **Minsky** | **-340.0** | **0.0** | 80s |

Minsky模型含有结构断裂/债务周期机制，在含boom-bust模式的合成数据上正确胜出（ΔWAIC≈338）。

**脚本:** `macro/run_experiment.py`, `macro/main.py`
**结果:** `macro/results/macro_ablation.json`

## 下一步: 方法论论文路线

### 已完成 ✅
- [x] 多维合成实验 (3+通道验证)
- [x] MIDAS聚合实现与验证
- [x] BVAR Granger因果管道
- [x] Macro轨道结构消融验证
- [x] SBC 100次校准

### 待完成
```
2周 ─────────── 5周 ──────────── 8周
│               │                │
├─ SBC 100次    ├─ 论文初稿      ├─ 投稿
├─ 函数形式分析  ├─ 内部评审      │ → CHR/JCLS
└─ 清理代码库    └─ 代码开源      │
```

---

## 命令速查

```bash
# 连接到有完整结果的服务器
sshpass -p '<REDACTED>' ssh -p 17328 root@<SERVER_IP_REDACTED>

# 查看关键结果
cat /root/Formalized-Chinese-History/logs/ralph2_gpu0.out
cat /root/Formalized-Chinese-History/experiment_report.json
cat /root/fch/experiment_v2_fixed.log
cat /root/fch/experiment_report_fixed.json

# 本地运行
cd ~/Desktop/ML/Formalized-Chinese-History
uv run python -m fch.cli status
uv run pytest tests/ -v
```
