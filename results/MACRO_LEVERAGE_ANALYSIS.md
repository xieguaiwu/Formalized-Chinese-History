# 宏观经济学方法对中国历史形式化的量化分析

**生成:** 2026-06-26 | **分析者:** Ultrabrain

---

## 核心问题

FCH 项目已确立：**6种宏观历史理论在单通道观测下结构上不可区分**（T≤200, K=1）。两个隐变量加一个观测通道意味着许多不同的因果结构产生相同的观测序列。

**宏观经济学自 Sargent (1976) 以来一直在处理完全相同的可识别性问题**，并已开发出成熟的多通道识别工具包。

---

## 六种方法按3个月可行性排序

### 🟢 高可行性（3个月内可完成）

#### B. 多通道 VAR/SVAR — **首选推荐**

单通道烘烤赛失败是因为 K=1。一个 K=8 时间序列的 VAR 提供 K(K+1)/2 = 36 个独立协方差元素。不同理论预测不同的跨通道协方差结构。

**方法：**
- 扩展现有的 NumPyro SSM 到 K-通道观测模型（~400行）
- 构建 8 维时间序列：叛乱频率、改革事件、粮价、税率、精英更替、气候代理、外部压力、继承危机
- Granger 因果检验直接区分理论（`无组织力量→一体化` vs `精英过剩→财政健康`）

**关键实验：** 运行多通道理论烘烤赛 — 如果原生胜率从 1/5 (20%) 提高到 ≥4/6 (67%)，可识别性障碍即被打破。

#### F. MIDAS / 现在预测（Nowcasting）

项目的 NLP 管道产生点事件数据，时间间隔不规则。MIDAS 提供一种原则性的方法，以频率特定的权重将事件最优地聚合到规则时间序列中。

**关键假设：** 时间事件的轮廓（突发性、聚集性）包含超越年度计数的预测信息。

**实现：** ~200 行 Python，1 周内在合成数据上验证。

---

### 🟡 中等可行性

#### A. 历史国民账户

在 ~2 周内在合成数据上原型增长核算。但产生可发表的真实数据 GDP 估计需要档案工作和历史学家合作，远超 3 个月。

#### D. 增长诊断

在 HRV 框架下对 6 种理论进行定性分类，使用二手资料可在 4-6 周内完成。适合作为更大论文的框架/引言部分。

#### E. 合成控制

重新框架化为外生冲击分析（安史之乱、占城稻引进）而非内生崩溃。因果识别更清晰。在合成数据上约 3 周可完成。

---

### 🔴 低可行性（用于估计）

#### C. 王朝 DSGE

写下模型（~3周）和校准（~2周）是可行的，但让 MCMC 在只有 3-5 个可观测时间序列的情况下收敛于 15-25 个参数是一个严峻挑战。

DSGE 更适合作为"理论机器"来生成可检验的跨方程约束，而不是直接可估计的模型。

---

## 综合：多通道研究计划

这些方法形成一个管道：

```
  1. MIDAS (F) → 将不规则事件聚合为 K 个平衡年度序列
  2. 多通道 BVAR (B) → 核心可识别性检验；IRF + Granger 因果
  3. 王朝 DSGE (C) → 校准的结构模型作为理论机器
  4. 结构性消融 → 哪些理论边在多通道数据中幸存？
  5. SCM + 增长诊断 (E+D) → 置于历史叙事中
```

**宏观轨道整合：** 使用 `macro/`（FRED 数据上的 DSGE 消融）在真实数据上验证消融方法论，然后将已验证的方法论转移到多通道历史领域。这是应对循环性批评的最强防御。

---

## 猜想：可识别性阈值

对于 M 个隐变量和 K 个观测通道，理论可区分当且仅当 **K ≥ M+1** 且通道对不同隐维度具有独特的敏感性模式。

对于 FCH：M=2 (I, D) → **K ≥ 3 可能就足够了**。

关键实验测试 K=8 通道在现实噪声下是否最终区分了 6 种理论。

---

## 具体实现路线图

### 第 1 周：多通道合成数据
- 扩展 SSM 到 8-通道观测模型
- 为每种理论生成多通道合成数据
- 验证：K 从 1 增加到 8 时理论区分率如何变化

### 第 2 周：MIDAS 聚合
- 实现 MIDAS 回归进行事件聚合
- 测试不同加权方案（等权、指数衰减、频率匹配）

### 第 3-4 周：BVAR 估计
- 实现贝叶斯 VAR 估计
- Granger 因果检验
- 脉冲响应分析

### 第 5-6 周：结构性消融迁移
- 将 `macro/` 的消融框架应用于多通道历史 SSM
- 运行完整的理论烘烤赛（8-通道版）
- 比较单通道与多通道的区分率

### 第 7-8 周：论文写作
- 框架：方法论迁移论文
- 核心发现：K 通道观测打破了 K=1 时的不可区分性
- 目标：CHR 或计算经济学研讨会

---

## 关键参考文献

1. Sargent, T. J. (1976). The observational equivalence of natural and unnatural rate theories of macroeconomics. *Journal of Political Economy*.
2. Sims, C. A. (1980). Macroeconomics and reality. *Econometrica*.
3. Smets, F., & Wouters, R. (2007). Shocks and frictions in US business cycles. *American Economic Review*.
4. Chen, Q., et al. (2020). A MIDAS approach to nowcasting Chinese GDP. *Journal of Forecasting*.
5. Broadberry, S., et al. (2018). *British Economic Growth, 1270–1870*. Cambridge University Press.
6. Abadie, A., et al. (2010). Synthetic control methods for comparative case studies. *JASA*.
7. Turchin, P. (2020). Seshat Global History Databank methodology. *PLoS ONE*.
8. Hausmann, R., Rodrik, D., & Velasco, A. (2005). Growth diagnostics. *Harvard CID*.
9. Jin, G. (金观涛) & Liu, Q. (刘青峰). (1984). *兴盛与危机*.
10. Maddison, A. (2007). *Contours of the World Economy, 1–2030 AD*. Oxford University Press.
