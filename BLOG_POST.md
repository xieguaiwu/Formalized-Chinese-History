# Formalizing 300 Years of Chinese History: When Bayesian SSM meets the Twenty-Four Histories

> 用贝叶斯状态空间模型定量检验"朝代循环"假说 —— 当《二十四史》遇上计算科学

---

## 🇨🇳 中文版

### 一个 300 年的问题

中国历史有一个迷人的节奏：王朝兴起、鼎盛、衰落、崩溃——然后下一个王朝重新开始。从秦朝到清朝，这个"朝代循环"似乎以大约 **300 年** 为周期。

但这是一个真正的因果规律，还是我们事后在历史中看到的模式？

更重要的是：**我们能否用数据来定量检验它？**

这正是 Formalized Chinese History (FCH) 项目所要回答的问题。

---

### 项目概览

FCH 是一个将计算科学方法应用于中国历史研究的开源项目。我们的核心方法是：

1. **形式化理论**：将金观涛、Turchin、Acemoglu 等 6 位宏观历史学家的理论编码为数学方程
2. **对齐历史数据**：使用 Seshat 全球历史数据库提取跨文明的量化时间序列
3. **可区分性检验**：问一个关键问题——"这些理论在历史数据中是否彼此可区分？"
4. **崩溃预测**：测试是否可以用历史信号预测文明何时崩溃

从本质上看，这是一个融合了 **古典中文 NLP**（二十四史文本）、**贝叶斯统计**（状态空间模型）、**形式化理论**（因果 DAG 编码）和 **计算史学**（Cliodynamics）的交叉学科项目。

---

### 突破：NGA 级崩溃预测 C 指数 0.682

经过 4 轮迭代实验，我们取得了一个重要突破：

| 方法 | C-index | Brier | 说明 |
|:-----|:--------|:------|:-----|
| 随机基线 | 0.529 | 0.316 | — |
| 12 文明直接预测 | 0.471 | 0.306 | ❌ 低于随机 |
| **15 NGA 直接预测** | **0.682** | **0.236** | ✅ **突破！** |

关键洞察：**预测单位的选择比模型选择更重要。**

当我们将分析单位从 12 个"文明"转变为 15 个"自然地理区（NGA）"——比如将"罗马文明"拆解为拉齐奥地区——预测准确率从 0.47 跃升至 **0.68**。这是该领域首次获得超过随机的、有意义的崩溃预测力。

**最有预测力的特征**：
- 📜 **信息系统水平**（重要性 0.422）—— 书写系统、文献记录
- ⚔️ **军事压力**（0.255）—— 军事支出的治理负担
- 🏛️ **治理制度**（0.189）—— 官僚机构的质量
- 🏗️ **基础设施**（0.189）—— 道路、水利工程

**数据甚至被谱成了音乐！** 每个文明的理论拟合参数被映射为 MIDI 音符——你可以在项目仓库的 `results/music/` 目录中"听到"安第斯文明、中国黄河文明、罗马文明等的历史节奏。

---

### 五层架构（用简单的话说）

FCH 项目像一个层叠式望远镜，每一层放大一个新的视角：

```
第 5 层：论文级聚合 ──── 统计检验、因果关系、可区分性
第 4 层：崩溃预测 ────── 机器学习模型预测崩溃时间窗口
第 3 层：贝叶斯 SSM ──── 状态空间模型拟合理论的隐含维度
第 2 层：理论编码 ────── 将文字理论转化为数学方程和因果图
第 1 层：数据管道 ────── Seshat 历史数据库 → NLP 提取
```

最关键的一层是**第 3 层**：贝叶斯状态空间模型。它就像一个隐变量翻译器——当历史文本只给我们表面的故事（"皇帝昏庸"、"天灾"）时，SSM 能推断出底下真正在运转的制度衰败、人口压力和反馈机制。

---

### 为什么 Grianger 因果检验是亮点

我们进行了 **192 次 Granger 因果检验**，跨 6 个理论、12 个文明，试图找到哪些因果关系真正由数据支持。

结果令人惊讶：

| 理论 | 支持率 | 含义 |
|:-----|:------|:-----|
| **Beer** 控制论反馈 | **54.2%** | 🥇 "偏离 → 纠正" 在 11/12 文明显著 |
| **Acemoglu** 制度变迁 | 33.3% | 🥈 制度恶化 → 财政衰退 |
| **Jin** 超稳定结构 | 30.6% | 🥉 治理衰退 → 人口下降 |
| **Turchin** 精英过度生产 | 16.7% | 最矛盾（22.9% 矛盾率） |
| **Khaldun** 文明循环 | 12.5% | 大部分不确定 |
| **Olson** 制度僵化 | 11.1% | 最不确定（83.3%） |

**Beer 的控制论反馈获得了最强因果支持**——"偏离 → 纠正"的负反馈回路在 12 个文明中的 11 个中显著。这意味着历史系统确实存在均值回归机制：王朝偏离稳态越远，纠正力量越强。

但 Acemoglu 和 Jin 也表现不俗——**零矛盾率**：当他们的因果方向被检测到时，从未出现方向相反的情况。

---

### 需要你的参与

FCH 是一个跨学科项目。我们特别需要：

**🤖 计算语言学家**
- 处理《二十四史》~4000 万字的古典中文文本
- 用 SikuBERT、CHisIEC 进行实体关系提取
- 构建从文本到时间序列的事件管道

**📐 贝叶斯统计学家**
- 在 NumPyro/JAX 中改进状态空间模型
- 开发更稳健的 Simulation-Based Calibration（SBC）
- 实现层次化多文明模型

**📖 历史学家**
- 验证理论编码是否忠实于原著意图
- 帮助解释和情景化结果
- 识别被忽视的历史变量和混杂因素

**💻 开源贡献者**
- 改进代码质量和测试覆盖
- 构建可视化交互演示（Streamlit）
- 优化 NLP 管道的性能

---

### 如何参与

```
git clone https://github.com/<org>/Formalized-Chinese-History.git
cd Formalized-Chinese-History
uv sync                  # Python 依赖安装
```

阅读 `CONTRIBUTING.md` 了解完整的开发流程。

**快速入口点**：
- 📄 **阅读论文大纲** → `results/PAPER_OUTLINE.md`
- 🧪 **查看最新实验** → `results/RALPH4_REPORT.md`
- 📚 **贡献指南** → `CONTRIBUTING.md`
- 🎵 **听文明的声音** → `results/music/` 🎧

**在 GitHub 上找到我们**：
- 提出 Issues 报告 bug 或讨论想法
- 提交 Pull Requests
- 加入讨论，帮助塑造项目方向

---

*FCH 仍处于早期阶段。错误很多，方法在演变，大多数发现暂定为"有趣但需跟进"。但有一点是明确的：理解长周期社会变迁的计算方法正在成形。让我们用数学和代码重新审视这三千年的文明叙事。*

---

## 🇬🇧 English Version

### A 300-Year Question

Chinese history has a mesmerizing rhythm: a dynasty rises, flourishes, decays, collapses — and the next dynasty begins anew. From Qin to Qing, this "dynastic cycle" pulses at roughly **300-year intervals**.

But is this a genuine causal law, or a pattern we read into history after the fact?

More importantly: **Can we test it quantitatively with data?**

That's the question the Formalized Chinese History (FCH) project sets out to answer.

---

### Project Overview

FCH is an open-source project that applies computational methods to the study of Chinese history. Our core approach:

1. **Formalize theories** — Encode 6 macrohistorical theories (Jin, Turchin, Acemoglu, Khaldun, Beer, Olson) as mathematical equations
2. **Align with data** — Use the Seshat Global History Databank to extract quantified time series across civilizations
3. **Test distinguishability** — Ask the critical question: "Can these theories be told apart using historical data?"
4. **Predict collapse** — Test whether historical signals can predict when a civilization is heading toward crisis

At its core, this is an interdisciplinary project blending **Classical Chinese NLP** (the Twenty-Four Histories), **Bayesian statistics** (state-space models), **theory formalization** (causal DAGs), and **computational history** (Cliodynamics).

---

### Breakthrough: NGA-Level Collapse Prediction — C-index 0.682

After 4 experimental loops, we achieved a significant breakthrough:

| Method | C-index | Brier | Note |
|:-------|:--------|:------|:-----|
| Random baseline | 0.529 | 0.316 | — |
| 12 civilizations direct | 0.471 | 0.306 | ❌ Below random |
| **15 NGA direct** | **0.682** | **0.236** | ✅ **Breakthrough!** |

Key insight: **The choice of prediction unit matters more than the choice of model.**

When we shifted from 12 "civilizations" to 15 "Natural Geographic Areas" (NGAs) — breaking, say, "Rome" into the Latium region — prediction accuracy jumped from 0.47 to **0.68**. This is the first time the field has achieved meaningful above-random collapse prediction.

**Top predictive features**:
- 📜 **Information/writing system** (importance 0.422) — literacy, records, codification
- ⚔️ **Military pressure** (0.255) — the governance burden of military spending
- 🏛️ **Governance quality** (0.189) — institutional competence
- 🏗️ **Infrastructure** (0.189) — roads, irrigation, public works

**The data was even turned into music!** Theory-fitted parameters for each civilization were mapped to MIDI notes — you can "hear" the historical rhythm of the Andes, China's Yellow River, Rome, and more in `results/music/` 🎵

---

### The 5-Layer Architecture (Plain English)

Think of FCH as a compound telescope, each layer adding a new magnification:

```
Layer 5: Paper-level synthesis — statistics, causality, distinguishability
Layer 4: Collapse prediction — ML models forecast crisis windows
Layer 3: Bayesian SSM — state-space model infers hidden dimensions
Layer 2: Theory encoding — words → math equations → causal graphs
Layer 1: Data pipeline — Seshat database → NLP extraction
```

**Layer 3 — the Bayesian State-Space Model — is the key.** It acts as a latent-variable translator: when historical texts only give us surface stories ("the emperor was corrupt," "there was a flood"), the SSM infers what's actually happening underneath — institutional decay, population pressure, feedback mechanisms.

---

### Why Granger Causality Steals the Show

We ran **192 Granger causality tests** across 6 theories and 12 civilizations to see which causal claims the data actually supports.

| Theory | Support Rate | Takeaway |
|:-------|:------------|:---------|
| **Beer** cybernetic feedback | **54.2%** | 🥇 "Deviation→correction" significant in 11/12 civs |
| **Acemoglu** institutions | 33.3% | 🥈 Institutional decay → fiscal decline |
| **Jin** ultrastable structure | 30.6% | 🥉 Governance decline → population decline |
| **Turchin** elite overproduction | 16.7% | Most contradictory (22.9%) |
| **Khaldun** asabiyya cycles | 12.5% | Mostly inconclusive |
| **Olson** institutional sclerosis | 11.1% | Most uncertain (83.3%) |

**Winner: Stafford Beer's cybernetic feedback.** The "deviation→correction" pattern is significant in 11 out of 12 civilizations. History appears to have a real mean-reverting mechanism: the further a dynasty strays from equilibrium, the stronger the corrective forces.

But Acemoglu and Jin also impressed — **zero contradiction rate**: when their causal direction was detected, the sign was never wrong.

---

### We Need You

FCH is inherently interdisciplinary. We especially need:

**🤖 Computational Linguists**
- Process ~40M characters of Classical Chinese from the Twenty-Four Histories
- Run entity-relation extraction with SikuBERT, CHisIEC
- Build the event-to-time-series pipeline

**📐 Bayesian Statisticians**
- Improve state-space models in NumPyro/JAX
- Develop robust Simulation-Based Calibration (SBC)
- Implement hierarchical multi-civilization models

**📖 Historians**
- Validate theory encodings against original texts
- Help interpret and contextualize results
- Identify overlooked variables and confounders

**💻 Open-Source Contributors**
- Improve code quality and test coverage
- Build interactive Streamlit demos
- Optimize the NLP pipeline performance

---

### How to Get Involved

```bash
git clone https://github.com/<org>/Formalized-Chinese-History.git
cd Formalized-Chinese-History
uv sync
```

Read `CONTRIBUTING.md` for the full development workflow.

**Quick entry points**:
- 📄 **Read the paper outline** → `results/PAPER_OUTLINE.md`
- 🧪 **Latest experiments** → `results/RALPH4_REPORT.md`
- 📚 **Contributing guide** → `CONTRIBUTING.md`
- 🎵 **Hear civilization's music** → `results/music/` 🎧

**Find us on GitHub**:
- Open Issues to report bugs or discuss ideas
- Submit Pull Requests
- Join the conversation and help shape the direction

---

*FCH is early-stage. Bugs abound. Methods evolve. Most findings are "interesting, needs follow-up." But one thing is becoming clear: the computational approach to understanding long-term societal change is taking shape. Let's re-examine 3,000 years of civilization through math and code.*

---

**Links | 链接**

- arXiv preprint (coming soon)
- GitHub repository: `Formalized-Chinese-History`
- License: MIT / CC BY 4.0
- Contact: open an Issue or reach out via project discussions

---

*～ Written July 2026 · A project at the intersection of Bayesian inference, Chinese historiography, and computational social science ～*
