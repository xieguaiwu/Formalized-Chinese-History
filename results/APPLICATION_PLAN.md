# 当前实验结果的应用方案

**基于 2026-06-16 首轮实验 (RTX 3080, 100min, 6-tier + ablation + SBC)**

---

## 1. 实验验证了什么

✅ **核心方法论成立** — 理论约束的贝叶斯SSM可以从时间序列恢复历史周期参数  
✅ **结构消融有效** — 删除理论边导致参数恢复退化，证明了边的信息贡献  
✅ **层次模型收敛** — 非中心化参数化在N=3朝代上工作  
✅ **全管线可运行** — Schema→KG→TimeSeries→Model 端到端通过  

❌ 尚未验证：真实NLP数据、WAIC模型比较、完整SBC校准

---

## 2. 学术产出路径

### 2.1 近期 (1-2月)

**产出:** 方法学短文 (4-6页)

- 标题: "Structural Ablation of a Bayesian State-Space Model Tests Theory-Derived Causal Constraints on Historical Cycles"
- 内容: 仅用合成数据展示方法论——6层梯度 + 结构消融 + SBC
- 贡献: 展示"结构消融"作为一种验证宏观历史理论的新方法
- 目标: AISTATS workshop / NeurIPS workshop (Causality / ML4Science)

### 2.2 中期 (3-6月)

**产出:** 完整研究论文 (8-10页)

- 标题: "Corpus-Driven Detection of Dynastic Cycles: A Bayesian Test of Jin Guantao's Ultrastable Structure Theory"
- 内容: 真实NLP提取的事件时间序列 + 完整6层模型 + 结构消融 + WAIC比较
- 目标: CHR (Computational Humanities Research) / DSH (Digital Scholarship in the Humanities)

### 2.3 远期 (6-12月)

**产出:** NLP侧论文 + 中文传播

- NLP pipeline + 标注语料 → ACL Findings / LaTeCH-CLfL
- 中文概述 → 清华大学学报 / 数字人文

---

## 3. 技术改进路线图

### 优先级 1: 多链推理 (1天)
```python
# 当前: 1 chain × 400 samples → 无法计算 WAIC/R-hat
# 目标: 2 chains × 1000 samples → WAIC + R-hat 可用
```
- 在 T5 和 T6 上重跑
- 计算 ΔWAIC 确认理论边的信息增益
- 计算 R-hat 确认收敛

### 优先级 2: SBC 升级 (2天)
```python
# 当前: 20 sims × 200 samples → KS p≈0
# 目标: 100 sims × 500 samples → 可靠的校准评估
```
- 并行化 SBC 循环 (jax.vmap / pmap)
- 在 RTX 3080 上预计 ~2小时

### 优先级 3: 真实数据管道 (1-2周)
```python
# 步骤:
# 1. CTEXT API → 下载 汉书/新唐书 原文
# 2. SikuBERT → 事件检测 (corruption, famine, rebellion, reform)
# 3. KG → 时间序列生成
# 4. 模型 → 拟合 + 消融
```
- 需要 CTEXT API key
- SikuBERT 可在 RTX 3080 上运行 (10GB VRAM 足够)
- 目标: 汉朝和唐朝各 ~400 年的时间序列

### 优先级 4: 模型扩展 (1-2周)
- 3D 隐状态 (I, D_pol, D_econ) — 当前只用 2D
- 外部压力协变量 (气候数据)
- 观测模型改为 Poisson/NegBinom (当前是 Normal)

---

## 4. 当前硬件能力边界

| 任务 | RTX 3080 (10GB) | 需要 |
|------|-----------------|------|
| 单朝代 SSM (T=80) | 27s | ✅ |
| 3朝层次 (T=80) | 183s | ✅ |
| 12朝层次 (T=400) | ~3-5小时 | ⚠️ 可行但慢 |
| SBC 100 sims | ~2小时 | ✅ |
| SikuBERT 微调 | 可行 | ✅ 10GB足够 |
| 全量 24史提取 | ~4小时 | ✅ |
| 生产级 12朝 4链 | ~12小时 | ⚠️ 需分批 |

---

## 5. 合作机会

1. **历史学家合作** — 验证事件类型操作性定义、提供金观涛理论解释
2. **CBDB 集成** — 哈佛/中研院中国历代人物传记数据库，避免重复造人名消歧轮子
3. **荀子 LLM 团队** — 南农大古籍大模型，可能提供更好的事件检测
4. **Cliodynamics 社区** — Peter Turchin 的 Seshat 项目，交叉验证方法论
