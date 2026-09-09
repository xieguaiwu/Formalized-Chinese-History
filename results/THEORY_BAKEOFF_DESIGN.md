# 宏观历史理论的可计算编码

## 从「国家为什么崩溃」到贝叶斯状态空间模型

**日期:** 2026-06-16 | **作者:** Prometheus (Strategic Planner)

---

## 1. 核心命题

> 如果两种宏观历史理论对「社会为何崩溃」给出了不同的因果解释，那么它们在贝叶斯状态空间模型中应该对应**不同的转移方程**。如果这些转移方程生成可区分的时序模式，我们就可以用 WAIC/LOO 做**数据驱动的理论选择**。

---

## 2. 五理论对比编码

### 2.1 金观涛：超稳定结构 (基准)

| 变量 | 含义 | 转移方程 |
|------|------|----------|
| I[t] | 一体化程度 (integration) | **I[t+1] = I[t] × (1 − γ × D[t])** |
| D[t] | 无组织力量 (disorganizing force) | **D[t+1] = D[t] + α×(1−I[t]) − ρ×D[t]×repair** |

**关键因果边：** D→I 衰减 (P1), repair→D 重置 (P5)  
**可观测代理：** 腐败率 ∝ D, 改革频率 ∝ I, 叛乱率 ∝ D/I  
**唯一特征：** 修复事件（repair）是核心参数，控制王朝建立时的系统重置幅度

---

### 2.2 Acemoglu & Robinson：攫取性制度衰败 (《国家为什么会失败》, 2012)

| 变量 | 含义 | 转移方程 |
|------|------|----------|
| E[t] | 攫取性程度 (extractive capacity) | **E[t+1] = E[t] + α×(1−Q[t]) − β×E[t]×repair** |
| Q[t] | 制度质量 (institutional quality) | **Q[t+1] = Q[t] − δ×E[t] + θ×(1−Q[t])×repair** |

**关键因果边：** E→Q 衰减（攫取侵蚀制度）, repair→{E,Q} 双重重置（改革/革命建立包容性制度）  
**可观测代理：** 精英垄断程度 ∝ E, 社会流动性 ∝ Q, 崩溃风险 ∝ E/Q  
**与金观涛的结构差异：**
- 金的 D→I 是单一方向衰减；Acemoglu 的 E→Q 且 repair 同时重置两个变量
- Acemoglu 强调制度类型（extractive vs inclusive）是关键变量；金强调一体化/无组织力的平衡
- Acemoglu 的 repair 机制是「创造性破坏」（Schumpeter），而金是「修复机制」

**原始命题：**
> "Extractive political institutions concentrate power in the hands of a narrow elite and place few constraints on the exercise of this power. Extractive economic institutions then structure the economy to extract resources from the many by the few." (Acemoglu & Robinson, 2012, p.81)

---

### 2.3 Ibn Khaldun：阿萨比亚周期 (《历史绪论》, 1377)

| 变量 | 含义 | 转移方程 |
|------|------|----------|
| A[t] | 阿萨比亚 (团体凝聚力) | **A[t+1] = A[t] − λ×L[t] + μ×(1−A[t])×repair** |
| L[t] | 奢侈/繁荣程度 | **L[t+1] = L[t] + β×(1−A[t]) − γ×L[t]×repair** |

**关键因果边：** L→A 衰减（奢侈腐蚀凝聚力）, repair→{A,L} 双重重置（新征服重建团结）  
**可观测代理：** 族群冲突率 ∝ 1/A, 奢侈消费/腐败 ∝ L, 王朝脆弱性 ∝ L/A  
**与金观涛的结构差异：**
- 金强调「意识形态一体化」的维持与腐蚀；Khaldun 强调「自然代际衰减」（3-4代必然）
- Khaldun 的周期是必然的（生物-社会规律），金允许参数调整延长周期
- Khaldun 的驱动力是「奢侈」（经济繁荣的副产品），金是「无组织力量」（制度的自然熵增）

**原始命题：**
> "王朝一般延续三代。第一代保持沙漠性格的粗犷与团结；第二代在享乐中部分堕落；第三代完全丧失沙漠品德，王朝随之灭亡。" (Ibn Khaldun, 《历史绪论》第二卷)

---

### 2.4 Peter Turchin：结构-人口动力学 (《Historical Dynamics》, 2003; 《Secular Cycles》, 2009)

| 变量 | 含义 | 转移方程 |
|------|------|----------|
| P[t] | 精英过剩程度 (elite overproduction) | **P[t+1] = P[t] + ε×F[t] − ζ×P[t]×repair** |
| F[t] | 国家财政健康 (fiscal health) | **F[t+1] = F[t] − η×P[t] + κ×(1−F[t])×repair** |

**关键因果边：** F→P 增长（财政好→精英职位多→精英膨胀）, P→F 衰减（精英竞争→财政恶化）  
**可观测代理：** 精英内部冲突 ∝ P, 国家税收能力 ∝ F, 社会政治不稳定性 ∝ P/F  
**与金观涛的结构差异：**
- 金的核心动力是「一体化衰减→无组织力量增长」的单向反馈；Turchin 是双向循环——精英增长恶化财政，财政恶化加剧竞争
- Turchin 的理论有明确的人口学基础（代际更替约25年、人口增长曲线），金基于系统论
- 两个理论都预测 ~250-300 年周期，但机制不同

**原始命题：**
> "Secular cycles are driven by the interaction between population dynamics and the sociopolitical structures of agrarian states. Elite overproduction is the primary driver of sociopolitical instability." (Turchin & Nefedov, 2009)

---

### 2.5 控制论/系统论：反馈侵蚀崩溃

| 变量 | 含义 | 转移方程 |
|------|------|----------|
| S[t] | 系统偏离度 (deviation from equilibrium) | **S[t+1] = S[t] + φ×S[t] − N[t]×S[t] + 噪声** |
| N[t] | 负反馈强度 (homeostatic capacity) | **N[t+1] = N[t] − ε + ω×(1−N[t])×repair** |

**关键因果边：** 正反馈放大偏离 (φ>0), 负反馈抑制偏离 (N), repair 重校准  
**可观测代理：** 政策波动幅度 ∝ |S|, 制度弹性 ∝ N, 系统性风险 ∝ |S|/N  
**与金观涛的结构差异：**
- 金和金观涛本身就有控制论血统！金在《兴盛与危机》中明确引用控制论和系统论
- 控制论模型的区别在于：它不预设「无组织力量是唯一不稳定源」——任何正反馈回路（精英竞争、外部冲击、气候变化）都可以被编码为不同的 amplification 项
- 控制论版本是最通用的——其他四个理论都可以看作是控制论框架的特例

**理论渊源：**
- Norbert Wiener (1948): 《控制论》— 反馈、稳态、通信
- Stafford Beer (1972): 《Brain of the Firm》— 可行系统模型
- Jay Forrester (1961): 《Industrial Dynamics》— 系统动力学
- 金观涛本人（1984）：《兴盛与危机》— 将控制论应用于中国历史分析

---

## 3. 可区分性分析

### 3.1 理论可区分性矩阵

|  | Jin | Acemoglu | Khaldun | Turchin | Cybernetic |
|--|-----|----------|---------|---------|------------|
| **Jin** | — | 中等 | 低 | 低 | **极低**（同源） |
| **Acemoglu** | 中等 | — | 中等 | 中等 | 中等 |
| **Khaldun** | 低 | 中等 | — | 中等 | 低 |
| **Turchin** | 低 | 中等 | 中等 | — | 低 |
| **Cybernetic** | **极低** | 中等 | 低 | 低 | — |

**预判：**
- Jin ↔ Cybernetic 几乎不可区分——因为金的理论本身就是控制论框架在历史学中的应用
- Jin ↔ Khaldun 可能可区分——如果 Khaldun 的「代际衰减」是线性而 Jin 的「反馈侵蚀」是非线性的
- Jin ↔ Acemoglu 应该可区分——如果 Acemoglu 的「双变量重置」结构特征足够明显

### 3.2 不可区分性假设

**如果所有理论在该数据分辨率下不可区分，这是一个有价值的负面结果：** 它意味着 80 年的单维度观测时间序列不足以区分因果方向——理论选择需要更丰富的数据（如多维度观测、制度质量调查、精英网络分析）。

---

## 4. 实验设计

### 4.1 交叉拟合协议

```
for 每个理论 T_gen in {Jin, Acemoglu, Khaldun, Turchin, Cybernetic}:
    用 T_gen 的生成模型产生合成数据 D(T_gen)
    for 每个理论 T_fit in {同上}:
        用 T_fit 的推断模型拟合 D(T_gen)
        记录 MSE(拟合)
    native_wins = (MSE(T_gen) < MSE(T_other) for all T_other)
```

### 4.2 预期结果

| 情形 | 含义 | 后续行动 |
|------|------|---------|
| Native 在所有 5 个理论中获胜 | ✅ 理论在合成数据上可区分 | WAIC 可用于真实数据上的理论选择 |
| 部分 Native 获胜 | ⚠️ 部分理论观测等价 | 区分不可区分的理论需要更丰富的观测 |
| 0/5 Native 获胜 | ❌ 模型/数据不足以区分任何理论 | 增加观测维度或时间步长 |

### 4.3 区分能力梯度

如果简单交叉拟合无法区分，增加以下诊断层次：

| 层次 | 方法 | 区分什么 |
|------|------|---------|
| L1: 拟合优度 | MSE/WAIC | 哪个模型拟合相同数据更好 |
| L2: 参数可识别性 | SBC | 哪个模型的参数可以从数据中恢复 |
| L3: 结构消融 | 删边降级 | 哪个理论边携带不可替代的信号 |
| L4: 预测外推 | 前向模拟 | 哪个模型的轨迹预测更稳健 |
| L5: 干预响应 | repair 参数操纵 | 哪个模型对相同干预产生不同响应 |

---

## 5. 参考文献

1. Acemoglu, D. & Robinson, J.A. (2012). *Why Nations Fail: The Origins of Power, Prosperity, and Poverty*. Crown. [中译: 《国家为什么会失败》, 2015]
2. Ibn Khaldun. (1377). *Muqaddimah* (《历史绪论》). [英译: Rosenthal, 1958; 中译: 宁夏人民出版社, 2015]
3. Turchin, P. (2003). *Historical Dynamics: Why States Rise and Fall*. Princeton University Press.
4. Turchin, P. & Nefedov, S.A. (2009). *Secular Cycles*. Princeton University Press.
5. 金观涛, 刘青峰. (1984/2011). 《兴盛与危机：论中国社会超稳定结构》. 香港中文大学出版社.
6. Wiener, N. (1948). *Cybernetics: Or Control and Communication in the Animal and the Machine*. MIT Press.
7. Beer, S. (1972). *Brain of the Firm*. Allen Lane.
8. Forrester, J.W. (1961). *Industrial Dynamics*. MIT Press.
9. Goldstone, J.A. (1991). *Revolution and Rebellion in the Early Modern World*. UC Press.
10. Olson, M. (1982). *The Rise and Decline of Nations*. Yale University Press.
