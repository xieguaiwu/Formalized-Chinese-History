# Progress

## Status
✅ **Ralph Loop 4/25 + Macro Phase 0.5 理论编码** (2026-08-11)

---

## 2026-08-11: Macro 多模型扩展 — 理论编码 + 合成验证完成 (E1-E6)

### 新增（15 个文件，~800 行）
- [x] `fch/model/macro_dynamics.py` — 6 理论确定性动力学（sim_allen/kaldor/pasinetti/sraffa/yang/marx）
- [x] `macro/models/allen_ssm.py` — Allen 消融 4 变体（Translog/Kalecki/CD/sY）
- [x] `macro/models/{kaldor, pasinetti, sraffa, yang, marx}_ssm.py` — 5 新理论 SSM + 恢复测试
- [x] `macro/models/common.py` — 共享 run_mcmc（SIGALRM 超时）+ 真 WAIC
- [x] `macro/data/allen_uk.py` — Allen (2009) 论文锚点重建 1760-1913
- [x] `macro/data/multinational.py` — PWT/KOF/Maddison 面板 + 合成回退
- [x] `macro/ensemble/{bma, rolling_eval, disagreement}.py` — 集成系统
- [x] `macro/run_macro_experiments.py` — E1-E6 运行器
- [x] `tests/test_macro/` — 23 测试（总计 75 全过）

### 关键结果（在 gpu36 远程执行，656s）
- **E1**: Allen vs Solow ΔWAIC = −431 达标；σ_KL 95% CI [0.06, 0.18] 排除 1
- **E5**: γ_tech [0.0139, 0.0164] > 0 → Marx FROP 支持
- **E4**: Yang τ₁/τ₂ 恢复 PASS；E2/E3/E6 合成预跑（真实面板待替换）
- **UK 重建**: w 1770-1840 +23%（pause）vs 1840-1913 +179%；φ_K 0.10→0.32→0.27

### 数据/结果
- `macro/results/macro_e1_e6.json` — 全部实验输出
- `results/allen_uk_replication.json` / `_remote.json` — E1 详细结果
- 服务器: gpu36 (<SERVER_IP_REDACTED>:10212) 已部署 + .venv-macro 环境

### 下一步（真实数据阶段）
- [ ] PWT 10.01 下载验证（multinational.py 下载器已就绪）
- [ ] UK 锚点数据跑 E1 真实 MCMC（allen_uk.py 已就绪）
- [ ] 层次化多国模型 + 10 年回测

---

## 已创建的文件 (2026-07-05)

### 核心文档
- [x] `CONTRIBUTING.md` — 中英双语的贡献者指南
- [x] `ROADMAP.md` — 公开路线图（Phase 0-6）
- [x] `BLOG_POST.md` — 项目宣传博文（中英双语）

### GitHub 基础设施
- [x] `.github/ISSUE_TEMPLATE/bug_report.md`
- [x] `.github/ISSUE_TEMPLATE/feature_request.md`
- [x] `.github/ISSUE_TEMPLATE/research_contribution.md`
- [x] `.github/ISSUE_TEMPLATE/config.yml`
- [x] `.github/workflows/ci.yml` — GitHub Actions (ruff + mypy + pytest)
- [x] `.github/CODEOWNERS` — 模块所有权
- [x] GitHub Labels: `nlp`, `bayesian-model`, `knowledge-graph`, `data`, `annotation`, `research`, `theory`, `infrastructure`

### Good First Issues
- [x] #1: CLI `fch nlp extract` 命令
- [x] #2: Docker Compose Neo4j 配置
- [x] #3: hypothesis 属性测试 for dynamics.py
- [x] #4: 可视化 notebook for NGA 预测结果
- [x] #5: pre-commit 配置
- [x] #6: CHED 72 事件类型 → 理论变量映射
- [x] #7: 24 史年号↔公元年份映射表

### 待办
- [ ] 转为公开仓库
- [ ] 在知乎/Twitter 发布项目宣传
- [ ] 寻找第一个外部贡献者
- [ ] 补充更多 Good First Issues

---

## 2026-07-24: Macro Multi-Model Extension Spec

- [x] `specs/MACRO_MULTI_MODEL_PREDICTION.md` — 完整设计文档（40KB）
  - 6 个新理论的形式化方案（Allen, Kaldor, Pasinetti, Sraffa, Yang, Marx）
  - 多国面板数据管道设计（PWT + WID + Maddison + KOF）
  - 层次贝叶斯跨国 SSM 架构
  - 结构性消融实验矩阵（6 个实验）
  - 多理论集成预测系统（BMA + 动态权重 + 分歧预警）
- [x] `ROADMAP.md` — 增加 Phase 0.5: Macro-Economics Theory Extension
