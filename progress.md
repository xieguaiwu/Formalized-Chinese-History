# Progress

## Status
✅ **Ralph Loop 1/25** — 协作基础设施搭建完成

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
