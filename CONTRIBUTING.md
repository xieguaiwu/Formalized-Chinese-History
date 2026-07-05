# 贡献指南 — Contributing Guide

**Formalized Chinese History (FCH)** · Corpus-Driven Detection of Ultrastable Structural Cycles

欢迎！无论你是计算语言学家、贝叶斯统计学家、历史学家、古典中文注释者，还是对计算人文学科感兴趣的开发者——我们感谢你的贡献。本指南将帮助你了解项目结构、开发流程，以及如何有效参与。

Welcome! Whether you are a computational linguist, Bayesian statistician, historian, classical Chinese annotator, or developer interested in digital humanities — we appreciate your contribution. This guide will help you understand the project structure, development workflow, and how to participate effectively.

---

## 1. 项目概览 — Project Overview

FCH 是首个对金观涛《兴盛与危机》超稳定结构理论进行计算形式化与语料驱动验证的研究项目。我们构建了一条完整的流水线：(1) 使用古典汉语 NLP（SikuBERT、CHisIEC、CHED）从二十四史（约 4000 万字）中提取结构化实体-关系-事件三元组；(2) 将这些三元组编译为时间索引知识图谱；(3) 将理论假设编码为 ProbLog 概率逻辑规则；(4) 在 NumPyro 贝叶斯状态空间模型上执行推理，其中理论导出先验与语料导出似然相遇。结果是首个对二十世纪最有影响力的宏观历史理论之一的定量可验证检验——以及将概率推理带入历史文本语料库的通用方法论。

FCH is the first computational formalization and corpus-driven validation of Jin Guantao's *Ultrastable Structure* theory (《兴盛与危机》, 1984). We build an end-to-end pipeline that (1) extracts structured entity-relation-event triples from the Twenty-Four Histories (~40M classical Chinese characters) using classical Chinese NLP (SikuBERT, CHisIEC, CHED); (2) compiles these into a temporally-indexed knowledge graph; (3) encodes theoretical hypotheses as probabilistic logic rules in ProbLog; and (4) performs Bayesian inference over a generative state-space model in NumPyro, where theory-derived priors meet corpus-derived likelihoods. The result is a quantitative, falsifiable test of one of the most influential macro-historical theories — and a general methodology for bringing probabilistic reasoning to historical text corpora.

---

## 2. 行为准则 — Code of Conduct

我们采用 [Contributor Covenant v2.1](https://www.contributor-covenant.org/version/2/1/code_of_conduct/) 作为行为准则。所有参与者——无论是贡献代码、参与讨论还是以其他方式参与——都应遵守准则内容。涉及违反准则的事件请通过 GitHub Issues（标记 `coc`）或直接联系项目维护者。

We adhere to the [Contributor Covenant v2.1](https://www.contributor-covenant.org/version/2/1/code_of_conduct/) as our Code of Conduct. All participants — whether contributing code, engaging in discussions, or participating in any other way — are expected to abide by its terms. Report incidents via GitHub Issues (tagged `coc`) or by contacting the project maintainers directly.

---

## 3. 环境搭建 — Getting Started

### 3.1 前置要求 — Prerequisites

- **Python ≥ 3.11**（`.python-version`: 3.13 recommended）
- **Git**
- **UV**（推荐包管理器，见 [docs.astral.sh/uv](https://docs.astral.sh/uv/)）或 **conda**

### 3.2 克隆仓库 — Clone the Repository

```bash
git clone https://github.com/<org>/Formalized-Chinese-History.git
cd Formalized-Chinese-History
```

### 3.3 使用 UV 创建虚拟环境 — Set Up Virtual Environment (UV)

```bash
# 安装 UV（如尚未安装）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 同步依赖（自动创建 .venv）
uv sync

# 激活虚拟环境
source .venv/bin/activate  # Linux/macOS
# 或 .venv\Scripts\activate  # Windows
```

### 3.4 使用 Conda 创建虚拟环境 — Set Up Virtual Environment (Conda)

```bash
conda create -n fch python=3.13
conda activate fch
pip install -e ".[dev]"
```

### 3.5 可选依赖组 — Optional Dependency Groups

```bash
# NLP 流水线（SikuBERT 微调、事件检测）
uv sync --group nlp

# 贝叶斯建模（NumPyro、ArviZ）
uv sync --group model

# 知识图谱（Neo4j、RDFlib）
uv sync --group kg

# 结构方程建模（SEM、统计检验）
uv sync --group sem

# Jupyter 笔记本与可视化
uv sync --group notebook

# 云端 GPU（jax[cuda12]）
uv sync --group cloud

# 全部开发依赖
uv sync --dev
```

### 3.6 安装 Pre-commit — Install Pre-commit Hooks

项目使用 [pre-commit](https://pre-commit.com/) 在每次 `git commit` 前自动运行代码检查（Ruff lint+format、Mypy 类型检查、基础文件校验）。详见 `.pre-commit-config.yaml`。

The project uses [pre-commit](https://pre-commit.com/) to automatically run code checks (Ruff lint+format, Mypy type checking, basic file validation) before every `git commit`. See `.pre-commit-config.yaml` for details.

```bash
# 安装 pre-commit（如尚未安装）
# Install pre-commit (if not already installed)
uv sync --group dev

# 安装 Git hooks
# Install the Git hooks
pre-commit install

# 手动对所有文件运行（推荐初次安装后执行）
# Run against all files manually (recommended after first install)
pre-commit run --all-files

# 仅对已暂存文件运行
# Run on staged files only
pre-commit run
```

**Hooks 说明 / Hook Details:**

| Hook | 用途 / Purpose |
|------|---------------|
| `ruff` | Lint 检查并自动修复 / Lint check with auto-fix |
| `ruff-format` | 代码格式化 / Code formatting |
| `mypy` | 静态类型检查 / Static type checking |
| `trailing-whitespace` | 删除行尾空格 / Remove trailing whitespace |
| `end-of-file-fixer` | 确保文件以换行符结尾 / Ensure files end with newline |
| `check-yaml` / `check-json` / `check-toml` | 验证配置文件语法 / Validate config file syntax |
| `check-added-large-files` | 防止意外提交大文件 / Prevent accidental large file commits |
| `check-merge-conflict` | 检查未解决的合并冲突 / Check for unresolved merge conflicts |

> **注意 / Note:** 如果 pre-commit hook 自动修改了文件（例如 `ruff --fix`），你需要重新 `git add` 修改后的文件，然后再次提交。
> If the pre-commit hook automatically modifies files (e.g., `ruff --fix`), you will need to `git add` the modified files again and re-commit.

### 3.7 环境验证 — Verify Your Setup

```bash
python -c "import fch; print(f'FCH v{fch.__version__}')"
pytest tests/ -x --tb=short  # 运行全部测试
```

---

## 4. 开发流程 — Development Workflow

### 4.1 分支策略 — Branch Strategy

| 分支 | 用途 | 保护规则 |
|------|------|----------|
| `main` | 稳定发布版。只从 `develop` 合并。 | 受保护：需 PR 审查并通过 CI。 |
| `develop` | 集成分支。所有功能分支在此合并。 | 受保护：需 PR 审查并通过 CI。 |
| `feature/<描述>` | 新功能开发。从 `develop` 分叉，向 `develop` 合并。 | 无特殊保护。 |
| `fix/<描述>` | 错误修复。从 `develop` 分叉，向 `develop` 合并。 | 无特殊保护。 |
| `docs/<描述>` | 文档修改。从 `develop` 分叉，向 `develop` 合并。 | 无特殊保护。 |
| `release/v<版本>` | 发布准备。从 `develop` 分叉，向 `main` + `develop` 合并。 | 受保护。 |

### 4.2 标准工作流 — Standard Workflow

```bash
# 1. 确保 develop 为最新
git checkout develop
git pull origin develop

# 2. 创建功能分支
git checkout -b feature/my-contribution

# 3. 进行更改并提交
git add <files>
git commit -m "feat(nlp): add event classifier training script"
git push origin feature/my-contribution

# 4. 在 GitHub 上创建 Pull Request → develop
```

### 4.3 提交信息规范 — Commit Message Convention

遵循 [Conventional Commits](https://www.conventionalcommits.org/)：

```
<type>(<scope>): <description>

[optional body]
```

| 类型 | 用途 |
|------|------|
| `feat` | 新功能 |
| `fix` | 错误修复 |
| `docs` | 文档更改 |
| `style` | 代码格式（ruff、空格等） |
| `refactor` | 代码重构 |
| `test` | 测试添加或修改 |
| `perf` | 性能优化 |
| `ci` | CI 配置更改 |
| `chore` | 杂项（依赖、构建等） |

**示例：**
- `feat(model): add NumPyro state-space transition function`
- `fix(data): handle missing reign-period mapping in CTEXT parser`
- `docs: add API reference for fch.nlp.event_detection`
- `test(model): add SBC convergence tests for 3-state SSM`

---

## 5. 编码规范 — Coding Standards

### 5.1 代码格式化 — Code Formatting

我们使用 [Ruff](https://docs.astral.sh/ruff/) 进行代码格式化和 lint。配置见 `pyproject.toml`：

```toml
[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "N", "W", "UP", "B", "SIM"]
```

```bash
# 检查代码格式
ruff check .

# 自动修复
ruff check . --fix

# 格式化
ruff format .
```

### 5.2 类型检查 — Type Checking

我们使用 [Mypy](https://mypy-lang.org/) 进行严格类型检查：

```toml
[tool.mypy]
python_version = "3.11"
strict = true
ignore_missing_imports = true
```

```bash
mypy fch/
```

所有公共函数和类必须有完整的类型注解。`# type: ignore` 被禁止——类型错误必须通过类型安全的方式修复。

All public functions and classes must have complete type annotations. `# type: ignore` is forbidden — type errors must be fixed in a type-safe manner.

### 5.3 测试 — Testing

我们使用 [pytest](https://docs.pytest.org/) 进行测试：

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
```

```bash
# 运行全部测试
pytest

# 带覆盖率报告
pytest --cov=fch

# 快失败模式（用于调试）
pytest -x --tb=short

# 标记特定测试
pytest -m "not slow"
```

**测试文件结构：**
```
tests/
├── __init__.py
├── test_data/         # CTEXT 解析、数据获取
├── test_kg/           # 知识图谱构建与查询
├── test_model/        # SSM 推理、SBC、消融
├── test_nlp/          # NER、RE、事件检测
└── test_timeseries/   # 时间序列提取
```

### 5.4 Pre-commit Hooks

项目根目录的 `.pre-commit-config.yaml` 定义了以下自动检查，每次提交前运行：

The `.pre-commit-config.yaml` at the project root defines the following automated checks, run before every commit:

| Hook | 配置 / Config |
|------|--------------|
| **Ruff** (lint) | `ruff --fix` — lint 检查并自动修复 |
| **Ruff** (format) | `ruff format` — 代码格式化 |
| **Mypy** | `mypy --ignore-missing-imports` — 静态类型检查 |
| **通用检查** | `trailing-whitespace`, `end-of-file-fixer`, `check-yaml`, `check-json`, `check-toml`, `check-added-large-files`, `check-merge-conflict` |

```bash
# 安装 pre-commit hooks（参见第 3.6 节）
# Install pre-commit hooks (see Section 3.6)
pre-commit install

# 手动对所有文件运行
# Run against all files manually
pre-commit run --all-files
```

*注意：`.git/hooks/pre-commit.sample` 是 Git 示例，不是项目配置。请勿启用。*

---

## 6. 拉取请求流程 — Pull Request Process

### 6.1 提交 PR — Submitting a PR

1. **创建合入 `develop` 的 PR**（不要合入 `main`，除非是发布版本）。
2. PR 标题应遵循 Conventional Commits 格式。
3. PR 描述应包含：
   - 变更摘要
   - 关联 issue（如有，使用 `Closes #123`）
   - 测试覆盖范围说明
   - 对现有功能的影响评估
4. 为 PR 添加恰当的标签（见下方）。

### 6.2 PR 标签 — PR Labels

| 标签 | 用途 |
|------|------|
| `nlp` | NLP 流水线相关 |
| `model` | 贝叶斯模型相关 |
| `kg` | 知识图谱相关 |
| `data` | 数据处理、注释 |
| `docs` | 文档 |
| `testing` | 测试 |
| `infra` | 基础架构、CI |
| `bug` | 错误修复 |
| `enhancement` | 功能增强 |
| `discussion` | 讨论中 |
| `help-wanted` | 寻求贡献者 |

### 6.3 审查要求 — Review Requirements

| PR 类型 | 最少审查人 | 需通过的 CI 检查 |
|---------|-----------|-----------------|
| 代码更改（≥50 行） | 1 位维护者 | Ruff、Mypy、pytest |
| 代码更改（<50 行） | 1 位维护者 | Ruff、pytest |
| 文档 | 1 位维护者 | Ruff |
| 测试 | 1 位维护者 | pytest |
| WIP / 草稿 | 无需审查 | 无要求 |

### 6.4 合并策略 — Merge Strategy

- 所有合并采用 **Squash merge**（保持 `develop` 历史整洁）。
- 提交消息保留 PR 标题和描述。
- 必须通过所有 CI 检查后方可合并。

---

## 7. 问题报告 — Issue Reporting

### 7.1 报告 Bug — Reporting Bugs

使用 GitHub Issues，选择合适的模板（如有），或手动包含以下信息：

- **摘要**：简明的问题描述
- **复现步骤**：最小复现示例（代码片段、数据样本）
- **预期行为 vs. 实际行为**
- **环境**：Python 版本、操作系统、依赖版本（`pip list` 或 `uv.lock`）
- **日志/错误信息**：完整的回溯信息
- **标签**：添加 `bug` 标签

### 7.2 请求功能 — Requesting Features

- **描述**：清晰说明你想要的功能及其动机
- **使用场景**：具体说明该功能将如何帮助项目
- **备选方案**：你已经考虑过的其他方案
- **是否愿意实现**：如果你打算提交 PR，请告知

### 7.3 讨论与问题 — Discussion & Questions

对于开放性问题、研究方向的探讨，或需要维护者反馈的问题，使用 GitHub Discussions。

---

## 8. 模块结构 — Module Structure

FCH 的源代码位于 `fch/` 包下，按研究阶段组织：

```
fch/
├── __init__.py          # 单文件版本（v0.1.0）
├── cli.py               # CLI 入口（Click）
├── data/                # 数据处理与语料获取
│   ├── ctext.py         # CTEXT API 客户端
│   └── schema.py        # 数据模式定义
├── nlp/                 # 自然语言处理流水线
│   ├── ner/             # 命名实体识别
│   ├── re/              # 关系抽取
│   └── event_detection/ # 事件检测
├── kg/                  # 知识图谱
│   ├── build.py         # 图谱构建
│   ├── query.py         # 时间切片查询
│   └── timeseries.py    # 理论相关时间序列提取
├── model/               # 贝叶斯状态空间模型
│   ├── ssm.py           # 状态空间模型定义
│   ├── dynamics.py      # 宏观历史理论动力学
│   ├── theory_dynamics.py # 各理论独立动力学子模块
│   ├── repair_schedules.py # 修复调度器
│   ├── inference.py     # HMC/NUTS + ADVI 推理
│   ├── sbc.py           # 基于模拟的校准
│   └── ablation.py      # 结构消融研究
├── validation/          # 验证与鲁棒性
│   ├── lodyo.py         # 留一王朝交叉验证
│   ├── adversarial.py   # 对抗性测试
│   ├── bias_model.py    # 记录选择性偏差模型
│   └── corroboration.py # 外部数据验证
├── utils/               # 工具函数
│   ├── config.py        # YAML 配置加载器
│   ├── logging.py       # 日志设置
│   └── metrics.py       # 评估指标
├── cli/                 # 扩展 CLI 命令组
│   └── (按需添加命令模块)
├── music/               # 音乐数据（探索性替代数据源）
└── timeseries/          # 通用时间序列工具
```

**模块间依赖关系（简化）：**

```
data/*  →  nlp/*  →  kg/*  →  model/*  →  validation/*
                                    ↑
                              utils/* (贯穿所有)
```

| 模块 | 阶段 | 关键依赖 |
|------|------|---------|
| `data/` | Phase 0–1 | httpx, lxml, pandas |
| `nlp/` | Phase 2 | torch, transformers, datasets（可选 `[nlp]`） |
| `kg/` | Phase 3 | networkx, neo4j（可选 `[kg]`） |
| `model/` | Phase 4 | numpyro, arviz, jax（可选 `[model]`） |
| `validation/` | Phase 5 | scipy, statsmodels（可选 `[sem]`） |
| `utils/` | 贯穿所有 | pyyaml, pydantic, rich |

---

## 9. 贡献类别 — Contribution Categories

我们欢迎多种形式的贡献。以下类别描述了项目不同部分所需的技能：

### 9.1 NLP / 计算语言学 — NLP & Computational Linguistics

**技能要求：** PyTorch、Transformers、序列标注、事件抽取、古典汉语语言学  
**典型任务：**
- 基于 SikuBERT 微调 NER/RE/事件检测模型
- 改进古典汉语分词效率
- 扩展 CHED 事件类型（新增 20-30 种理论相关事件类型）
- 标注质量评估与积极学习流水线优化
- 年度号→公元年份规范化

### 9.2 贝叶斯统计 — Bayesian Statistics & Probabilistic Programming

**技能要求：** NumPyro/Pyro、概率编程、状态空间模型、MCMC 诊断  
**典型任务：**
- 完善层级贝叶斯 SSM 定义（5 维潜状态向量）
- 实现并验证模拟校准（SBC）
- 设计消融实验（边缘删除分析）
- 截面偏差建模（历史学家选择性记录）
- 反事实推理（"如果土地兼并被封顶，王朝能延续多久？"）

### 9.3 数据标注与历史验证 — Annotation & Historical Validation

**技能要求：** 古典汉语阅读能力、中国历史知识、注释工具使用  
**典型任务：**
- 注释经典汉语文本中理论相关的事件类型
- 验证基于语料库的时间序列是否符合历史共识
- 提供变量操作化的历史学专业判断
- 交叉验证 NLP 抽取结果与外部历史数据集
- 协助历史学家与计算团队之间的沟通

### 9.4 知识图谱 — Knowledge Graphs

**技能要求：** Neo4j / NetworkX、图模式设计、时间查询、SPARQL  
**典型任务：**
- 完善 KG 模式（Person、Office、Location、Event、Dynasty 节点）
- 实现高效时间切片查询（给定年份范围→子图+聚合）
- 跨朝代实体解析（重名人物、同一官员不同朝代）
- 从 KG 计算 12 条理论相关时间序列

### 9.5 文档 — Documentation

**技能要求：** 清晰的技术写作、Markdown、LaTeX（可选）  
**典型任务：**
- 编写 API 参考文档和代码示例
- 撰写教程（"如何在新的王朝上运行流水线"）
- 改进 README、CONTRIBUTING 和入门指南
- 创建技术架构图（Mermaid / Graphviz）

### 9.6 工具与基础设施 — Tooling & Infrastructure

**技能要求：** CI/CD（GitHub Actions）、Docker、Makefile、Python 包管理  
**典型任务：**
- 维护 CI 流水线（Ruff、Mypy、pytest）
- 改进依赖管理和环境可重现性
- 为云基础设施编写配置（GPU 服务器、SSH 隧道）
- Docker 镜像维护（Neo4j、LabelStudio）

### 9.7 历史验证 — Historical Validation

**技能要求：** 中国王朝史、金观涛超稳定结构理论、数据可视化  
**典型任务：**
- 审阅 NLP 提取的变量时间序列的历史合理性
- 将模型预测与外部来源交叉验证（气候、人口、叛乱目录）
- 协助选择偏差模型的校准
- 在中文语境中翻译和传播研究成果

---

## 10. 论文作者政策 — Paper Authorship Policy

### 10.1 CRediT 贡献者角色 — CRediT Contributor Roles

我们遵循 [CRediT（贡献者角色分类法）](https://credit.niso.org/) 来归因贡献：

| 角色 | 描述 |
|------|------|
| **Conceptualization** | 研究概念与理论框架 |
| **Methodology** | 计算方法设计 |
| **Software** | 代码实现 |
| **Validation** | 结果验证与复现 |
| **Formal Analysis** | 统计分析 |
| **Investigation** | 研究执行 |
| **Data Curation** | 数据整理与标注 |
| **Writing — Original Draft** | 论文初稿撰写 |
| **Writing — Review & Editing** | 论文审阅与修改 |
| **Visualization** | 图表制作 |
| **Supervision** | 项目指导 |
| **Project Administration** | 项目管理 |
| **Funding Acquisition** | 经费获取 |

### 10.2 作者资格标准 — Authorship Criteria

符合以下任一条件的贡献者将纳入论文署名（作为合著者或致谢对象，取决于贡献程度）：

- **重大代码贡献**：实现核心算法组件（NLP 模型、SSM 推理、KG 构建），代码被合入并产生实质性研究影响
- **数据贡献**：标注 ≥500 句符合质量标准的句子（κ ≥ 0.65）；提供外部验证数据集
- **分析贡献**：执行关键分析步骤（SBC、消融研究、外部验证），其分析结果被论文采用
- **写作贡献**：起草或审阅论文的完整章节

所有合著者的贡献将在最终出版物中使用 CRediT 分类法详细记录。

### 10.3 作者排序 — Author Order

- 第一作者：项目负责人或对（Conceptualization + Investigation + Writing - Original Draft）贡献最大者
- 中间作者：按贡献大小（CRediT 角色数量与重要性综合评估）
- 通讯作者：项目负责人
- 末位作者：高级研究员 / PI / 导师（如适用）

### 10.4 致谢 — Acknowledgments

未达到合著门槛但仍有价值的贡献者将在致谢部分被列入。欢迎以书面形式请求被致谢。

---

## 11. 数据政策 — Data Policy

### 11.1 许可 — License

本项目代码和数据（除原始文本外）以 **Creative Commons Attribution 4.0 International (CC BY 4.0)** 许可发布。详见 [`LICENSE`](./LICENSE) 文件。

### 11.2 原始文本 — Raw CTEXT Text

二十四史原文属于公共领域。但是：

- **我们不会重新分发原始 CTEXT 文本。**
- 我们仅发布：抽取的三元组（JSON-Lines）、派生时间序列（CSV）、模型权重（.pt / .bin）。
- 如需访问原始语料，请通过 [CTEXT API](https://ctext.org/api) 直接获取。

### 11.3 注释数据 — Annotation Data

我们注释的理论相关事件类型数据将以 CC BY 4.0 发布。注释将包含：

- 源文本标识符（指向 CTEXT）
- 事件类型标签
- 触发词跨度（字符偏移量）
- 注释者 ID 与置信度
- 时间信息（朝代、在位时期、绝对年份）

### 11.4 派生数据 — Derived Data

所有派生时间序列和基于语料库的指标将以 CC BY 4.0 发布。我们鼓励研究者在自己的工作中使用这些数据（包含必要的引文）。

### 11.5 数据引用 — Citing Our Data

```bibtex
@misc{fch2026timeseries,
  title        = {Formalized Chinese History: Derived Time Series from the Twenty-Four Histories},
  author       = {FCH Team},
  year         = {2026},
  howpublished = {Zenodo},
  doi          = {TBD}
}
```

---

## 12. 沟通渠道 — Communication

| 渠道 | 用途 | 响应时间 |
|------|------|---------|
| **GitHub Issues** | Bug 报告、功能请求、技术问题 | 2-5 个工作日 |
| **GitHub Discussions** | 开放性问题、研究讨论、一般性讨论 | 3-7 个工作日 |
| **Pull Requests** | 代码审查与协作 | 5-10 个工作日 |

### 最佳实践 — Best Practices

- **先搜索**：在创建新 Issue 之前，搜索是否已有相关讨论。
- **提供上下文**：Bug 报告请包含完整回溯。功能请求请描述使用场景。
- **保持主题**：一个 Issue 只讨论一个问题。
- **使用英文或中文**：我们接受中英文两种语言的 Issue 和 PR。对于技术内容，英文更易于全球贡献者理解。
- **保持尊重**：所有互动必须遵守[行为准则](#2-行为准则--code-of-conduct)。

---

## 13. 认可制度 — Recognition

### 贡献者列表 — Contributors List

所有合入的贡献者将被列入项目的 `CONTRIBUTORS.md`（或 GitHub 的贡献者图谱）。如果你希望以特定姓名列入，请在 PR 中注明。

### 致谢 — Acknowledgments

本项目的核心理论框架基于金观涛和刘青峰的《兴盛与危机》（1984/2011）。我们感谢以下开源项目，没有它们本项目不可能实现：

- **SikuBERT** (Wang et al., 2021) — 古典汉语预训练模型
- **CHisIEC** (ACL 2024) — 古典汉语信息抽取语料库
- **CHED** (CCL 2023) — 古典汉语事件检测
- **CTEXT API** — 二十四史数字化语料库
- **NumPyro / Pyro** — 概率编程框架
- **ProbLog** — 概率逻辑编程
- **Contributor Covenant** — 行为准则模板

### 成为优秀贡献者的建议 — Tips for Great Contributors

1. **从小处着手**：搜索标有 `help-wanted` 或 `good-first-issue` 的 Issue。
2. **先讨论，后编码**：对于重大变更，先开 Issue 讨论设计。
3. **测试覆盖**：新功能请添加测试。Bug 修复请添加覆盖该场景的回归测试。
4. **文档同步更新**：代码变更请同时更新文档字符串、README 和相关文档。
5. **保持科学严谨**：我们的目标是可验证、可重复的研究。记录你的假设和局限。
6. **不惧怕负结果**：本项目明确将负结果视为合法产出。如果某事不起作用——请告诉我们！

---

**Formalized Chinese History Team** · 让历史变得可量化 · *Making History Quantifiable*
