---
name: Bug report
about: Report a bug to help us improve | 报告错误以帮助我们改进
title: '[Bug] '
labels: bug
---

## 描述 Bug — Describe the Bug

<!-- 清晰简洁地描述这个 Bug 是什么。 -->
<!-- A clear and concise description of what the bug is. -->

---

## 复现步骤 — To Reproduce

<!-- 复现该行为的步骤： -->
<!-- Steps to reproduce the behavior: -->

1. Go to '...'
2. Run '...'
3. See error

**最小复现示例 — Minimal Reproducible Example：**

```python
# 请提供可以独立运行的代码片段
# Please provide a self-contained code snippet
```

---

## 预期行为 — Expected Behavior

<!-- 清晰简洁地描述你期望发生的事情。 -->
<!-- A clear and concise description of what you expected to happen. -->

---

## 实际行为 — Actual Behavior

<!-- 实际发生了什么（包括完整的错误消息和回溯）。 -->
<!-- What actually happened (including full error message and traceback). -->

```
<完整回溯 / Full traceback>
```

---

## 截图 / 日志 — Screenshots / Logs

<!-- 如适用，添加截图或日志以帮助解释你的问题。 -->
<!-- If applicable, add screenshots or logs to help explain your problem. -->

---

## 环境 — Environment

<!-- 请填写以下信息： -->
<!-- Please complete the following information: -->

- **操作系统 — OS**: <!-- e.g. Ubuntu 24.04, macOS 15, Windows 11 -->
- **Python 版本 — Python version**: <!-- e.g. 3.11.9, 3.13.1 -->
- **FCH 版本 — FCH version**: <!-- `python -c "import fch; print(fch.__version__)"` -->
- **依赖版本 — Dependency versions**:

```bash
# 提供 pip list 或 uv.lock 的相关部分
# Provide pip list or relevant uv.lock section
pip list | grep -E "jax|numpyro|arviz|torch|transformers|networkx"
```

- **GPU 信息 — GPU info**（如适用 — if applicable）:

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
```

---

## 额外上下文 — Additional Context

<!-- 添加关于该问题的任何其他上下文。例如：是否在特定分支上发生？是否是回归问题？ -->
<!-- Add any other context about the problem here. E.g.: Does it happen on a specific branch? Is it a regression? -->

---

### 检查清单 — Checklist

- [ ] 我搜索了现有的 Issues，没有发现重复项 — I searched existing Issues and found no duplicates
- [ ] 我提供了完整的回溯信息 — I provided a complete traceback
- [ ] 我确认 Bug 在最新 `develop` 分支上可以复现 — I confirmed the bug reproduces on the latest `develop` branch
