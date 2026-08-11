# CONTEXT_FOR_NEXT_AGENT.md

## 项目当前状态
**Formalized Chinese History (FCH)** — Ralph Loop 4/25 完成 + **Macro Phase 0.5 理论编码与合成验证完成**（2026-08-11）。
6 个宏观理论（Allen/Kaldor/Pasinetti/Sraffa/Yang/Marx）已编码为 NumPyro SSM，E1-E6 实验在 gpu36 远程执行完毕。

## 最后一次完成的工作（2026-08-11）
- **E1 Allen 消融**：4a-4d 变体，ΔWAIC = −431（Allen 远胜 Solow），σ_KL 95% CI [0.06, 0.18] 排除 1 —— 双退出标准 PASS
- **E2/E3/E6**：跨模型 WAIC 排名（allen > kaldor > pasinetti...）—— 受同源合成数据影响，**需真实面板再判定**
- **E4 Yang**：τ₁/τ₂ 双阈值恢复 PASS
- **E5 Marx**：γ_tech 后验 [0.0139, 0.0164] 严格为正 → FROP 支持
- **UK 锚点重建**（`macro/data/allen_uk.py`）：Allen (2009) Table 1-2 数字重建 1760-1913；Engels' pause 复现（w 1770-1840 +23% vs 1840-1913 +179%）
- **多国数据管道**（`macro/data/multinational.py`）：PWT/KOF/Maddison 下载器 + 合成回退（本机 SOCKS 代理需 trust_env=False 已处理）
- **集成系统**（`macro/ensemble/`）：BMA / 滚动回测 / 分歧检测
- 测试 75 全过（新增 23）；新增文件 ruff F/E/B 清零

## 遗留问题 / 待办
- [ ] **真实数据阶段**（下一轮）：PWT 10.01 下载验证 → 多国面板 → E2/E3/E6 重跑
- [ ] UK 锚点数据跑 E1 真实 MCMC（数据已就绪，`generate_allen_uk_observations()`）
- [ ] 层次化多国 SSM（`model_*_hierarchical`）— spec §4.3
- [ ] 10 年滚动回测（2014-2023）+ 1Y/3Y/5Y 预测
- [ ] WID 接入（需要 API key 或 CSV 下载）
- [ ] 项目转公开仓库（progress.md 待办）

## 远程资源
- **gpu36**: root@<SERVER_IP_REDACTED>:10212（密码在 `~/.config/train-watch/servers.json`）— 唯一可用
  - RTX 3080 10GB（4.6GB 被 VERSION2.5 run_ashare 训练占用，勿动）
  - `.venv-macro` 已建：numpyro 0.21 / jax 0.10 / pandas 3.0
  - 部署目录 `/root/Formalized-Chinese-History`（rsync 排除注意：**`--exclude /models` 带斜杠**，否则误伤 macro/models！）
  - CPU 模式跑测试约 40s/模型
- **gpu11-27024**: ❌ 不可用（NVIDIA 驱动失效 + 内存耗尽）

## 知识图谱
- graphify-out/: 存在（2026-07-29 构建，已过期 —— 08-11 大量新文件）
- 最后更新: 2026-07-29

## 关键教训（本次）
1. **rsync 排除规则**：`--exclude models` 会匹配任意路径组件 → 误伤 macro/models；必须用锚定 `/models`
2. **Allen Translog**：绝对水平系数（表 2）不可直接移植，需比率形式 `ln(K/AL)` 重新校准（σ=1 → 系数 0 → CD 退化）
3. **numpyro log_likelihood**：逐时间步 site（`iy_0`...）返回 1-D `(S,)`，compute_waic 需 reshape 处理
4. **ssh 后台启动**：`setsid nohup ... & echo` 有时挂起 30s+ 但进程实际已启动——超时后单独验证即可
5. **合成数据同源效应**：恢复测试用自己生成的数据 → 跨模型 WAIC 排名有偏，真实数据前勿下结论

## 最后更新时间
2026-08-11 17:20
