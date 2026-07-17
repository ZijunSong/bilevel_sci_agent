# bilevel_sci_agent

**Bilevel Self-Evolving Scientific Agent** — 双层自演化科学智能体框架，用于在固定评测标准下自动探索实验策略，并由外层循环持续优化研究 harness（提示、工具策略、搜索空间、上下文压缩等）。

---

## 项目目标

在 AI for Science 场景中，科研 agent 往往同时面临两类优化问题：

1. **内层（Inner）**：在给定任务与 harness 约束下，提出并执行实验（命令、代码 patch、候选生成策略等），追求更高的验证分数。
2. **外层（Outer）**：在 **Verifier 与 ground truth 不可篡改** 的前提下，优化搜索机制本身（prompt 版本、迭代预算、工具选择策略、上下文压缩、search space 等），使内层 loop 更高效、更稳健。

本仓库提供可复现的 toy benchmark、完整的运行产物目录结构、baseline 对照、指标与可视化脚本，并为 RDKit / ChemCrow / OpenMM / BioNeMo / PaperQA 等真实 AI4S 工具预留插件接口。

---

## 架构概览

```mermaid
flowchart TB
    subgraph Outer["Outer Loop — Harness Meta-Optimization"]
        OH[Harness Registry]
        OP[Outer Proposal LLM]
        OE[Harness Evaluation]
        OH --> OP --> OE --> OH
    end

    subgraph Inner["Inner Loop — Experiment Search"]
        IP[Inner Proposal LLM]
        SP[Search Space Manager]
        TP[Tool Policy]
        CC[Context Builder]
        EX[Runtime Executor]
        PT[Code Patcher]
        IP --> SP
        IP --> TP
        IP --> CC
        IP --> PT --> EX
    end

    subgraph Trusted["Trusted Layer (Immutable)"]
        VF[Verifier]
        GT[Benchmark / Ground Truth]
    end

  subgraph Memory["Memory & Artifacts"]
        SS[StateStore JSONL]
        OUT[outputs/runs/{run_id}/]
    end

    Outer -->|active harness config| Inner
    Inner -->|ExperimentResult| VF
    VF -->|VerificationResult| Inner
    VF -.-> GT
    Inner --> SS
    Outer --> SS
    SS --> OUT
    OE -->|leaderboard / metrics| OUT
```

**数据流简述**

| 层级 | 输入 | 输出 |
|------|------|------|
| Inner loop | TaskSpec + HarnessConfig + 压缩历史上下文 | ExperimentProposal → 执行结果 → VerificationResult |
| Outer loop | 内层轨迹 + 失败模式 + 当前 harness | OuterLoopProposal → 新版本 HarnessConfig |
| Verifier | workspace 产物（如 `metrics.json`） | 结构化分数与 pass/fail（**内外层均不可 patch**） |

---

## Inner Loop

内层循环在 **固定 Verifier** 与 **Search Space** 约束下搜索实验方案。

**单轮流程**

1. **Propose** — LLM（或 demo oracle）根据任务、best trial、压缩上下文、工具选择与 search space 生成 `ExperimentProposal`（`command` + 可选 `code_patch`）。
2. **Patch** — `CodePatcher` 在 workspace 内应用 patch；`SearchSpaceManager` 拦截越界文件与 forbidden operations。
3. **Execute** — `RuntimeExecutor` 在 sandbox 中运行命令，记录 stdout/stderr 与 runtime。
4. **Verify** — 可信 `BaseVerifier` 读取 workspace 产物并打分。
5. **Persist** — 结果追加至 `state/inner.jsonl`，并镜像到运行目录顶层的 `inner_trials.jsonl`。

**关键模块**

| 模块 | 路径 | 作用 |
|------|------|------|
| Inner loop | `loops/inner_loop.py` | 主循环与停止条件（迭代上限、连续失败、分数阈值、超时） |
| Context compression | `memory/context_builder.py` | `full` / `compressed` / `best_only` 三种 prompt 上下文模式 |
| Tool policy | `core/tool_policy.py` | `fixed` / `score_based` / `llm_select`（后两者部分为 stub）工具选择 |
| Search space | `core/search_space.py` | `allowed_files` / `allowed_operations` / `forbidden_operations` |
| State store | `memory/state_store.py` | 可 resume 的 JSONL 状态 |

---

## Outer Loop

外层循环 **不修改 Verifier 与 benchmark 评分逻辑**，仅优化 harness 与 agent 运行机制。

**单轮流程**

1. 用当前 champion harness 跑完一整轮 inner loop，得到 `HarnessEvaluation`（best_score、失败模式、trial 数等）。
2. LLM（或 demo proposal）根据失败模式与历史评估提出 `OuterLoopProposal`（`harness_updates`、可选 setup `command` / `code_patch`）。
3. `HarnessRegistry` 版本化新 harness；与 champion 对比后更新 leaderboard。
4. 外层记录写入 `outer_trials.jsonl`；最优 harness 写入 `outer/best_harness.json`。

**可优化的 harness 维度（示例）**

- `max_inner_iters`、`max_consecutive_failures`、`score_threshold`
- `context_policy` / `tool_policy`
- `search_space`（在不可变安全边界内）
- `inner_prompt_version`、`retry_policy`、`reflection_enabled`

**不可触碰边界**

- `verifiers/`、`benchmark/data/`、`configs/task_ground_truth/`
- 修改 Verifier、ground truth、benchmark scoring 的 outer target

---

## Verifier 设计原则

Verifier 是 **可信评测层（Trusted Layer）**，与可进化的 agent/harness 严格分离。

1. **不可变（Immutable）** — `BaseVerifier.immutable = True`；inner/outer loop 的 `CodePatcher` 与 `SearchSpaceManager` 均拦截对 verifier 路径的修改。
2. **只读 workspace 产物** — 从约定路径（如 `results/metrics.json`）读取结果，不依赖 LLM 自评。
3. **结构化输出** — 统一返回 `VerificationResult`（`score`、`passed`、`metrics`、`feedback`），供 metrics 与 failure analyzer 消费。
4. **与 benchmark 解耦接口** — 通过 `ExperimentVerifierAdapter` 桥接到 benchmark API，便于更换任务而 harness 逻辑复用。
5. **失败可归因** — `FailureAnalyzer` 将失败区分为 model vs harness 来源，支撑外层 harness 优化。

Toy 任务实现见 `verifiers/toy_molecule_verifier.py`（基于 mock QED 阈值判定）。

---

## Toy Benchmark 运行方式

### 安装

```bash
cd bilevel_sci_agent
pip install -e ".[dev]"
# 可选：LLM API、可视化
pip install -e ".[dev,llm,viz]"
```

### 配置驱动入口（推荐）

```bash
# 仅 inner loop
python -m bilevel_sci_agent.runners.run \
  --config configs/experiments/inner_toy.yaml

# 完整 bilevel（inner + outer harness search）
python -m bilevel_sci_agent.runners.run \
  --config configs/experiments/bilevel_toy.yaml

# Baseline 对照（6 种方法 + results.csv）
python -m bilevel_sci_agent.runners.run \
  --config configs/experiments/baselines_toy.yaml
```

### 快捷脚本

```bash
python scripts/run_toy_inner_loop.py
python scripts/run_toy_bilevel_loop.py
python scripts/run_baselines.py
```

默认使用 **Mock LLM + oracle inner proposal**，无需 API key 即可离线跑通。

### 单次运行产物

```
outputs/runs/{run_id}/
├── config.yaml / config.json      # 实验配置快照
├── inner_trials.jsonl             # 内层每次 trial
├── outer_trials.jsonl             # 外层 harness 变更（bilevel）
├── best_result.json
├── metrics.json                   # 聚合指标
├── summary.md                     # 人类可读摘要
├── prompts/                       # LLM 请求快照
├── logs/runtime/                  # 命令执行日志
├── workspaces/                    # 任务 workspace
└── outer/                         # bilevel：harness registry、leaderboard
    ├── leaderboard.json
    ├── best_harness.json
    └── harness_registry/
```

---

## 接入真实 AI4S 工具

插件体系统一在 `src/bilevel_sci_agent/plugins/`。

### 已有插件（stub + 可选依赖检测）

| 插件 | 领域 | 说明 |
|------|------|------|
| `rdkit` | 化学 | SMILES 验证、mock QED 替换等 |
| `chemcrow` | 化学 | ChemCrow 风格工具编排 |
| `openmm` | 分子模拟 | OpenMM 相关工具 |
| `bionemo` | 生物分子 | BioNeMo 相关工具 |
| `paperqa` | 文献 | PaperQA 风格检索问答 |

### 注册与发现

```python
from bilevel_sci_agent.plugins import list_plugins, get_plugin, available_plugins

for plugin in available_plugins():
    print(plugin.name, plugin.describe_tools())
```

### 通过 harness 控制工具暴露

在 harness `env` 或 outer `harness_updates` 中设置：

```yaml
tool_policy: score_based
plugin_scores: '{"rdkit": 0.9, "chemcrow": 0.3}'
max_plugins: 2
fixed_plugins: rdkit,paperqa
```

实现新插件：继承 `ScientificToolPlugin`，实现 `available()`、`describe_tools()`、`run_tool()`，并注册到 `plugins/__init__.py` 的 `PLUGIN_TYPES`。

---

## 复现实验结果

### 1. 运行实验

```bash
cd bilevel_sci_agent
pip install -e ".[dev,llm,viz]"

# 指定 run_id 便于对照
python -m bilevel_sci_agent.runners.run \
  --config configs/experiments/bilevel_toy.yaml \
  --run-id repro_bilevel_001
```

### 2. 运行 baseline 对照

```bash
python -m bilevel_sci_agent.runners.run \
  --config configs/experiments/baselines_toy.yaml
# 输出：outputs/comparison/{timestamp}/results.csv
```

### 3. 生成图表

```bash
python scripts/plot_results.py \
  --run-dir outputs/runs/repro_bilevel_001 \
  --comparison-csv outputs/comparison/<timestamp>/results.csv \
  --output-dir outputs/runs/repro_bilevel_001/plots
```

生成：`score_curve.png`、`failure_distribution.png`、`harness_comparison.png`、`cost_vs_score.png`。

### 4. 测试回归

```bash
pytest -q
# 当前：193 passed（含 verifier、loops、plugins、context、search space、plots 等）
```

### 5. 核对关键文件

- `metrics.json` — `best_score`、`pass_rate`、`harness_gain`、`cost_estimate`
- `outer/leaderboard.json` — 各 harness 版本的 best_score
- `summary.md` — 自动生成的人类可读报告

配置均可通过 `configs/tasks/`、`configs/harness/`、`configs/experiments/` 调整；修改后重新运行并对比 `results.csv` 与 plots。

---

## 项目结构

```
bilevel_sci_agent/
├── configs/
│   ├── tasks/           # 任务定义（toy_mol_001.yaml）
│   ├── harness/         # harness 默认参数
│   └── experiments/     # 实验入口（inner / bilevel / baselines）
├── scripts/
│   ├── run_toy_*.py
│   ├── run_baselines.py
│   └── plot_results.py
├── src/bilevel_sci_agent/
│   ├── core/            # schema、prompts、patcher、metrics、harness、tool_policy、search_space
│   ├── loops/           # inner_loop、outer_loop
│   ├── memory/          # state_store、context_builder
│   ├── plugins/         # AI4S 插件
│   ├── tools/           # mock 分子工具
│   ├── verifiers/       # 可信验证器（不可 patch）
│   ├── benchmark/       # toy molecule benchmark
│   ├── runners/         # 配置驱动运行与 baseline
│   └── visualization/   # 实验绘图
├── outputs/             # runs/ 与 comparison/（本地产物）
└── tests/
```

---

## 当前限制

- **LLM 默认 Mock** — 生产实验需配置 `configs/llm.yaml` 并安装 `[llm]` 依赖；`llm_select` 工具策略尚未完整实现。
- **AI4S 插件多为 stub** — `run_tool` 在依赖缺失时返回结构化错误，尚未接入完整生产管线。
- **Toy benchmark 简化** — 分子评分为 mock QED，用于验证 harness 机制而非真实药物发现结论。
- **Verifier 单任务为主** — 多任务、多指标加权与分布式执行尚未覆盖。
- **成本估算粗粒度** — `cost_estimate` 基于 token 数 × 单价，未对接真实账单 API。
- **Search space 静态声明** — 操作类型靠规则与路径推断，尚未做 AST 级代码分析。
- **无 Web UI** — 主要通过文件产物、summary.md 与 plots 查看结果。

---

## 下一步计划

- [ ] 完成 `llm_select` tool policy 与插件路由的端到端闭环
- [ ] 将 RDKit 插件接入 inner loop，替换 toy `molecule_tools` mock 后端
- [ ] 增加第二个 benchmark 任务（如蛋白折叠或文献 QA）验证泛化性
- [ ] Outer loop 自动提案（`proposal.outer: llm`）替代 demo harness_updates
- [ ] Context compression 与 tool policy 的 ablation 实验配置模板
- [ ] 真实 LLM 下的 cost/latency 仪表盘与 W&B 或 MLflow 集成
- [ ] 文档化 harness 版本回滚（`HarnessRegistry.rollback`）操作手册

---

## CLI（辅助）

```bash
bilevel-sci-agent --help
bilevel-sci-agent init-run
bilevel-sci-agent init-run --run-id my-experiment-001
```

## 许可证

MIT
