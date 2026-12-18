# TorchTurbo CI 架构

> 状态：当前实现
> 范围：`.github/workflows/*.yml`、`scripts/ci`
> 更新日期：2026-12-17

## 概览

CI 按 `pull_request` 和 `nightly` 两种 流程：

- `pull_request` 包含 PR Code（代码测试）与 PR Image（镜像构建与测试）两条入口。
- `nightly` 与 PR Code 共用 `test-pipeline.yml`，但不过滤 `slow` 用例，因此覆盖范围比 PR 更完整。
### pull_request 流程

`pull_request` 按变更类型路由：

- `docs_only`：仅文档变更；跳过测试，Gate 直接通过。
- `code`：常规代码变更；`pr-code.yml` 执行完整 PR profile。
- `image`：仅 Dockerfile 变更；`pr-image.yml` 构建镜像，并运行对应设备测试。
- `mixed`：Dockerfile 与代码同时变更；`pr-code` 验证未变动镜像，`pr-image` 验证已配置的变动镜像。

```mermaid
flowchart TD
    PR["Pull Request"] --> Changes["变更文件"]

    Changes -->|"代码、文档或混合变更"| CodeWF["pr-code.yml<br/>pull_request"]
    Changes -->|"docker/npu/Dockerfile*"| ImageWF["pr-image.yml<br/>pull_request_target"]

    subgraph CodePath["PR Code"]
        CodeWF --> Classify["ci classify"]
        Classify -->|"code"| Full["test-pipeline.yml<br/>完整 PR profile"]
        Classify -->|"mixed"| Remaining["test-pipeline.yml<br/>PR profile 排除已配置的变动镜像"]
        Classify -->|"docs_only"| CodeGate["pr-code-gate"]
        Full --> Run["Plan → matrix → execute → Gate"]
        Remaining --> Run
        Run --> CodeGate
    end

    subgraph ImagePath["PR Image"]
        ImageWF --> Approval["fork PR：校验 ci:image:build 标签"]
        Approval --> Select["image plan：选择变更镜像"]
        Select --> Build["image-pipeline.yml<br/>构建或复用 content tag"]
        Build --> Candidate["test-pipeline.yml<br/>仅测试变动镜像对应用例"]
        Candidate --> ImageGate["image-gate"]
    end

    CodeGate --> CodeMerge["合入代码 PR"]
    ImageGate --> ImageMerge["合入镜像 PR 到 main"]
    ImageMerge --> Promote["image-promote.yml<br/>稳定 alias 指向已验证 digest"]
```

### nightly 流程

`nightly.yml` 每天北京时间 00:17（`16:17 UTC`，避开整点调度高峰）自动触发，
也支持手动触发。
它复用同一个 `test-pipeline.yml`，但使用 `nightly` profile。

```mermaid
flowchart TD
    Schedule["schedule<br/>每日定时"] --> Nightly["nightly.yml"]
    Manual["workflow_dispatch"] --> Nightly
    Nightly --> Tests["复用 test-pipeline.yml<br/>ci_type=nightly"]
    Tests --> Plan["Plan（选择用例并生成计划）"]
    Plan --> Matrix["Matrix（展开 CPU / Accelerator Job）"]
    Matrix --> Execute["Execute（运行 Job 并写结果）"]
    Execute --> Gate["Gate（校验并汇总结果）"]
    Gate --> Final["nightly-gate"]
```

## 关键文件结构

```text
.github/workflows/
├── pr-code.yml                  # PR 代码测试入口
├── pr-image.yml                 # PR 镜像构建与测试入口
├── test-pipeline.yml            # 共用测试执行流程
├── nightly.yml                  # 每日定时回归
├── image-pipeline.yml           # 镜像构建、候选测试与发布
├── image-promote.yml            # 合入 main 后更新稳定 alias
└── check-pr-code.yml            # Python 变更 Ruff 检查

scripts/ci/
├── __main__.py, cli.py          # CLI 入口与子命令
├── config/                      # CI 配置和 Python依赖
├── contracts/                   # Plan、结果和镜像契约
├── execution/
│   ├── producer/                # 生成测试 Plan
│   ├── consumer/                # 执行测试 Plan
│   └── finalization/            # 汇总测试结果
└── image/                       # 镜像选择、构建与 promote
```

`execution/` 按 `producer → consumer → finalization` 串联测试流程：Planner 生成 Plan，
Executor 执行 Plan 中的 Job，Gate 汇总最终结论。`image/` 独立负责镜像生命周期。

## PR 与 Nightly 范围

当前方案由 `ci_config.yml` 统一声明：

- 用例：Pytest 按目录分组，Integration 按 `suite/case_id` 选择。
- 设置：Job 的 `venv`、`ranks`、设备和超时均来自配置。
- 镜像：CPU 使用 `cpu-default` host runner，NPU 使用 `npu-a3-cann921` 容器镜像。

`pull_request` 与 `nightly` 目前选择相同的用例和镜像，执行差异见表后说明。

| CI 类型 | 测试类型 | 设备 | 镜像 | 环境（venv） |
|---|---|---|---|---|
| PR | Pytest：`adapters/llamafactory_v0` | CPU | `cpu-default`（host） | `llamafactory_v0` |
| PR | Pytest：`adapters/msswift` | CPU | `cpu-default`（host） | `msswift` |
| PR | Pytest：`engine` | NPU | `npu-a3-cann921`（container） | `default` |
| PR | Integration：`bailing_v3/sft_16npu` | NPU | `npu-a3-cann921` | `msswift` |
| PR | Integration：`qwen3_5_moe/sft_2npu` | NPU | `npu-a3-cann921` | `llamafactory_v0` |
| Nightly | Pytest：`adapters/llamafactory_v0` | CPU | `cpu-default`（host） | `llamafactory_v0` |
| Nightly | Pytest：`adapters/msswift` | CPU | `cpu-default`（host） | `msswift` |
| Nightly | Pytest：`engine` | NPU | `npu-a3-cann921`（container） | `default` |
| Nightly | Integration：`bailing_v3/sft_16npu` | NPU | `npu-a3-cann921` | `msswift` |
| Nightly | Integration：`qwen3_5_moe/sft_2npu` | NPU | `npu-a3-cann921` | `llamafactory_v0` |

PR 与 Nightly 的执行差异：

- PR 的 Pytest 自动追加 `-m "not slow"`；Nightly 不过滤。
- PR 的 integration 自动追加 `--no-save-checkpoint`；Nightly 保存 checkpoint。

## 触发规则

| CI 类型 | 场景 | 触发条件 | 执行内容 |
|---|---|---|---|
| PR | `docs_only` | 1. 仅文档新增; 修改; 删除<br>2. 删除 Dockerfile + 文档 | 1. 跳过测试，直接通过 Gate<br>2. 含 Dockerfile 删除时，由 PR Image 校验删除计数 |
| PR | `code` | 1. 代码新增; 修改; 删除（可带文档; 无 Dockerfile 新增或修改）<br>2. 删除 Dockerfile + 代码（可带文档） | 1. 运行完整 PR profile<br>2. 含 Dockerfile 删除时，由 PR Image 校验删除计数 |
| PR | `image` | 1. NPU Dockerfile 新增（可带文档; 无代码变更）<br>2. NPU Dockerfile 修改（可带文档; 无代码变更）<br>3. 仅删除 Dockerfile | 1. 已配置镜像：构建并验证候选镜像<br>2. 未配置 NPU Dockerfile：跳过并记录 warning<br>3. 仅删除：只校验删除计数 |
| PR | `mixed` | 1. Dockerfile 新增 + 代码（可带文档）<br>2. Dockerfile 修改 + 代码（可带文档） | 1. PR Code 运行 PR profile（排除已配置的变动镜像）<br>2. 含变动 NPU Dockerfile 时，PR Image 构建并验证对应镜像 |
| PR | 合入 `main` | NPU Dockerfile 变更随 PR 合入 `main` | 仅将已配置且已验证的镜像 promote 到稳定 alias；未配置 Dockerfile 跳过 |
| Nightly | 定时 | 1. 每天 `00:17`（UTC `16:17`）<br>2. 由 `schedule` 触发 | 使用 `nightly` profile 复用测试流程，不构建或 promote 镜像 |
| Nightly | 手动 | 由 `workflow_dispatch` 触发 | 同定时任务 |

补充说明：

- Fork PR 构建镜像前需带有 `ci:image:build` 标签。
- 普通代码 PR 的 content tag 未发布时，Plan 失败。
- `mixed` 按 `image_id` 拆分：已配置的变动镜像由 PR Image 验证，其余镜像由 PR Code 验证。
- PR Image 只监听 `docker/npu/Dockerfile*`；该目录下未配置的 Dockerfile 会跳过并记录 warning，其他目录不触发 PR Image。
- `mixed` 中未配置到 `ci_config.yml` 的 Dockerfile 会在 PR Code 产生 warning，不阻塞其他已配置用例。

## 执行域

执行域负责把配置转换为可校验的测试结果：

| 模块 | 输入 | 输出 | 职责 |
|---|---|---|---|
| Planner | `ci_config.yml`、profile / filter | `ExecutionPlan` | 选择 pytest / integration，校验 device，匹配 venv 与 runner，解析镜像 digest |
| Matrix | `ExecutionPlan` | `cpu_jobs`、`container_jobs` | 将 Plan 投影为两组 workflow matrix |
| Consumer | `Job` | `JobResult` | 创建独立 venv，执行 pytest / integration，处理超时并收集 evidence |
| Gate | `ExecutionPlan`、全部 `JobResult` | `GateDecision` | 校验任务一一对应、evidence / artifact 完整，并生成最终结论 |

执行域只消费镜像 digest，不负责镜像构建。Gate 会拒绝缺失、重复、全 skip 或失败的
`JobResult`。

## 镜像域

### 镜像标签与别名

镜像内容使用不可变 content tag，稳定 alias 指向已验证版本：

| 字段 | 内容 | 说明 |
|---|---|---|
| `alias` | `cann9.2.1-a3-base` | 稳定发布 tag；`alias_prefix` 为去掉 `-base` 的前缀 |
| `content_hash` | `sha256(canonical_json({"dockerfile": source, "platform": platform}))` | 仅覆盖 Dockerfile 原文和 platform，不含 `ci_build_args`、publish alias 或临时注入内容 |
| `content_tag` | `<alias_prefix>-<content_hash[:12]>` | 对应具体 Dockerfile 内容的不可变 tag |
| `content_ref` | `<repository>:<content_tag>` | 构建或查询 content tag 的完整引用 |
| `digest` | `sha256:<64 hex>` | registry manifest digest；执行时固定为 `<repository>@<digest>` |

当前 NPU 示例：稳定 alias `cann9.2.1-a3-base`，content tag
`cann9.2.1-a3-<hash12>`；镜像构建完成后由 registry 返回 digest。

### 镜像构建与发布

镜像域负责把 Dockerfile 配置转换为不可变镜像，并维护稳定 alias：

| 操作 | 输入 | 输出 | 职责 |
|---|---|---|---|
| `image plan` | Dockerfile 变更 | 镜像 matrix | 选择 `ci_config.yml` 中映射的镜像 |
| `image build` | `ImageSpec` | digest-pinned `ResolvedImage` | 复用或构建 content tag；`--force` 时重建 |
| `image promote` | 已验证 digest | 稳定 alias | 写入 alias 并回读 manifest 校验 |

候选测试由执行域完成；镜像域只对测试通过的 digest 执行 promote。


## 约束与检查

- `check-pr-code.yml` 在 PR 和手动触发时，对变更的 Python 文件执行 `ruff check`；
  `ruff format --check` 暂未启用。
- Workflow 不解析 `ci_config.yml`，也不自行选择测试或计算 runner，只执行 Planner
  生成的 Job 索引。
