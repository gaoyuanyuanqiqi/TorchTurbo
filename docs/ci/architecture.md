# TorchTurbo CI 架构

> 状态：当前实现
>
> 更新日期：2026-12-15
> 范围：`scripts/ci`、`.github/workflows/ci-*.yml`

本文是 TorchTurbo CI 的唯一架构文档。V3、V4、V5 和 workflow 重构文档中的
历史方案已合并到本文，不再单独保留。

## 1. 目标

CI 的主链路是：

```text
变更分类
  -> config + facts
  -> Planner
  -> ExecutionPlan
  -> Executor
  -> JobResult
  -> Gate
```

设计目标：

1. Config 只声明资源、测试范围和运行参数。
2. Facts 只发现仓库中真实存在的测试。
3. Planner 是 config 与 facts 的唯一连接层。
4. ExecutionPlan 是生产域和消费域之间唯一的执行契约。
5. Matrix 和 Executor 只消费 ExecutionPlan。
6. Gate 只根据 Plan 和 JobResult 做最终判断。
7. 镜像域与执行域只通过 `RuntimeImage`、`ImageSpec`、
   `ResolvedImage` 和 `ImageBuildResult` 交换数据。
8. 不引入通用 CI DSL、工作流引擎或假想扩展点。

## 2. 目录分层

```text
scripts/ci/
  __main__.py
  cli.py

  config/
    ci_config.yml
    requirements-ci.txt
    envs/

  contracts/
    base.py
    planner_contract.py
    executor_contract.py
    image_contract.py

  execution/
    producer/
      config.py
      facts.py
      planner.py
      matrix.py
    consumer/
      executor.py
      job_support.py
      process.py
      runtime/
    finalization/
      gate.py

  image/
    image_config.py
    changed_images.py
    build_image.py
    registry.py

  tools/
    changed_files.py
    json_io.py
    repository.py

  tests/
```

所有 workflow 通过统一入口 `python3 -m ci` 调用 Python（`classify`、`plan`、
`execute`、`gate`、`image plan/build/promote`）。

## 3. 数据流

```text
ci_config.yml
  python
  platforms: target、device、runner、image
  venvs
  tests: pytest、integration、timeout、override
  profiles: pull_request、nightly

repository facts
  pytest: path、directory、framework、model_type、device/rank
  integration: suite、case、framework、model_type、device/rank

config + facts
        |
      Planner
        |
  ExecutionPlan
        |
  matrix / Executor
        |
    JobResult
        |
       Gate
```

## 4. 配置模型

当前配置文件：

```text
scripts/ci/config/ci_config.yml
```

顶层配置：

```python
@dataclass(frozen=True)
class CiConfig:
    platforms: dict[str, PlatformConfig]
    venvs: dict[str, VenvConfig]
    tests: TestsConfig
    profiles: dict[str, list[ProfileSelection]]
    runtime_images: dict[str, RuntimeImage]
```

`VenvSpec` 只描述依赖环境。executor 使用当前进程的 Python 创建 venv，
`ci_config.yml` 和 plan contract 都不重复声明 Python 版本。

`runtime_images` 是从 `platforms.*.images.*` 派生的运行时视图，不出现在 YAML
中。

关键类型：

```python
@dataclass(frozen=True)
class PlatformConfig:
    device: str
    runner: RunnerConfig
    images: dict[str, ImageConfig]

@dataclass(frozen=True)
class ProfileSelection:
    image: str
    pytest_dirs: list[str] | None = None
    integration_cases: list[str] | None = None
```

Profile 规则：

- `pull_request` 和 `nightly` 必须存在。
- 每个 profile 至少有一个 image selection。
- `pytest_dirs` 只能使用 `all` 或 `tests/unit_tests` 下的一级目录。
- `integration_cases` 使用 `<suite>/<case>`，或使用 `all`。
- 一个 profile 中不能重复选择同一镜像。

## 5. Facts

Facts 只描述仓库中实际存在的测试，不读取 image、runner、venv 或 profile。

### 5.1 Pytest Facts

扫描范围：

```text
tests/unit_tests/test_*.py
```

事实模型：

```python
@dataclass(frozen=True)
class PytestFact:
    path: str
    directory: str | None
    framework: str | None
    model_type: str | None
    ranks_by_device: Mapping[str, int]
```

`ranks_by_device` 由 collection item 最终 marker 聚合得到，不从测试源码推断。

路径分类：

```text
tests/unit_tests/<directory>/...               -> directory
tests/unit_tests/adapters/<framework>/...      -> adapters + framework
tests/unit_tests/models/<model_type>/...       -> models + model_type
```

adapter framework 保留真实目录名，例如 `msswift` 和
`llamafactory_v0`。Venv 归一化由 Planner 完成。

事实采集使用 pytest collection plugin：

```bash
pytest --collect-only \
  -p ci.tools.collect_plugin \
  --collect-json <facts.json>
```

插件从每个 `CollectedItem` 输出：

```text
nodeid
file
effective markers
params
```

`facts.py` 只消费插件生成的 JSON，不再解析测试源码。

设备来源：

- 显式 marker：`cpu`、`npu`、`gpu`
- 多卡 marker：`multi_npu`、`multi_gpu`
- 无设备 marker 时默认 CPU

rank 来源只有：

- 显式 `pytest.mark.ranks(n)`
- 未声明时默认 1

约束：

- `multi_npu`、`multi_gpu` 必须声明 `ranks(n)`，且 `n >= 2`。
- CPU 多进程测试暂不强制声明 ranks，因为 CPU runner 容量固定。
- 不再从 `require_npus(n)`、`mp.spawn(nprocs=n)`、
  `init_process_group(world_size=n)` 或 parametrize 参数猜测 rank。

当前 `facts.py` 中的 AST marker 扫描、`_PytestRankVisitor` 和 rank 猜测属于
迁移前实现，在 collection plugin 接入后必须删除。Facts 的正式输入只有 pytest
collection 结果和配置文件中的路径选择。

### 5.2 多卡识别的外部参考

vllm-ascend 不通过 `multi_npu` marker 判断多卡。E2E 测试目录本身就是资源
维度：

```text
tests/e2e/pull_request/one_card
tests/e2e/pull_request/two_card
tests/e2e/pull_request/four_card
tests/e2e/pull_request/eight_card
```

CUDA/NPU 数量通过路径正则映射到逻辑 partition，再映射到固定 runner label：

```text
two_card  -> a3-2 -> linux-aarch64-a3-800i-2
four_card -> a3-4 -> linux-aarch64-a3-800i-4
```

少量资源需求与目录不一致的用例使用单独文件级正则覆盖。Nightly 配置也直接
声明 `linux-aarch64-a3-800i-2/4/8/16`。

这个方案的前提是目录表达资源形态。TorchTurbo 当前不能直接照搬：

```text
tests/unit_tests/engine/
tests/unit_tests/models/
tests/unit_tests/adapters/
tests/unit_tests/ops/
```

这些目录表达的是功能域，不是卡数。同一个 `engine`、`models` 或 `modules`
目录下同时存在 CPU、NPU、单卡和多卡测试。如果按目录映射 runner，会把
单卡和 CPU 测试错误路由到多卡资源，也会让新增测试因为目录位置改变资源语义。

TorchTurbo 应采用混合模型：

1. 目录继续负责 suite 和测试范围选择。
2. 设备 marker 负责 CPU、NPU、GPU 分流。
3. `multi_npu`、`multi_gpu` 配合显式 `ranks(n)` 负责资源容量。
4. pytest collection plugin 负责读取 pytest 解析后的最终 marker。
5. 不为每张卡数复制 `one_card`、`two_card`、`four_card` 功能目录。

只有在确实需要按资源形态整体执行的大规模 E2E suite 中，才采用
vllm-ascend 的目录路由模式。普通 `tests/unit_tests` 继续以功能目录为主。

### 5.3 Integration Facts

扫描：

```text
tests/integration_tests/test_suite/*_suite.py
```

Facts 对每个 suite 执行：

```bash
python tests/integration_tests/scripts/run_tests.py \
  --suite <suite> --list-cases --json
```

每个 case 必须提供：

- `case_id`
- `model_type`
- `ranks`
- `compare=true`
- `update_golden=false`
- `compare=true` 时提供存在的 golden 文件

## 6. Planner

Planner 负责所有关联和聚合决策：

1. 根据 profile 选择 image 和测试范围。
2. 将 `RuntimeImage` 解析为 digest-pinned `ResolvedImage`。
3. 根据 facts 选择 device、rank 和测试路径。
4. 解析 venv。
5. 从满足 rank 的 runner capacities 中选择最小值。
6. 聚合 pytest Job。
7. 为 integration case 生成 Job。
8. 计算 timeout。
9. 生成并校验 ExecutionPlan。

支持的计划过滤：

- `image_filter`
- `target_filter`
- `image_bindings`：`image_id -> digest_ref`

当普通代码 PR 没有显式提供镜像引用时，Planner CLI 会解析容器镜像的 content
tag 为 digest 引用。Image PR 和 manual workflow 可以通过 `--image-binding`
直接传入已构建镜像的 `IMAGE_ID=DIGEST_REF`。

### 6.1 Venv 解析

framework 归一化：

```text
msswift         -> msswift
swift           -> msswift
llamafactory_v0 -> llamafactory_v0
llamafactory    -> llamafactory_v0
```

当前解析顺序：

1. path 或 case override
2. `<model_type>_<framework>`
3. framework
4. model_type
5. default

### 6.2 Pytest Job 聚合

聚合 key：

```python
(
    device,
    target,
    image.image_id,
    venv_name,
)
```

directory、rank 和 suite 不进入 Job 聚合 key：

- directory 用于测试选择和 Task 分组。
- rank 用于 runner capacity 选择。
- 同一个 Job 内按测试目录生成多个 TestTask。

### 6.3 Runner 选择

Runner 按 target 配置。

```text
capacity >= required ranks
```

满足条件的 capacities 中选择最小值。固定 label 必须只有一个 capacity；
动态 label 使用 `label_prefix + capacity`。

## 7. 执行契约

```python
@dataclass(frozen=True)
class Runtime:
    device: str
    target: str
    ranks: int
    runner_label: str
    container_options: str
    image: ResolvedImage
    venv: VenvSpec

@dataclass(frozen=True)
class Job:
    id: str
    kind: str
    timeout_minutes: int
    runtime: Runtime
    tasks: tuple[TestTask, ...]

@dataclass(frozen=True)
class ExecutionPlan:
    plan_id: str
    ci_type: str
    jobs: tuple[Job, ...]
```

`plan_id` 是 Plan 内容的 digest。加载 Plan 时会重新计算并校验。

`change_mode` 属于 workflow 路由信息，不属于 ExecutionPlan。由外层
workflow 判断是否需要调用测试计划；Planner 只根据配置、facts 和过滤条件
生成 jobs。

Task 类型：

- `PytestSpec`：目录、文件列表、pytest marker
- `IntegrationSpec`：suite、case、framework、runner script

## 8. Executor 与 Gate

Executor 执行单个 Job 并写入 `job-result.json`。

Job 状态：

```text
passed
failed
cancelled
infra_error
```

不提供 Job 级 skip。平台不可用应表现为失败、取消或基础设施错误，不能伪装成
成功。

pytest 用例级 skipped 仍记录在 `TaskEvidence.tests_skipped` 中。如果一个
pytest task 收集到的用例全部被 skip，Gate 判定失败。

Gate 校验：

- Plan 内是否存在重复 pytest route
- JobResult 是否缺少、重复或超出 Plan
- `plan_id`、Job kind、Runtime 是否一致
- passed Job 是否覆盖全部 Task
- pytest evidence 是否存在
- pytest 是否执行了 0 个用例或全部 skip
- integration 是否产生 artifact
- failed、cancelled、infra_error 是否有失败证据

Gate 输出 `GateDecision`，包含 summary 和结构化 failures。

## 9. 镜像域

镜像逻辑 ID：

```text
<target>-<variant>
```

例如：

```text
platforms.npu-a3.images.cann90
  -> npu-a3-cann90
```

镜像类型：

- `host`：直接使用宿主 runner，允许空 `ref`
- `container`：必须配置 `build` 和 `publish`

### 9.1 数据模型

```python
@dataclass(frozen=True)
class RuntimeImage:
    image_id: str
    target: str
    kind: str
    ref: str = ""

@dataclass(frozen=True)
class ImageSpec:
    image_id: str
    target: str
    repository: str
    alias: str
    dockerfile: str
    platform: str
    content_hash: str
    ci_build_args: Mapping[str, str]

@dataclass(frozen=True)
class ResolvedImage:
    image_id: str
    target: str
    kind: str
    ref: str
```

`ImageSpec` 是完整的构建规格，不再存在独立的 `ImagePlan`。

Content identity 只包含：

- Dockerfile 内容
- platform

`ci_build_args` 和 publish alias 不参与 content hash。

派生值：

```text
content_tag = alias 去掉 -base 后的前缀 + content hash 前 12 位
content_ref = repository:content_tag
```

Registry 返回的 manifest digest 必须构造为 `ResolvedImage`。执行域只接受：

```text
repository@sha256:<64 lowercase hex>
```

## 10. Workflow 入口

| Workflow | 触发 | 职责 |
|---|---|---|
| `ci-checks-pr.yml` | PR、push main、manual | PR title 与变更 Python 的 ruff 检查 |
| `ci-pr.yml` | PR | code/docs PR 路由、共享测试管线、`ci-gate` |
| `ci-test-pipeline.yml` | workflow_call | Plan、CPU/accelerator、Gate |
| `ci-image-pr.yml` | Dockerfile PR | 镜像选择、可选 CPU precheck、候选镜像流水线、`image-gate` |
| `ci-image-pipeline.yml` | workflow_call、manual | 单镜像 build/reuse；manual 按 Dockerfile 构建/复用，按需测试并 promote |
| `ci-image-promote.yml` | workflow_call、manual、push main | 将已验证 digest 或合入镜像的已有 content tag 提升到稳定 alias |
| `ci-nightly.yml` | manual | nightly profile 全量测试 |

Nightly 自动 schedule 当前未启用。

Workflow 只负责：

- trigger、permission、concurrency
- checkout、Python setup
- matrix 展开
- artifact 上传和下载
- Job 依赖与最终状态接线

测试选择、镜像选择、结果校验和 Gate 策略由 Python 负责。

## 11. 变更分类

支持的模式：

```text
code
docs_only
image
```

规则：

- 无变更视为 `code`
- 只有文档为 `docs_only`
- 任意 `docker/**/Dockerfile*` 变化为 `image`
- 无 Dockerfile、存在非文档文件为 `code`
- 其余为 `docs_only`

普通 PR workflow 通过 `paths-ignore` 排除 Dockerfile，Dockerfile PR 由 image
workflow 处理。Dockerfile 与其他代码同时变化时仍为 `image`：
`ci-image-pr.yml` 在存在代码改动时运行 CPU precheck，并由候选镜像 pipeline
运行该镜像对应的测试。CPU/NPU 用例筛选、Plan、执行和 Gate 复用同一测试
workflow；不再存在 `mixed` 模式。

## 12. Workflow 执行原则

1. 每个入口只做一次变更分类。
2. 每个入口只生成一次执行 Plan。
3. Matrix 不重新解释 config 或 facts。
4. Executor 失败通过退出码传递，不在 workflow 中重复判断。
5. 最终 Gate 是唯一合并判断点。
6. Image build 和 alias promotion 不进入普通测试 Job 图。
7. Fork image PR 必须在 checkout PR code 前通过
   `ci:image:build` label 审批。

## 13. 本地验证

```bash
python -m pytest scripts/ci/tests -q
ruff check scripts/ci
python -m compileall -q scripts/ci
git diff --check
```

## 14. 非目标

- 不引入通用 CI DSL。
- 不合并镜像域和执行域的职责。
- 不把测试选择或 Gate 策略搬到更多 shell。
- 不为假想复用引入通用 workflow 引擎。
- 不恢复 Job 级 skip。
