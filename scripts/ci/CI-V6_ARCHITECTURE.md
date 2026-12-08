# CI V6 Architecture

## 1. 总体分层

```text
base      -> 通用契约与诊断
config    -> 声明平台、镜像、venv、测试默认值和 profile
facts     -> 发现测试文件与 integration case
planner   -> 连接 config + facts，生成 ExecutionPlan
matrix    -> 将 ExecutionPlan 投影为 workflow matrix
consumer  -> 按 ExecutionPlan 执行并汇总结果
```

数据流：

```text
ci_config.yml
  python
  platforms: target、device、runner、image
  venvs
  tests: timeout、override
  profiles: PR/Nightly 选择哪些 image 和测试

facts
  pytest: path、directory、framework、model_type、device/rank
  integration: suite、case、framework、model_type、device/rank

config + facts
        |
      planner
        |
  ExecutionPlan
        |
  matrix / consumer
```

## 2. 职责边界

### Config

只声明资源和执行范围，不扫描测试。

```python
@dataclass(frozen=True)
class CiConfig:
    python: str
    platforms: dict[str, PlatformConfig]
    venvs: dict[str, VenvConfig]
    tests: TestsConfig
    profiles: dict[str, list[ProfileSelection]]
    runtime_images: dict[str, RuntimeImage]
```

关键配置：

```python
@dataclass(frozen=True)
class PlatformConfig:
    device: str
    runner: RunnerConfig
    images: dict[str, ImageConfig]

@dataclass(frozen=True)
class PytestConfig:
    timeout_minutes: dict[str, int]
    overrides: dict[str, OverrideConfig]

@dataclass(frozen=True)
class IntegrationSuiteConfig:
    timeout_minutes: dict[str, int]
    overrides: dict[str, OverrideConfig]

@dataclass(frozen=True)
class ProfileSelection:
    image: str
    pytest_dirs: list[str] | None = None
    integration_cases: list[str] | None = None
```

Config 不负责：

- 发现真实测试文件
- 选择具体 runner capacity
- 解析最终 venv
- 聚合 Job

### Facts

只描述仓库中真实存在什么。

```python
@dataclass(frozen=True)
class PytestFact:
    path: str
    directory: str | None
    framework: str | None
    model_type: str | None
    ranks_by_device: Mapping[str, int]

@dataclass(frozen=True)
class IntegrationFact:
    suite: str
    case_id: str
    model_type: str
    framework: str
    device: str
    ranks: int
```

`directory` 是 `tests/unit_tests` 下的一级目录，例如 `engine`、`models`、
`adapters`。adapter 的 `framework` 保留真实目录名：

```text
tests/unit_tests/adapters/msswift       -> msswift
tests/unit_tests/adapters/llamafactory_v0 -> llamafactory_v0
```

Facts 不读取 image、runner、venv 或 profile，也不生成 Job。

### Planner

Planner 是 config 与 facts 的唯一连接层：

- 根据 profile 选择 image 和测试范围
- 根据 facts 选择 device、rank 和测试目录
- 解析 venv
- 选择最小可满足 rank 的 runner
- 聚合 Job
- 计算 timeout
- 生成并校验 ExecutionPlan

### Matrix

Matrix 只消费 ExecutionPlan，不重新解释 config 或 facts。

## 3. Image 与 Runner

镜像定义位于：

```text
platforms.<target>.images.<variant>
```

运行时 ID 为：

```text
<target>-<variant>
```

例如：

```text
platforms.npu-a3.images.cann90 -> npu-a3-cann90
```

支持两种镜像：

- `host`：直接使用宿主 runner，`ref` 可以为空
- `container`：必须有 `build` 和 `publish`，执行时必须绑定 digest

Runner 按 target 声明，planner 从满足 rank 的 capacities 中选择最小值。

## 4. Venv 解析

framework 先归一化：

```text
msswift         -> swift
swift           -> swift
llamafactory_v0 -> lf
llamafactory    -> lf
```

解析顺序：

1. override
2. `model_type + framework`
3. framework
4. model_type
5. default

组合键格式：

```text
<model_type>_<framework>
```

示例：

```text
qwen4_exp + swift -> qwen4_exp_swift
qwen4_exp         -> qwen4_exp
unknown           -> default
```

## 5. Job 聚合

Pytest Job 聚合 key：

```python
(
    device,
    target,
    image.image_id,
    venv_name,
)
```

不包含 directory、suite 或 rank。

- `device` 决定 pytest marker
- `target` 决定 runner 和镜像目标
- `image_id` 决定运行环境
- `venv_name` 决定 Python 依赖环境
- directory 只用于测试选择
- rank 只用于 runner capacity 选择

Integration 保持 case 级 Job，因为每个 case 对应独立运行配置和产物。

## 6. 执行契约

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
class PytestSpec:
    directory: str
    test_files: tuple[str, ...]
    device_marker: str

@dataclass(frozen=True)
class IntegrationSpec:
    suite: str
    case_id: str
    framework: str
    runner_script: str
    runner_args: tuple[str, ...] = ()

@dataclass(frozen=True)
class Job:
    id: str
    timeout_minutes: int
    runtime: Runtime
    tasks: tuple[TestTask, ...]
```

`ExecutionPlan` 是生产域和消费域之间唯一的执行契约。

## 7. 设计原则

1. Config 只声明，不扫描测试。
2. Facts 只发现，不解析运行环境。
3. Planner 负责所有 join 和聚合决策。
4. Directory 用于测试选择，不进入 Job 聚合 key。
5. Rank 用于 runner 选择，不进入 Job 聚合 key。
6. Matrix 和 consumer 只消费 ExecutionPlan。
