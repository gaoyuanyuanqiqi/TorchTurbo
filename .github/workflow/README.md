# CI Workflow V2

This directory is the staging area for the fully independent V2 workflow set.
GitHub does not execute files under `.github/workflow`.

Promotion mapping:

```text
workflow/*.yml              -> .github/workflows/
workflow/actions/setup-ci   -> .github/actions/setup-ci
```

The V2 files only reference V2 entry points, V2 reusable workflows, and the V2
setup action. Existing `ascend-*` workflows are not part of this design.

All workflow-to-Python calls use the unified CLI:

```text
python3 -m scripts.ci classify ...
python3 -m scripts.ci plan ...
python3 -m scripts.ci execute ...
python3 -m scripts.ci gate ...
python3 -m scripts.ci image plan ...
python3 -m scripts.ci image build ...
python3 -m scripts.ci image sync-aliases ...
```

## Entry Points

```text
ci-checks-pr.yml     PR title and changed-Python checks
ci-pr.yml            code, mixed, and docs PR orchestration
ci-image-pr.yml      Dockerfile and mixed PR orchestration
ci-nightly.yml       full nightly test run
```

Reusable workflows:

```text
ci-test-pipeline.yml   plan -> CPU/NPU -> gate
ci-image-pipeline.yml  build/reuse -> ci-test-pipeline
```

## Routing

| PR changes | `ci-pr.yml` | `ci-image-pr.yml` | Test owner |
|---|---|---|---|
| Code | Plan and run PR profile | Not triggered | `ci-pr.yml` |
| Dockerfile only | Not triggered | Build and candidate test | `ci-image-pr.yml` |
| Dockerfile and code | Empty plan and green gate | Build and candidate test | `ci-image-pr.yml` |
| Docs only | Empty plan and green gate | Not triggered | None |

The planner is the final routing authority. A non-`code` change mode always
produces a ready plan with zero jobs.

## Required Checks

The stable code-side checks are:

```text
check-title
ruff
ci-gate
```

`ci-gate` is emitted for code, mixed, and docs PRs that trigger `ci-pr.yml`. A
Dockerfile-only PR does not trigger `ci-pr.yml`, so image PR merge control must use
`image-gate`, labels, and CODEOWNERS rather than requiring `ci-gate` globally.

The two workflow concurrency groups must stay distinct:

```text
ci-pr-<number>
ci-image-pr-<number>
```

Dispatch and gate jobs run on GitHub-hosted runners. CPU and accelerator matrix
jobs run on the runner labels emitted by the planner.
