# CI Workflows V2

This directory contains the GitHub-recognized CI workflows. Python tooling lives
under `scripts/ci`, and the shared composite action lives under
`.github/actions/setup-ci`.

All workflow-to-Python calls use the unified CLI:

```text
python3 -m ci classify ...
python3 -m ci plan ...
python3 -m ci execute ...
python3 -m ci gate ...
python3 -m ci image plan ...
python3 -m ci image build ...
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
ci-image-pipeline.yml  build/reuse and publish the image result artifact
```

## Routing

| PR changes | `ci-pr.yml` | `ci-image-pr.yml` | Test owner |
|---|---|---|---|
| Code | Plan and run PR profile | Not triggered | `ci-pr.yml` |
| Dockerfile only | Not triggered | Build and candidate test | `ci-image-pr.yml` |
| Dockerfile and code | Empty plan and green gate | Build, then CPU and NPU tests | `ci-image-pr.yml` |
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
