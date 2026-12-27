# Phase 02 Change and Validation Workflow

This note is a practical reference for planning changes to the PumpSensor Phase 02 repository. It complements the root [contribution guide](../CONTRIBUTING.md) and [project README](../README.md).

## 1. Classify the change before editing

| Change type | Typical files | Suggested validation |
|---|---|---|
| Documentation | `README.md`, `docs/*.md` | Check Markdown, links, commands, and consistency with the code |
| User-interface behavior | `app.py`, UI modules under `src/` | Compile check and a focused Streamlit walkthrough |
| API behavior | API and client modules under `src/` | Compile check and focused health/authentication/request checks |
| Data preparation or features | Data and feature modules under `src/ml/` | Compile check plus tests for schema, timestamps, and target construction |
| Model training or evaluation | Training, pipeline, and evaluation modules under `src/ml/` | Tests plus a controlled training/evaluation run |
| Prediction or artifacts | Prediction modules and model metadata | Tests for feature compatibility, loading, and output schema |

The table is a planning aid, not a claim that every listed test is already automated.

## 2. Protect the existing workflow

Before changing behavior:

- Read the relevant module and its linked documentation.
- Identify the inputs, outputs, configuration, and files that the change may affect.
- Preserve existing interfaces unless an intentional migration is part of the task.
- Avoid changing the training data, saved model files, or default configuration for a documentation-only task.
- Keep experimental work on a separate branch.

For model-related work, verify that the chronological split and leakage safeguards remain intact. Do not use the held-out test partition to tune models or select an operating threshold.

## 3. Validate in proportion to risk

### Documentation-only changes

- Confirm that file paths and links exist.
- Check that command examples match the repository instructions.
- Confirm that no source code, configuration, or generated artifacts changed.

### Python changes

Run the repository's compile check from the project root:

```bash
python -m compileall -q app.py src tests
```

Then run relevant tests and focused manual checks for the changed workflow. A successful compile check alone is not a runtime test.

### Training and artifact changes

Training may create or replace model files. Use a controlled environment and inspect the output directory before and after the run. Record the configuration and data split used when reporting results. Never describe an unexecuted experiment as successful.

## 4. Report the result clearly

A useful change summary states:

1. Why the change was made.
2. Which files or user-facing workflows changed.
3. Which validation commands were actually run.
4. The observed result of each check.
5. Any remaining risk, limitation, or manual verification still needed.

This makes review easier and helps maintain a reliable record of the project's evolution.
