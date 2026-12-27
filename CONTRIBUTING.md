# Contributing to PumpSensor Phase 02

Thank you for helping improve PumpSensor. This guide describes a cautious workflow for making changes while keeping the existing application stable.

## Scope

Phase 02 contains the Scikit-learn training and prediction workflow, the Streamlit interface, the Flask API, and supporting data-access utilities. Before changing a component, review its existing implementation and the relevant guide in [docs/](docs/).

Prefer small, focused changes. Documentation improvements are welcome and should remain separate from behavioral code changes whenever possible.

## Development setup

1. Clone the repository and enter its directory.
2. Create and activate a Python virtual environment.
3. Install the pinned project dependencies from `requirements.txt`.
4. Create a local `.env` file for any required configuration.

See the [README installation and configuration instructions](README.md#getting-started) for the supported commands and environment variables.

Never commit API keys, passwords, tokens, private datasets, or local environment files.

## Branch and pull-request workflow

1. Start from an up-to-date `main` branch.
2. Create a descriptive branch for the task, such as `docs/update-api-guide` or `fix/csv-validation`.
3. Keep each change focused and avoid unrelated formatting or generated-file updates.
4. Review the complete diff before committing.
5. Run the relevant checks and describe exactly what was and was not tested.
6. Open a pull request against `main`, explaining the motivation, files changed, validation performed, and any known limitations.

Do not merge a pull request until its changes have been reviewed and the project owner has approved the merge.

## Quality and safety checks

The repository's GitHub Actions workflow currently performs a Python compile check:

```bash
python -m compileall -q app.py src tests
```

This catches Python syntax/compilation errors; it does not prove that the application, API, model pipeline, or user workflows behave correctly.

For changes that affect behavior, also run the relevant existing tests and perform a focused manual check where practical. Do not claim that a test passed unless it was actually run and its result was checked.

Be especially careful with:
- target construction, time ordering, and leakage prevention;
- training/test separation and threshold selection;
- model artifact formats and compatibility;
- required prediction feature names and ordering;
- API authentication and environment configuration.

Training commands may write or replace files under `outputs/models/`. Review the command and its effects before running training, and do not commit generated artifacts unless the task explicitly requires them.

## Documentation conventions

- Use clear headings and concise instructions.
- Keep commands copyable and specify the directory from which they should run.
- Update links when a documented file is moved or renamed.
- Distinguish verified behavior from recommendations or planned work.
- Avoid including credentials, private operational data, or unsupported performance claims.

## Pull-request checklist

- [ ] The change is limited to the intended scope.
- [ ] No secrets or unrelated generated files are included.
- [ ] Documentation matches the current repository where verified.
- [ ] Relevant checks were run, and their results are reported accurately.
- [ ] The diff has been reviewed before requesting approval.
