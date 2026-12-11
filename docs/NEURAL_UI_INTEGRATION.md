# PumpSensor Neural UI add-on

This package adds an optional, presentation-only neural-network visual layer.
It does not change model code, prediction behavior, ETL, API calls, storage,
existing themes, pages, widgets, or workflows.

## Files in this package

Copy these files into the root of your existing repository, preserving paths:

- `src/neural_ui.py` — Streamlit integration helper and optional illustrative flow.
- `src/assets/neural_network.js` — local canvas animation; no CDN or third-party JS.
- `docs/NEURAL_UI_INTEGRATION.md` — this guide.

## Minimal integration

In `app.py`, add the import alongside the existing `src` imports:

```python
from src import neural_ui  # noqa: E402
```

Find the existing initialization block (the current repository has this order):

```python
theme.inject(current_theme)
ui_fix.inject()
```

Change only those two lines to:

```python
theme.inject(current_theme)
neural_ui.inject()  # decorative layer only; keep before ui_fix
ui_fix.inject()
```

Do not move or change any other initialization. `ui_fix.inject()` must remain
after the new layer. No other `app.py` edits are required.

## Enable / disable

Enabled by default after integration. Disable locally:

**PowerShell**
```powershell
$env:PUMPSENSOR_NEURAL_UI = "0"
streamlit run app.py
```

**Git Bash**
```bash
PUMPSENSOR_NEURAL_UI=0 streamlit run app.py
```

Enable explicitly with `PUMPSENSOR_NEURAL_UI=1`. On Streamlit Community Cloud,
add `PUMPSENSOR_NEURAL_UI = "1"` or `"0"` to app secrets only if you prefer an
explicit setting; otherwise the default is enabled.

## Optional illustrative system diagram

At any existing page location where an optional visual is appropriate:

```python
neural_ui.architecture_diagram()
```

This renders a conceptual flow: sensor inputs → ETL/features → Scikit-learn
inference → risk output. It is labelled as illustrative and does not claim the
fitted estimator is a deep neural network. It is not added automatically, so
existing page layouts remain unchanged.

## Compatibility and performance

- Uses the repository's existing Streamlit dependency (`streamlit>=1.50`).
- Uses local JavaScript; no CDN, package install, or network request.
- Canvas is fixed, decorative, and `pointer-events: none`.
- Animation is capped at 30 FPS and device pixel ratio at 1.5.
- Re-injection disposes the previous animation frame and resize listener.
- `prefers-reduced-motion` displays a static network.
- Missing JS or unsupported `st.html` safely disables the decoration.

## Smoke test

1. Copy the two `src/` files into the existing repository.
2. Add the one import and one `neural_ui.inject()` call as shown above.
3. Run `python -m compileall -q src`.
4. Run `streamlit run app.py`.
5. Navigate through all existing sidebar pages and test all buttons, forms,
   uploads, downloads, sliders, and selectboxes.
6. Set `PUMPSENSOR_NEURAL_UI=0`, restart Streamlit, and confirm the layer is gone.
7. Optionally enable reduced motion in the operating system and reload.

No ML training, prediction, ETL, API, or data migration is part of this change.
