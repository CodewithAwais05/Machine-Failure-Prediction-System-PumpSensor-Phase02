"""Optional neural-network-inspired visual layer for PumpSensor.

This module is presentation-only. It does not inspect, call, or modify the
prediction pipeline, model artifacts, API, data, or theme configuration.

Integration (in app.py):
    from src import neural_ui
    ...
    theme.inject(current_theme)
    neural_ui.inject()  # optional decorative layer
    ui_fix.inject()     # keep this after the visual layer

Disable with environment variable PUMPSENSOR_NEURAL_UI=0.
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

_ASSET = Path(__file__).resolve().parent / "assets" / "neural_network.js"
_ROOT_ID = "pumpsensor-neural-visual-layer"


def _enabled_by_environment() -> bool:
    """Enabled by default; set PUMPSENSOR_NEURAL_UI=0/false/off to disable."""
    value = os.getenv("PUMPSENSOR_NEURAL_UI", "1").strip().lower()
    return value not in {"0", "false", "no", "off", "disabled"}


def inject(enabled: bool | None = None) -> None:
    """Inject a decorative, click-through canvas behind the Streamlit UI.

    Safe to call on every Streamlit rerun. The JavaScript disposes any previous
    canvas/animation instance before creating a new one. Missing assets or
    unsupported Streamlit HTML support fail closed without affecting the app.
    """
    if enabled is None:
        enabled = _enabled_by_environment()
    if not enabled:
        return

    try:
        script = _ASSET.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return

    # Streamlit >= 1.50 is already required by this repository. st.html places
    # the markup in the app document (unlike components.html's isolated iframe).
    html = f"""
<div id="{_ROOT_ID}" aria-hidden="true">
  <canvas id="pumpsensor-neural-canvas"></canvas>
</div>
<style>
  #{_ROOT_ID} {{
    position: fixed !important;
    inset: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    z-index: 0 !important;
    overflow: hidden !important;
    pointer-events: none !important;
    contain: strict;
    opacity: .72;
  }}
  #{_ROOT_ID} canvas {{
    display: block;
    width: 100%;
    height: 100%;
    pointer-events: none !important;
  }}
  /* Keep all real dashboard surfaces above the decorative canvas. */
  .stApp > header,
  .stApp [data-testid="stMain"],
  .stApp [data-testid="stSidebar"],
  .stApp [data-testid="stBottom"] {{
    position: relative;
    z-index: 1;
  }}
  @media (prefers-reduced-motion: reduce) {{
    #{_ROOT_ID} {{ opacity: .18; }}
  }}
</style>
<script>
{script}
</script>
"""
    try:
        st.html(html, unsafe_allow_javascript=True)
    except (AttributeError, TypeError, RuntimeError):
        # Fail gracefully on a Streamlit build without the required st.html API.
        return


def architecture_diagram(
    *,
    title: str = "Illustrative predictive-maintenance flow",
    show_caption: bool = True,
) -> None:
    """Render an optional, clearly illustrative system-flow diagram.

    This is a conceptual pipeline illustration, not a representation of the
    actual fitted Scikit-learn estimator or its internal architecture.
    """
    import html as _html

    safe_title = _html.escape(str(title))
    st.markdown(
        f"""
<div class="ps-neural-architecture" role="img"
     aria-label="Illustrative flow from pump sensors through feature engineering and a Scikit-learn model to risk output">
  <div class="ps-neural-architecture__heading">{safe_title}</div>
  <div class="ps-neural-architecture__flow">
    <div class="ps-neural-node"><span>01</span><b>Sensor inputs</b><small>Telemetry</small></div>
    <i aria-hidden="true">→</i>
    <div class="ps-neural-node"><span>02</span><b>ETL &amp; features</b><small>Validated data</small></div>
    <i aria-hidden="true">→</i>
    <div class="ps-neural-node"><span>03</span><b>ML inference</b><small>Scikit-learn</small></div>
    <i aria-hidden="true">→</i>
    <div class="ps-neural-node"><span>04</span><b>Risk output</b><small>Failure probability</small></div>
  </div>
  <div class="ps-neural-architecture__note">CONCEPTUAL SYSTEM FLOW · NOT A DEEP NEURAL NETWORK</div>
</div>
<style>
.ps-neural-architecture {{
  border: 1px solid rgba(70, 190, 255, .24);
  border-radius: 16px;
  padding: 1rem 1.1rem;
  margin: .5rem 0 1rem;
  background: linear-gradient(135deg, rgba(14, 35, 60, .32), rgba(18, 24, 48, .18));
  box-shadow: inset 0 1px 0 rgba(255,255,255,.04), 0 12px 32px rgba(0,0,0,.08);
  backdrop-filter: blur(10px);
}}
.ps-neural-architecture__heading {{
  font-weight: 700; margin-bottom: .85rem; letter-spacing: .01em;
}}
.ps-neural-architecture__flow {{
  display: flex; align-items: stretch; justify-content: space-between; gap: .55rem;
}}
.ps-neural-node {{
  min-width: 0; flex: 1; padding: .8rem .7rem; border-radius: 12px;
  border: 1px solid rgba(74, 190, 255, .28);
  background: linear-gradient(145deg, rgba(25, 85, 125, .20), rgba(55, 45, 110, .13));
  display: flex; flex-direction: column; gap: .25rem;
}}
.ps-neural-node span {{ color: #55cfff; font: 700 .72rem ui-monospace, monospace; }}
.ps-neural-node b {{ font-size: .86rem; line-height: 1.3; }}
.ps-neural-node small {{ opacity: .68; font-size: .72rem; }}
.ps-neural-architecture__flow > i {{ align-self: center; color: #58cfff; font-style: normal; }}
.ps-neural-architecture__note {{
  margin-top: .8rem; font: 600 .64rem ui-monospace, monospace;
  letter-spacing: .12em; color: #58cfff; opacity: .72;
}}
@media (max-width: 680px) {{
  .ps-neural-architecture__flow {{ flex-direction: column; }}
  .ps-neural-architecture__flow > i {{ transform: rotate(90deg); }}
}}
@media (prefers-reduced-motion: reduce) {{
  .ps-neural-architecture * {{ animation: none !important; transition: none !important; }}
}}
</style>
""",
        unsafe_allow_html=True,
    )
