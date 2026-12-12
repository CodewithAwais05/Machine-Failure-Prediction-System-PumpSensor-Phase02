
"""Streamlit-safe animated neural background and Phase-03 architecture."""
from __future__ import annotations

import os
from pathlib import Path
import streamlit as st

_ASSET = Path(__file__).resolve().parent / "assets" / "neural_network.js"


def inject(enabled: bool | None = None) -> None:
    if enabled is None:
        enabled = os.getenv(
            "PUMPSENSOR_NEURAL_UI", "1"
        ).strip().lower() not in {"0", "false", "no", "off"}

    if not enabled:
        return

    try:
        script = _ASSET.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return

    st.html(f"""
<div id="pumpsensor-neural-visual-layer" aria-hidden="true">
    <canvas id="pumpsensor-neural-canvas"></canvas>
</div>

<style>
#pumpsensor-neural-visual-layer {{
    position: fixed !important;
    inset: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    z-index: 0 !important;
    pointer-events: none !important;
    overflow: hidden !important;
    opacity: .85 !important;
}}

#pumpsensor-neural-canvas {{
    width: 100% !important;
    height: 100% !important;
    display: block !important;
}}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {{
    background-color: transparent !important;
}}

[data-testid="stMain"] {{
    position: relative !important;
    z-index: 1 !important;
}}

[data-testid="stSidebar"] {{
    position: relative !important;
    z-index: 2 !important;
}}

@media (prefers-reduced-motion: reduce) {{
    #pumpsensor-neural-visual-layer {{
        opacity: .35 !important;
    }}
}}
</style>

<script>
{script}
</script>
""", unsafe_allow_javascript=True)


def architecture_diagram() -> None:
    """Conceptual Phase-03 architecture diagram."""
    st.markdown("""
<div class="ps03-flow">
 <div class="ps03-flow-title">PHASE-03 · DEEP LEARNING PIPELINE</div>
 <div class="ps03-flow-grid">
  <div class="ps03-node">
   <small>01 · INPUT</small>
   <b>Sensor telemetry</b>
   <span>Industrial time series</span>
  </div>
  <i>→</i>
  <div class="ps03-node">
   <small>02 · PREPARE</small>
   <b>Scale &amp; window</b>
   <span>Chronological sequences</span>
  </div>
  <i>→</i>
  <div class="ps03-node neural">
   <small>03 · LEARN</small>
   <b>ANN / DNN / LSTM</b>
   <span>PyTorch neural layers</span>
   <div class="ps03-layers">
    <em></em><em></em><em></em><em></em><em></em>
   </div>
  </div>
  <i>→</i>
  <div class="ps03-node">
   <small>04 · OUTPUT</small>
   <b>Failure probability</b>
   <span>Early-warning score</span>
  </div>
 </div>
 <div class="ps03-note">
  CONCEPTUAL MODEL FLOW · SEE MODEL VERSION DETAILS FOR THE SELECTED ARCHITECTURE
 </div>
</div>

<style>
.ps03-flow {
    margin: .8rem 0 1.2rem;
    padding: 1.1rem;
    border: 1px solid rgba(86,190,255,.23);
    border-radius: 18px;
    background: linear-gradient(135deg,rgba(18,54,82,.55),rgba(35,24,65,.4));
    backdrop-filter: blur(12px);
}
.ps03-flow-title {
    font: 800 .7rem ui-monospace,monospace;
    letter-spacing: .16em;
    color: #69cfff;
    margin-bottom: 1rem;
}
.ps03-flow-grid {
    display: flex;
    align-items: stretch;
    gap: .55rem;
}
.ps03-node {
    min-width: 0;
    flex: 1;
    padding: .85rem .7rem;
    border: 1px solid #5ebef544;
    border-radius: 13px;
    background: linear-gradient(145deg,#23689155,#2d2c6440);
    display: flex;
    flex-direction: column;
    gap: .35rem;
}
.ps03-node small {
    font: 700 .62rem ui-monospace,monospace;
    color: #62d0ff;
}
.ps03-node b {font-size: .83rem;line-height: 1.3}
.ps03-node span {font-size: .7rem;opacity: .8}
.ps03-flow-grid > i {
    align-self: center;
    color: #63cfff;
    font-style: normal;
}
.ps03-node.neural {border-color: #9d70ff90}
.ps03-layers {display:flex;gap:6px;margin-top:.35rem}
.ps03-layers em {
    width:7px;height:7px;border-radius:50%;
    background:#73d9ff;
    box-shadow:0 0 9px #56bfff;
    animation:ps03pulse 1.8s ease-in-out infinite alternate;
}
.ps03-layers em:nth-child(2){animation-delay:.2s}
.ps03-layers em:nth-child(3){animation-delay:.4s}
.ps03-layers em:nth-child(4){animation-delay:.6s}
.ps03-layers em:nth-child(5){animation-delay:.8s}
.ps03-note {
    margin-top:.9rem;
    font:600 .59rem ui-monospace,monospace;
    color:#67cfff;
    line-height:1.6;
}
@keyframes ps03pulse {
    from {opacity:.35;transform:scale(.8)}
    to {opacity:1;transform:scale(1.35)}
}
@media(max-width:760px) {
    .ps03-flow-grid {flex-direction:column}
    .ps03-flow-grid > i {transform:rotate(90deg);align-self:center}
}
@media(prefers-reduced-motion:reduce) {
    .ps03-flow * {animation:none!important}
}
</style>
""", unsafe_allow_html=True)
