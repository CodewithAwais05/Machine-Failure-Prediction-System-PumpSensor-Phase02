"""Phase-02 overview / entry screen for the PumpSensor Streamlit app."""
from __future__ import annotations

import streamlit as st

from src import hero3d, neural_ui, theme


def _enter_workspace() -> None:
    st.session_state["phase02_entered"] = True


def render(current_theme: str) -> None:
    """Render a lightweight, theme-aware introduction before dashboard startup."""
    palette = theme.PALETTES[current_theme]
    theme.inject(current_theme)
    neural_ui.inject()
    hero3d.render(palette=palette, page="landing", height=470)

    st.markdown(
        """
        <style>
        .ps02-intro { text-align:center; margin:.1rem auto 1.35rem; max-width:920px; }
        .ps02-kicker { color:var(--pf-accent); font:700 .72rem ui-monospace,monospace;
            letter-spacing:.19em; text-transform:uppercase; }
        .ps02-heading { font:700 clamp(1.55rem,3vw,2.35rem) 'Sora','Manrope',sans-serif;
            letter-spacing:-.045em; margin:.45rem 0; }
        .ps02-copy { color:var(--pf-muted); font-size:1rem; line-height:1.7; }
        .ps02-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr));
            gap:14px; margin:1.1rem 0 1.4rem; }
        .ps02-card { min-height:150px; padding:19px; border:1px solid var(--pf-border);
            border-radius:17px; background:linear-gradient(145deg,
            color-mix(in srgb,var(--pf-card) 94%,transparent),
            color-mix(in srgb,var(--pf-bg) 88%,transparent));
            box-shadow:var(--pf-shadow); }
        .ps02-num { color:var(--pf-accent); font:700 .72rem ui-monospace,monospace;
            letter-spacing:.13em; }
        .ps02-card h3 { font-size:1rem; margin:.55rem 0 .35rem; }
        .ps02-card p { color:var(--pf-muted); font-size:.84rem; line-height:1.55; margin:0; }
        .ps02-meta { display:flex; flex-wrap:wrap; justify-content:center; gap:8px; margin:.8rem 0 1.2rem; }
        .ps02-pill { border:1px solid var(--pf-border); border-radius:999px; padding:6px 11px;
            color:var(--pf-muted); font-size:.76rem; background:color-mix(in srgb,var(--pf-card) 75%,transparent); }
        @media(max-width:720px) { .ps02-grid { grid-template-columns:1fr; } }
        @media(prefers-reduced-motion:no-preference) {
          .ps02-card { animation:ps02Rise .65s cubic-bezier(.16,1,.3,1) both; }
          .ps02-card:nth-child(2){animation-delay:.08s}.ps02-card:nth-child(3){animation-delay:.16s}
          @keyframes ps02Rise { from{opacity:0;transform:translateY(12px)} to{opacity:1;transform:none} }
        }
        </style>
        <section class="ps02-intro">
          <div class="ps02-kicker">PUMPSENSOR · PHASE 02 · MACHINE LEARNING</div>
          <div class="ps02-heading">From sensor signals to earlier failure warnings.</div>
          <div class="ps02-copy">An end-to-end predictive-maintenance workspace built around authenticated
          Parquet ingestion, chronological model validation and Scikit-learn inference.</div>
          <div class="ps02-meta">
            <span class="ps02-pill">SCIKIT-LEARN</span>
            <span class="ps02-pill">24-HOUR EARLY-WARNING TARGET</span>
            <span class="ps02-pill">PARQUET + AUTHENTICATED API</span>
            <span class="ps02-pill">CHRONOLOGICAL VALIDATION</span>
          </div>
        </section>
        <section class="ps02-grid">
          <article class="ps02-card"><div class="ps02-num">01 / INGEST</div>
            <h3>Sensor data pipeline</h3><p>Extract the next available raw Parquet partition through the authenticated API, then validate and prepare the data.</p></article>
          <article class="ps02-card"><div class="ps02-num">02 / LEARN</div>
            <h3>Train and compare models</h3><p>Build an early-warning target and compare Scikit-learn models using chronological training and validation.</p></article>
          <article class="ps02-card"><div class="ps02-num">03 / INFER</div>
            <h3>Predict and monitor</h3><p>Score individual readings or CSV batches, then inspect model performance and system health.</p></article>
        </section>
        """,
        unsafe_allow_html=True,
    )

    neural_ui.architecture_diagram(
        title="Phase-02 workflow · sensor data to failure-risk output"
    )

    left, center, right = st.columns([1, 2, 1])
    with center:
        st.button(
            "ENTER PHASE-02 WORKSPACE  →",
            type="primary",
            use_container_width=True,
            on_click=_enter_workspace,
            key="phase02_enter_workspace",
        )
        st.caption(
            "The dashboard and live API status checks start after you enter the workspace."
        )

    st.divider()
    c1, c2 = st.columns([2, 1])
    with c1:
        st.caption("PUMPSENSOR / PREDICTIVE MAINTENANCE / PHASE 02")
    with c2:
        selected = st.selectbox(
            "Visual theme",
            theme.THEME_ORDER,
            index=theme.THEME_ORDER.index(current_theme),
            format_func=theme.LABELS.get,
            key="theme_name",
            label_visibility="collapsed",
        )
        if selected != current_theme:
            st.rerun()
