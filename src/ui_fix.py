"""UI stabiliser: loaded AFTER the theme so its rules win.

Why: every click makes Streamlit re-run the script and re-create the widgets. If the
theme animates buttons / radios / expanders (entry animations, shine or ripple
pseudo-elements, custom cursor layers), the control is still "growing" while the
click arrives, so the first clicks are lost and the button looks huge.
This file removes those effects from interactive controls only (charts, spinners
and the progress bar keep their animation) and gives the sidebar a clean, flat
navigation list instead of the oval bubble.
"""

import streamlit as st

_CSS = """
<style>
/* 1. interactive controls: no entry animation, no growth, no pseudo-element overlays */
[data-testid="stButton"], [data-testid="stDownloadButton"], [data-testid="stFormSubmitButton"],
[data-testid="stRadio"], [data-testid="stExpander"], [data-testid="stSelectbox"],
[data-testid="stMultiSelect"], [data-testid="stNumberInput"], [data-testid="stCheckbox"],
[data-testid="stToggle"], [data-testid="stSlider"], [data-testid="stFileUploader"],
[data-testid="stButton"] *, [data-testid="stDownloadButton"] *, [data-testid="stFormSubmitButton"] *,
[data-testid="stRadio"] *, [data-testid="stExpander"] * {
    animation: none !important;
}
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button,
[data-testid="stFormSubmitButton"] button {
    transform: none !important;
    height: auto !important;
    min-height: 2.75rem !important;
    max-height: 5rem !important;
    transition: background-color .15s ease, border-color .15s ease, box-shadow .15s ease !important;
}
[data-testid="stButton"] button::before, [data-testid="stButton"] button::after,
[data-testid="stDownloadButton"] button::before, [data-testid="stDownloadButton"] button::after,
[data-testid="stFormSubmitButton"] button::before, [data-testid="stFormSubmitButton"] button::after {
    content: none !important;
    display: none !important;
}
[data-testid="stButton"] button:hover, [data-testid="stButton"] button:active,
[data-testid="stFormSubmitButton"] button:hover, [data-testid="stFormSubmitButton"] button:active {
    transform: none !important;
}

/* 2. decorative cursor / glow layers must never catch clicks */
[class*="cursor"], [id*="cursor"], [class*="glow"], [class*="ripple"] {
    pointer-events: none !important;
}

/* 3. sidebar navigation: flat list instead of the oval bubble */
[data-testid="stSidebar"] [role="radiogroup"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    border-radius: 0 !important;
    padding: 0 !important;
    gap: .3rem !important;
}
[data-testid="stSidebar"] [role="radiogroup"] > label {
    width: 100%;
    margin: 0 !important;
    padding: .6rem .85rem !important;
    border-radius: 10px !important;
    border: 1px solid transparent;
    box-shadow: none !important;
    transform: none !important;
    cursor: pointer;
    transition: background-color .15s ease, border-color .15s ease !important;
}
[data-testid="stSidebar"] [role="radiogroup"] > label:hover {
    background: rgba(255, 255, 255, .06) !important;
}
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
    background: rgba(190, 60, 100, .28) !important;
    border-color: rgba(220, 90, 130, .55);
}
[data-testid="stSidebar"] [role="radiogroup"] > label > div:first-child {
    display: none !important;   /* round radio dot */
}
[data-testid="stSidebar"] [role="radiogroup"] > label p {
    font-weight: 600;
    margin: 0;
}

/* 4. calmer spacing */
.block-container { padding-top: 2.2rem; max-width: 1400px; }
</style>
"""


def inject() -> None:
    """Call right after theme.inject()."""
    st.markdown(_CSS, unsafe_allow_html=True)
