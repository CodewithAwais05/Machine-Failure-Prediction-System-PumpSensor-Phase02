"""Safely integrate the new visual modules into the existing Phase-03 app.

Run from the Phase-03 repository root:
    python apply_phase03_integration.py

The script creates .bak copies and refuses to silently patch unexpected source.
"""
from pathlib import Path
import shutil

def replace_once(path: Path, old: str, new: str) -> None:
    source = path.read_text(encoding="utf-8")
    count = source.count(old)
    if count != 1:
        raise SystemExit(f"Expected exactly one match in {path}, found {count}. No change made to this file.")
    backup = path.with_suffix(path.suffix + ".phase03-ui.bak")
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(source.replace(old, new, 1), encoding="utf-8")
    print(f"Updated {path}; backup: {backup}")

root = Path(__file__).resolve().parent
app = root / "app.py"
ui = root / "src" / "phase03_ui.py"

replace_once(
    app,
    "from src import eda, theme  # noqa: E402",
    "from src import eda, theme, neural_ui, sensor_labels  # noqa: E402",
)
replace_once(
    app,
    "def sensor_label(column: str) -> str:\n    return SENSOR_LABELS.get(column, column)",
    "def sensor_label(column: str) -> str:\n    return sensor_labels.sensor_label(column)",
)
replace_once(
    app,
    "theme.inject(current_theme)\nui_fix.inject()",
    "theme.inject(current_theme)\nneural_ui.inject()\nui_fix.inject()",
)
replace_once(
    ui,
    "from src import config\n",
    "from src import config, neural_ui, sensor_labels, hero3d\n",
)
replace_once(
    ui,
    '    st.title("Deep learning / Phase-03", anchor=False)\n',
    '    st.title("Deep learning / Phase-03", anchor=False)\n'
    '    from src.theme import PALETTES, DEFAULT_THEME, resolve\n'
    '    active_theme = resolve(st.session_state.get("theme_name", DEFAULT_THEME))\n'
    '    hero3d.render(palette=PALETTES[active_theme], page="phase03", height=390)\n'
    '    neural_ui.architecture_diagram()\n',
)
replace_once(
    ui,
    "                            feature,\n                            value=float(",
    "                            sensor_labels.sensor_label_with_id(feature),\n                            value=float(",
)
print("Phase-03 UI integration complete.")
