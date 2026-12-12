"""Lightweight, Streamlit-safe animated pump hero for Phase-03."""
from __future__ import annotations
import html
from typing import Mapping
import streamlit.components.v1 as components

def _colour(palette: Mapping[str, object], key: str, fallback: str) -> str:
    value = str(palette.get(key, fallback))
    if len(value) in (4, 7) and value.startswith("#") and all(c in "0123456789abcdefABCDEF" for c in value[1:]):
        return value
    return fallback

def render(*, palette: Mapping[str, object] | None = None, page: str = "phase03", height: int = 390) -> None:
    """Render an isolated animated 3D-style pump illustration (no app-widget interception)."""
    p = palette or {}
    bg = _colour(p, "bg", "#0B1220")
    card = _colour(p, "card", "#111A2C")
    border = _colour(p, "border", "#22304A")
    fg = _colour(p, "fg", "#E6EDF7")
    muted = _colour(p, "muted", "#8FA0BC")
    brand = _colour(p, "brand_hi", "#3B82F6")
    accent = _colour(p, "accent", "#5BB8FF")
    safe_page = html.escape(str(page))
    markup = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{{box-sizing:border-box}}html,body{{margin:0;width:100%;height:100%;overflow:hidden;background:transparent;color:{fg};font-family:Manrope,Inter,system-ui,sans-serif}}
.hero{{height:{max(320,min(int(height),500)) - 6}px;margin:3px;position:relative;overflow:hidden;border:1px solid {border};border-radius:24px;background:radial-gradient(circle at 78% 48%,{accent}22,transparent 34%),linear-gradient(130deg,{card},{bg});isolation:isolate}}
.hero:before{{content:"";position:absolute;inset:0;opacity:.25;background-image:linear-gradient({accent}18 1px,transparent 1px),linear-gradient(90deg,{accent}18 1px,transparent 1px);background-size:36px 36px;mask-image:linear-gradient(90deg,black,transparent)}}
.copy{{position:absolute;z-index:3;left:5%;top:50%;width:54%;transform:translateY(-50%)}}
.eyebrow{{font-size:10px;letter-spacing:.2em;font-weight:800;color:{accent};margin-bottom:17px}}
.eyebrow:before{{content:"";display:inline-block;width:7px;height:7px;border-radius:50%;background:#63e6be;margin-right:10px;box-shadow:0 0 14px #63e6be;animation:pulse 1.8s infinite}}
h1{{font-size:clamp(28px,4vw,52px);line-height:1.02;letter-spacing:-.05em;margin:0;font-weight:800}}
p{{color:{muted};font-size:14px;line-height:1.65;max-width:560px}}
.tags{{display:flex;gap:8px;flex-wrap:wrap;margin-top:20px}}
.tags span{{font:700 10px ui-monospace,monospace;letter-spacing:.08em;border:1px solid {accent}55;border-radius:10px;padding:9px 11px;background:{card}bb}}
.scene{{position:absolute;right:3%;top:50%;width:min(39vw,390px);aspect-ratio:1;transform:translateY(-50%);transform-style:preserve-3d;animation:float 5s ease-in-out infinite}}
.orbit{{position:absolute;inset:10%;border:1px solid {accent}66;border-radius:50%;transform:rotateX(68deg);animation:spin 17s linear infinite}}
.orbit.two{{inset:2% 22%;transform:rotateY(65deg) rotateZ(20deg);animation-direction:reverse;animation-duration:22s}}
.core{{position:absolute;inset:25%;border-radius:38% 48% 42% 48%;background:linear-gradient(135deg,{fg}dd,{brand}bb 42%,{card});border:2px solid {accent}bb;box-shadow:0 0 45px {accent}77,inset 0 0 28px #fff3;transform:rotate(25deg);display:grid;place-items:center}}
.core:before{{content:"";width:53%;height:53%;border-radius:50%;border:7px dashed {accent};box-shadow:0 0 20px {accent};animation:spin 7s linear infinite}}
.core:after{{content:"";position:absolute;width:17%;height:17%;border-radius:50%;background:#fff;box-shadow:0 0 22px {accent}}}
.signal{{position:absolute;inset:0;border:1px dashed {accent}66;border-radius:50%;transform:scale(.83);animation:spin 28s linear infinite reverse}}
.node{{position:absolute;width:9px;height:9px;border-radius:50%;background:{accent};box-shadow:0 0 16px {accent}}}
.node.a{{top:13%;left:49%}}.node.b{{right:9%;top:50%}}.node.c{{bottom:13%;left:49%}}.node.d{{left:9%;top:50%}}
.footer{{position:absolute;right:20px;bottom:16px;font:9px ui-monospace,monospace;letter-spacing:.16em;color:{muted}}}
@keyframes spin{{to{{transform:rotate(360deg)}}}}@keyframes float{{0%,100%{{translate:0 -50%}}50%{{translate:0 calc(-50% - 8px)}}}}@keyframes pulse{{50%{{opacity:.45;transform:scale(.8)}}}}
@media(max-width:650px){{.copy{{width:67%;left:5%}}.scene{{right:-15%;width:58vw;opacity:.55}}h1{{font-size:clamp(25px,7vw,38px)}}p{{font-size:12px}}}}
@media(prefers-reduced-motion:reduce){{*,*:before,*:after{{animation:none!important;transition:none!important}}}}
</style></head><body><section class="hero" aria-label="PumpSensor Phase-03 deep learning">
<div class="copy"><div class="eyebrow">PUMPSENSOR · PHASE 03 · DEEP LEARNING</div>
<h1>Learn machine behaviour.<br>Predict failure earlier.</h1>
<p>PyTorch-powered neural models for industrial sensor time series, chronological validation and predictive-maintenance intelligence.</p>
<div class="tags"><span>ANN / DNN</span><span>LSTM SEQUENCES</span><span>PYTORCH</span></div></div>
<div class="scene" aria-hidden="true"><div class="orbit"><i class="node a"></i><i class="node c"></i></div><div class="orbit two"><i class="node b"></i><i class="node d"></i></div><div class="signal"></div><div class="core"></div></div>
<div class="footer">PS-03 · {safe_page.upper()} · NEURAL SYSTEM</div></section></body></html>"""
    components.html(markup, height=max(320, min(int(height), 500)), scrolling=False)
