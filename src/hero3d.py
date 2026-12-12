"""Self-contained 3D hero for the PumpSensor Streamlit application.

The component uses HTML, CSS, SVG and lightweight JavaScript inside a sandboxed
Streamlit component. It has no third-party runtime dependency and cannot block
or modify Streamlit widgets outside its iframe.
"""

from __future__ import annotations

import html
import json
from typing import Mapping

import streamlit.components.v1 as components


def _safe_colour(value: object, fallback: str) -> str:
    """Return a safe hexadecimal colour for insertion into component CSS."""
    text = str(value or "").strip()

    if (
        len(text) in {4, 7}
        and text.startswith("#")
        and all(character in "0123456789abcdefABCDEF" for character in text[1:])
    ):
        return text

    return fallback


def render(
    *,
    palette: Mapping[str, object] | None = None,
    page: str = "landing",
    height: int = 430,
) -> None:
    """Render the interactive PumpSensor 3D hero.

    Args:
        palette:
            Current application palette, normally ``theme.PALETTES[current_theme]``.
        page:
            ``"landing"`` for Run Pipeline or ``"health"`` for Model Health.
        height:
            Component height in pixels.
    """
    palette = palette or {}

    background = _safe_colour(palette.get("bg"), "#0B1220")
    surface = _safe_colour(palette.get("card"), "#111A2C")
    border = _safe_colour(palette.get("border"), "#22304A")
    foreground = _safe_colour(palette.get("fg"), "#E6EDF7")
    muted = _safe_colour(palette.get("muted"), "#8FA0BC")
    brand = _safe_colour(palette.get("brand_hi"), "#3B82F6")
    accent = _safe_colour(palette.get("accent"), "#5BB8FF")
    success = _safe_colour(palette.get("ok_fg"), "#6EE7B7")

    is_health = page == "health"

    eyebrow = "MODEL OBSERVABILITY" if is_health else "INDUSTRIAL INTELLIGENCE · PHASE 02"
    title = (
        "Model health, monitored in real time."
        if is_health
        else "Predict failure before production stops."
    )
    description = (
        "Inspect model readiness, operating thresholds and data-source health "
        "from one live diagnostic workspace."
        if is_health
        else "A production-oriented predictive-maintenance system combining "
        "authenticated sensor ingestion, early-warning machine learning and "
        "failure-risk analysis."
    )
    primary_label = "MODEL STATUS" if is_health else "EARLY WARNING"
    primary_value = "LIVE DIAGNOSTICS" if is_health else "24 HORIZON"
    secondary_label = "SYSTEM"
    secondary_value = "PUMPSENSOR"

    # JSON encoding safely creates JavaScript string literals.
    content = {
        "eyebrow": eyebrow,
        "title": title,
        "description": description,
        "primaryLabel": primary_label,
        "primaryValue": primary_value,
        "secondaryLabel": secondary_label,
        "secondaryValue": secondary_value,
    }

    component_html = f"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root {{
    --bg: {background};
    --surface: {surface};
    --border: {border};
    --fg: {foreground};
    --muted: {muted};
    --brand: {brand};
    --accent: {accent};
    --success: {success};
    --mx: 0deg;
    --my: 0deg;
}}

* {{
    box-sizing: border-box;
}}

html,
body {{
    width: 100%;
    height: 100%;
    margin: 0;
    overflow: hidden;
    color: var(--fg);
    background: transparent;
    font-family:
        Manrope, Inter, ui-sans-serif, system-ui, -apple-system,
        BlinkMacSystemFont, "Segoe UI", sans-serif;
}}

.hero {{
    position: relative;
    width: calc(100% - 8px);
    height: {max(340, min(height, 520)) - 8}px;
    margin: 4px;
    overflow: hidden;
    isolation: isolate;
    border: 1px solid color-mix(in srgb, var(--accent) 22%, var(--border));
    border-radius: 26px;
    background:
        radial-gradient(
            circle at 76% 48%,
            color-mix(in srgb, var(--accent) 17%, transparent),
            transparent 32%
        ),
        radial-gradient(
            circle at 12% 0%,
            color-mix(in srgb, var(--brand) 17%, transparent),
            transparent 35%
        ),
        linear-gradient(
            135deg,
            color-mix(in srgb, var(--surface) 94%, transparent),
            color-mix(in srgb, var(--bg) 97%, transparent)
        );
    box-shadow:
        0 28px 80px -40px rgba(0, 0, 0, .82),
        inset 0 1px 0 rgba(255, 255, 255, .07),
        0 0 60px -42px var(--accent);
}}

.hero::before {{
    content: "";
    position: absolute;
    inset: 0;
    z-index: -1;
    opacity: .34;
    background-image:
        linear-gradient(
            color-mix(in srgb, var(--accent) 10%, transparent) 1px,
            transparent 1px
        ),
        linear-gradient(
            90deg,
            color-mix(in srgb, var(--accent) 10%, transparent) 1px,
            transparent 1px
        );
    background-size: 42px 42px;
    mask-image: linear-gradient(90deg, black, transparent 78%);
}}

.hero::after {{
    content: "";
    position: absolute;
    z-index: 8;
    inset: 0;
    pointer-events: none;
    background:
        linear-gradient(
            110deg,
            transparent 15%,
            rgba(255, 255, 255, .025) 45%,
            transparent 65%
        );
    transform: translateX(-110%);
    animation: sweep 8s ease-in-out infinite;
}}

.top-line {{
    position: absolute;
    top: 0;
    right: 8%;
    left: 8%;
    height: 1px;
    opacity: .9;
    background:
        linear-gradient(
            90deg,
            transparent,
            var(--accent),
            var(--brand),
            transparent
        );
    box-shadow: 0 0 18px var(--accent);
}}

.copy {{
    position: absolute;
    z-index: 10;
    top: 50%;
    left: clamp(28px, 4.4vw, 68px);
    width: min(54%, 690px);
    transform: translateY(-50%);
}}

.eyebrow {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 17px;
    color: var(--accent);
    font-size: 11px;
    font-weight: 800;
    letter-spacing: .19em;
    line-height: 1.2;
}}

.eyebrow::before {{
    width: 8px;
    height: 8px;
    content: "";
    border-radius: 50%;
    background: var(--success);
    box-shadow:
        0 0 0 5px color-mix(in srgb, var(--success) 12%, transparent),
        0 0 20px var(--success);
    animation: statusPulse 2.4s ease-in-out infinite;
}}

h1 {{
    max-width: 680px;
    margin: 0;
    color: var(--fg);
    font-family: Sora, Manrope, Inter, sans-serif;
    font-size: clamp(29px, 4vw, 57px);
    font-weight: 750;
    letter-spacing: -.055em;
    line-height: .99;
    text-wrap: balance;
}}

.description {{
    max-width: 650px;
    margin: 19px 0 0;
    color: var(--muted);
    font-size: clamp(13px, 1.2vw, 16px);
    line-height: 1.7;
}}

.stats {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 25px;
}}

.stat {{
    min-width: 150px;
    padding: 10px 13px;
    border: 1px solid color-mix(in srgb, var(--accent) 17%, var(--border));
    border-radius: 12px;
    background: color-mix(in srgb, var(--surface) 72%, transparent);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, .04);
    backdrop-filter: blur(10px);
}}

.stat-label {{
    display: block;
    margin-bottom: 3px;
    color: var(--muted);
    font-size: 8px;
    font-weight: 800;
    letter-spacing: .16em;
}}

.stat-value {{
    display: block;
    color: var(--fg);
    font-family: Sora, Manrope, sans-serif;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: .04em;
}}

.scene {{
    position: absolute;
    z-index: 4;
    top: 50%;
    right: clamp(20px, 5vw, 76px);
    width: min(38vw, 480px);
    aspect-ratio: 1;
    transform:
        translateY(-50%)
        perspective(900px)
        rotateX(var(--my))
        rotateY(var(--mx));
    transform-style: preserve-3d;
    transition: transform .14s ease-out;
    will-change: transform;
}}

.scene-glow {{
    position: absolute;
    inset: 15%;
    border-radius: 50%;
    opacity: .32;
    background: var(--accent);
    filter: blur(70px);
    animation: glowPulse 4.6s ease-in-out infinite;
}}

.orbit {{
    position: absolute;
    top: 50%;
    left: 50%;
    border: 1px solid color-mix(in srgb, var(--accent) 28%, transparent);
    border-radius: 50%;
    transform-style: preserve-3d;
}}

.orbit-a {{
    width: 90%;
    height: 43%;
    transform: translate(-50%, -50%) rotateZ(-13deg) rotateX(67deg);
    animation: orbitA 13s linear infinite;
}}

.orbit-b {{
    width: 72%;
    height: 72%;
    transform: translate(-50%, -50%) rotateY(64deg) rotateZ(16deg);
    animation: orbitB 17s linear infinite reverse;
}}

.orbit-c {{
    width: 58%;
    height: 91%;
    transform: translate(-50%, -50%) rotateY(-55deg) rotateZ(-22deg);
    animation: orbitC 19s linear infinite;
}}

.node {{
    position: absolute;
    width: 9px;
    height: 9px;
    border: 2px solid color-mix(in srgb, white 45%, var(--accent));
    border-radius: 50%;
    background: var(--accent);
    box-shadow:
        0 0 9px var(--accent),
        0 0 22px var(--accent);
}}

.node.one {{
    top: -5px;
    left: 48%;
}}

.node.two {{
    right: 4%;
    bottom: 14%;
}}

.node.three {{
    bottom: -5px;
    left: 32%;
}}

.node.four {{
    top: 14%;
    left: 3%;
}}

.pump {{
    position: absolute;
    z-index: 5;
    top: 50%;
    left: 50%;
    width: 62%;
    height: 62%;
    transform:
        translate(-50%, -50%)
        translateZ(60px)
        rotateX(-9deg)
        rotateY(8deg);
    transform-style: preserve-3d;
    animation: pumpFloat 5.4s ease-in-out infinite;
    filter:
        drop-shadow(0 25px 24px rgba(0, 0, 0, .42))
        drop-shadow(0 0 20px color-mix(in srgb, var(--accent) 36%, transparent));
}}

.pump svg {{
    display: block;
    width: 100%;
    height: 100%;
    overflow: visible;
}}

.outer-ring {{
    transform-origin: 150px 150px;
    animation: ringRotate 18s linear infinite;
}}

.inner-rotor {{
    transform-origin: 150px 150px;
    animation: rotorRotate 7s linear infinite reverse;
}}

.signal {{
    opacity: .65;
    stroke-dasharray: 5 9;
    animation: signalFlow 2.8s linear infinite;
}}

.depth-disc {{
    position: absolute;
    z-index: 2;
    right: 4%;
    bottom: 6%;
    left: 4%;
    height: 17%;
    border: 1px solid color-mix(in srgb, var(--accent) 17%, transparent);
    border-radius: 50%;
    background:
        radial-gradient(
            ellipse,
            color-mix(in srgb, var(--accent) 12%, transparent),
            transparent 67%
        );
    transform: rotateX(72deg) translateZ(-80px);
    box-shadow: 0 0 55px color-mix(in srgb, var(--accent) 11%, transparent);
}}

.corner {{
    position: absolute;
    width: 23px;
    height: 23px;
    opacity: .48;
}}

.corner.tl {{
    top: 17px;
    left: 17px;
    border-top: 1px solid var(--accent);
    border-left: 1px solid var(--accent);
}}

.corner.br {{
    right: 17px;
    bottom: 17px;
    border-right: 1px solid var(--accent);
    border-bottom: 1px solid var(--accent);
}}

.coordinates {{
    position: absolute;
    right: 24px;
    bottom: 17px;
    color: color-mix(in srgb, var(--muted) 75%, transparent);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 8px;
    letter-spacing: .15em;
}}

@keyframes sweep {{
    0%, 30% {{ transform: translateX(-110%); }}
    70%, 100% {{ transform: translateX(110%); }}
}}

@keyframes statusPulse {{
    0%, 100% {{ opacity: .68; transform: scale(.85); }}
    50% {{ opacity: 1; transform: scale(1); }}
}}

@keyframes glowPulse {{
    0%, 100% {{ opacity: .22; transform: scale(.85); }}
    50% {{ opacity: .42; transform: scale(1.08); }}
}}

@keyframes orbitA {{
    to {{ transform: translate(-50%, -50%) rotateZ(347deg) rotateX(67deg); }}
}}

@keyframes orbitB {{
    to {{ transform: translate(-50%, -50%) rotateY(424deg) rotateZ(16deg); }}
}}

@keyframes orbitC {{
    to {{ transform: translate(-50%, -50%) rotateY(305deg) rotateZ(-22deg); }}
}}

@keyframes pumpFloat {{
    0%, 100% {{
        transform:
            translate(-50%, -50%)
            translateZ(60px)
            translateY(-4px)
            rotateX(-9deg)
            rotateY(8deg);
    }}
    50% {{
        transform:
            translate(-50%, -50%)
            translateZ(78px)
            translateY(7px)
            rotateX(-5deg)
            rotateY(13deg);
    }}
}}

@keyframes ringRotate {{
    to {{ transform: rotate(360deg); }}
}}

@keyframes rotorRotate {{
    to {{ transform: rotate(-360deg); }}
}}

@keyframes signalFlow {{
    to {{ stroke-dashoffset: -28; }}
}}

@media (max-width: 760px) {{
    .copy {{
        top: 48%;
        left: 24px;
        width: 65%;
    }}

    h1 {{
        max-width: 470px;
        font-size: clamp(25px, 7.4vw, 39px);
    }}

    .description {{
        max-width: 440px;
        margin-top: 13px;
        font-size: 12px;
        line-height: 1.55;
    }}

    .stats {{
        gap: 7px;
        margin-top: 16px;
    }}

    .stat {{
        min-width: 118px;
        padding: 8px 10px;
    }}

    .stat-label {{
        font-size: 7px;
    }}

    .stat-value {{
        font-size: 10px;
    }}

    .scene {{
        right: -18%;
        width: min(60vw, 370px);
        opacity: .78;
    }}

    .hero::before {{
        opacity: .2;
    }}
}}

@media (max-width: 520px) {{
    .copy {{
        top: 47%;
        left: 20px;
        width: calc(100% - 40px);
    }}

    .eyebrow {{
        margin-bottom: 12px;
        font-size: 8px;
    }}

    h1 {{
        width: 78%;
        font-size: clamp(24px, 8vw, 35px);
    }}

    .description {{
        width: 78%;
    }}

    .scene {{
        right: -36%;
        width: 78vw;
        opacity: .5;
    }}

    .stats {{
        width: 76%;
    }}
}}

@media (prefers-reduced-motion: reduce) {{
    *,
    *::before,
    *::after {{
        scroll-behavior: auto !important;
        animation-duration: .01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: .01ms !important;
    }}
}}
</style>
</head>

<body>
<section class="hero" id="hero" aria-label="PumpSensor predictive-maintenance system">
    <div class="top-line"></div>
    <span class="corner tl" aria-hidden="true"></span>
    <span class="corner br" aria-hidden="true"></span>

    <div class="copy">
        <div class="eyebrow" id="eyebrow"></div>
        <h1 id="title"></h1>
        <p class="description" id="description"></p>

        <div class="stats" aria-label="System highlights">
            <div class="stat">
                <span class="stat-label" id="primary-label"></span>
                <span class="stat-value" id="primary-value"></span>
            </div>
            <div class="stat">
                <span class="stat-label" id="secondary-label"></span>
                <span class="stat-value" id="secondary-value"></span>
            </div>
        </div>
    </div>

    <div class="scene" id="scene" aria-hidden="true">
        <div class="scene-glow"></div>
        <div class="depth-disc"></div>

        <div class="orbit orbit-a">
            <span class="node one"></span>
            <span class="node three"></span>
        </div>

        <div class="orbit orbit-b">
            <span class="node two"></span>
        </div>

        <div class="orbit orbit-c">
            <span class="node four"></span>
        </div>

        <div class="pump">
            <svg
                viewBox="0 0 300 300"
                role="img"
                aria-label="Animated industrial pump and neural sensor network"
            >
                <defs>
                    <linearGradient id="metal" x1="0" y1="0" x2="1" y2="1">
                        <stop offset="0" stop-color="{html.escape(foreground)}" stop-opacity=".82"/>
                        <stop offset=".34" stop-color="{html.escape(accent)}" stop-opacity=".52"/>
                        <stop offset=".7" stop-color="{html.escape(surface)}" stop-opacity=".92"/>
                        <stop offset="1" stop-color="{html.escape(brand)}" stop-opacity=".75"/>
                    </linearGradient>

                    <radialGradient id="core" cx=".42" cy=".38" r=".7">
                        <stop offset="0" stop-color="#ffffff" stop-opacity=".92"/>
                        <stop offset=".17" stop-color="{html.escape(accent)}" stop-opacity=".92"/>
                        <stop offset=".64" stop-color="{html.escape(brand)}" stop-opacity=".55"/>
                        <stop offset="1" stop-color="{html.escape(background)}" stop-opacity=".96"/>
                    </radialGradient>

                    <filter id="softGlow" x="-70%" y="-70%" width="240%" height="240%">
                        <feGaussianBlur stdDeviation="4" result="blur"/>
                        <feMerge>
                            <feMergeNode in="blur"/>
                            <feMergeNode in="SourceGraphic"/>
                        </feMerge>
                    </filter>
                </defs>

                <g
                    fill="none"
                    stroke="{html.escape(accent)}"
                    stroke-width="1.1"
                    opacity=".34"
                    class="outer-ring"
                >
                    <circle cx="150" cy="150" r="126" stroke-dasharray="2 11"/>
                    <circle cx="150" cy="150" r="115" stroke-dasharray="32 15"/>
                </g>

                <g
                    fill="none"
                    stroke="{html.escape(accent)}"
                    stroke-width="1.2"
                    class="signal"
                >
                    <path d="M28 151H71"/>
                    <path d="M229 151H276"/>
                    <path d="M150 27V67"/>
                    <path d="M150 232V275"/>
                </g>

                <g filter="url(#softGlow)">
                    <path
                        d="M82 183
                           C59 183 47 168 47 150
                           C47 132 59 117 82 117
                           L103 117
                           C115 91 140 75 170 75
                           C212 75 246 109 246 151
                           C246 193 212 227 170 227
                           C140 227 115 210 103 184
                           Z"
                        fill="url(#metal)"
                        stroke="{html.escape(accent)}"
                        stroke-width="2"
                    />

                    <path
                        d="M171 75
                           C204 75 231 94 242 121
                           L265 121
                           C276 121 284 129 284 140
                           L284 164
                           C284 175 276 183 265 183
                           L242 183
                           C231 208 204 227 171 227"
                        fill="none"
                        stroke="{html.escape(foreground)}"
                        stroke-opacity=".55"
                        stroke-width="8"
                    />

                    <rect
                        x="22"
                        y="129"
                        width="69"
                        height="43"
                        rx="9"
                        fill="url(#metal)"
                        stroke="{html.escape(accent)}"
                        stroke-width="2"
                    />

                    <path
                        d="M116 218 L103 255 H220 L205 218"
                        fill="url(#metal)"
                        stroke="{html.escape(accent)}"
                        stroke-width="2"
                    />

                    <rect
                        x="91"
                        y="251"
                        width="143"
                        height="16"
                        rx="6"
                        fill="{html.escape(surface)}"
                        stroke="{html.escape(accent)}"
                        stroke-width="2"
                    />
                </g>

                <g class="inner-rotor">
                    <circle
                        cx="169"
                        cy="151"
                        r="58"
                        fill="{html.escape(surface)}"
                        fill-opacity=".75"
                        stroke="{html.escape(foreground)}"
                        stroke-opacity=".23"
                        stroke-width="2"
                    />

                    <path
                        d="M169 96
                           C190 99 205 111 215 128
                           C193 124 180 129 169 151
                           Z"
                        fill="{html.escape(accent)}"
                        fill-opacity=".68"
                    />
                    <path
                        d="M224 151
                           C221 172 209 187 192 197
                           C196 175 191 162 169 151
                           Z"
                        fill="{html.escape(brand)}"
                        fill-opacity=".78"
                    />
                    <path
                        d="M169 206
                           C148 203 133 191 123 174
                           C145 178 158 173 169 151
                           Z"
                        fill="{html.escape(accent)}"
                        fill-opacity=".68"
                    />
                    <path
                        d="M114 151
                           C117 130 129 115 146 105
                           C142 127 147 140 169 151
                           Z"
                        fill="{html.escape(brand)}"
                        fill-opacity=".78"
                    />
                </g>

                <circle
                    cx="169"
                    cy="151"
                    r="24"
                    fill="url(#core)"
                    stroke="{html.escape(foreground)}"
                    stroke-opacity=".62"
                    stroke-width="2"
                />

                <circle
                    cx="169"
                    cy="151"
                    r="7"
                    fill="{html.escape(foreground)}"
                    filter="url(#softGlow)"
                />

                <g
                    fill="{html.escape(accent)}"
                    stroke="{html.escape(foreground)}"
                    stroke-opacity=".7"
                >
                    <circle cx="58" cy="91" r="4"/>
                    <circle cx="251" cy="88" r="4"/>
                    <circle cx="271" cy="215" r="4"/>
                    <circle cx="65" cy="222" r="4"/>
                </g>

                <g
                    fill="none"
                    stroke="{html.escape(accent)}"
                    stroke-width="1"
                    stroke-opacity=".38"
                    stroke-dasharray="3 5"
                >
                    <path d="M58 91 L113 121 L169 151"/>
                    <path d="M251 88 L216 121 L169 151"/>
                    <path d="M271 215 L218 188 L169 151"/>
                    <path d="M65 222 L115 188 L169 151"/>
                </g>
            </svg>
        </div>
    </div>

    <div class="coordinates">PS-02 · ACTIVE NODE · 24H</div>
</section>

<script>
(() => {{
    "use strict";

    const content = {json.dumps(content)};
    const hero = document.getElementById("hero");
    const scene = document.getElementById("scene");

    document.getElementById("eyebrow").textContent = content.eyebrow;
    document.getElementById("title").textContent = content.title;
    document.getElementById("description").textContent = content.description;
    document.getElementById("primary-label").textContent = content.primaryLabel;
    document.getElementById("primary-value").textContent = content.primaryValue;
    document.getElementById("secondary-label").textContent = content.secondaryLabel;
    document.getElementById("secondary-value").textContent = content.secondaryValue;

    const reduceMotion = window.matchMedia(
        "(prefers-reduced-motion: reduce)"
    ).matches;

    if (!reduceMotion && hero && scene) {{
        let targetX = 0;
        let targetY = 0;
        let currentX = 0;
        let currentY = 0;
        let frame = 0;

        const animate = () => {{
            currentX += (targetX - currentX) * 0.085;
            currentY += (targetY - currentY) * 0.085;

            scene.style.setProperty("--mx", `${{currentX.toFixed(2)}}deg`);
            scene.style.setProperty("--my", `${{currentY.toFixed(2)}}deg`);

            frame = window.requestAnimationFrame(animate);
        }};

        hero.addEventListener("pointermove", (event) => {{
            const bounds = hero.getBoundingClientRect();
            const x = (event.clientX - bounds.left) / bounds.width - 0.5;
            const y = (event.clientY - bounds.top) / bounds.height - 0.5;

            targetX = x * 12;
            targetY = y * -9;
        }}, {{ passive: true }});

        hero.addEventListener("pointerleave", () => {{
            targetX = 0;
            targetY = 0;
        }}, {{ passive: true }});

        frame = window.requestAnimationFrame(animate);

        window.addEventListener("pagehide", () => {{
            window.cancelAnimationFrame(frame);
        }}, {{ once: true }});
    }}
}})();
</script>
</body>
</html>
"""

    components.html(
        component_html,
        height=max(340, min(height, 520)),
        scrolling=False,
    )