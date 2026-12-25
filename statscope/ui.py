"""Custom HTML and CSS."""

from __future__ import annotations

import html
import re

LEVELS = {"strong": 3, "moderate": 2, "weak": 1}

CSS = """<style>
.stApp {{ --ink:{ink}; --soft:{soft}; --line:{line}; --green:{green}; --amber:{amber}; --amberbg:{amberbg}; --panel:{panel}; }}
[data-testid="stMainBlockContainer"] {{ max-width:1120px; padding-top:4.6rem; }}
.ss-brand {{ font-family:"Bricolage Grotesque",sans-serif; font-weight:800; font-size:clamp(2.5rem,5vw,3.3rem); line-height:1.1; letter-spacing:-.03em; color:var(--ink); }}
.ss-hero {{ font-family:"Bricolage Grotesque",sans-serif; font-weight:700; font-size:clamp(1.5rem,2.8vw,2rem); line-height:1.15;
  letter-spacing:-.015em; margin:.9rem 0 .7rem; text-wrap:balance; color:var(--ink); }}
.ss-lede {{ font-size:1.12rem; line-height:1.55; max-width:34rem; color:var(--soft); margin:0 0 .6rem; }}
.ss-title {{ font-family:"Bricolage Grotesque",sans-serif; font-weight:700; font-size:clamp(1.2rem,2.2vw,1.5rem); line-height:1.2;
  letter-spacing:-.02em; margin:.5rem 0 .15rem; overflow-wrap:anywhere; color:var(--ink); }}
.ss-sub {{ color:var(--soft); font-size:.98rem; line-height:1.5; margin:0; }}
.ss-find h3 {{ font-family:"Bricolage Grotesque",sans-serif; font-weight:650; font-size:1.42rem; line-height:1.22; letter-spacing:-.012em;
  margin:0 0 .55rem; padding:0; text-wrap:pretty; color:var(--ink); }}
.ss-find p {{ font-size:1rem; line-height:1.55; margin:0 0 .6rem; max-width:62ch; color:var(--ink); overflow-wrap:anywhere; }}
.ss-find .plain {{ font-size:1.16rem; line-height:1.5; }}
.ss-find .plain b {{ font-weight:700; }}
.ss-next {{ color:var(--soft) !important; }}
.ss-ev {{ display:flex; align-items:center; gap:.6rem; margin:.2rem 0 .7rem; font-size:.94rem; line-height:1.4; color:var(--soft); }}
.ss-ev b {{ color:var(--ink); font-weight:650; white-space:nowrap; }}
.ss-bars {{ display:inline-flex; align-items:flex-end; gap:3px; flex:none; height:20px; }}
.ss-bars i {{ width:6px; border-radius:1px; background:var(--line); }}
.ss-bars i:nth-child(1) {{ height:8px; }} .ss-bars i:nth-child(2) {{ height:14px; }} .ss-bars i:nth-child(3) {{ height:20px; }}
.ss-bars i.on {{ background:var(--green); }}
.ss-trap {{ background:var(--amberbg); border-left:4px solid var(--amber); padding:.6rem .85rem; margin:.3rem 0 .7rem;
  font-size:.95rem; line-height:1.5; max-width:62ch; color:var(--ink); overflow-wrap:anywhere; }}
.ss-trap strong {{ font-weight:700; }}
.ss-rule {{ border:0; border-top:1px solid var(--line); margin:1.1rem 0 1.4rem; }}
.ss-about {{ background:var(--panel); padding:1rem 1.2rem; border-radius:6px; font-size:1.1rem; line-height:1.5; margin:.3rem 0 .6rem; color:var(--ink); }}
.ss-cap {{ font-size:.92rem; color:var(--soft); margin:0; }}
.ss-table {{ overflow-x:auto; margin:.9rem 0 .2rem; }}
.ss-table table {{ width:100%; border-collapse:collapse; font-size:.95rem; color:var(--ink); }}
.ss-table th {{ text-align:left; font-weight:650; background:var(--panel); padding:.55rem .7rem; }}
.ss-table td {{ padding:.5rem .7rem; border-bottom:1px solid var(--line); vertical-align:top; }}
</style>"""

LIGHT = dict(
    ink="#14281f", soft="#4c6357", line="#cfdcd5", green="#0b6e4f", amber="#e39a0b", amberbg="#fdf4e0", panel="#eef5f1"
)
DARK = dict(
    ink="#e6f0ea", soft="#a9bfb3", line="#33503f", green="#4cc38a", amber="#f0b13a", amberbg="#33291a", panel="#1a3027"
)


def css(dark: bool) -> str:
    return CSS.format(**(DARK if dark else LIGHT))


def rich(text: str) -> str:
    """Escape text and convert **bold** to HTML."""
    safe = html.escape(str(text)).replace("$", "&#36;")
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)


def md(text: str) -> str:
    """Escape markdown in data values, keeping our own **bold**."""
    parts = re.split(r"(\*\*.+?\*\*)", str(text))
    esc = lambda t: re.sub(r"([\\`_\[\]<>$#~|*])", r"\\\1", t)
    return "".join(
        f"**{esc(p[2:-2])}**" if p.startswith("**") and p.endswith("**") and len(p) > 4 else esc(p) for p in parts
    )


def evidence(level: str, reason: str) -> str:
    n = LEVELS[level]
    bars = "".join(f'<i class="{"on" if i < n else ""}"></i>' for i in range(3))
    return f'<div class="ss-ev"><span class="ss-bars" aria-hidden="true">{bars}</span><span><b>{level.capitalize()} evidence.</b> {rich(reason)}</span></div>'


def trap(text: str) -> str:
    return f'<div class="ss-trap"><strong>Watch out.</strong> {rich(text)}</div>'


BRAND = '<div class="ss-brand">📊 Statscope</div>'


def finding(text: str, trust, traps: list[str], ai: dict | None = None, headline: str = "", use: str = "") -> str:
    if ai:
        head = f"<h3>{rich(ai['headline'])}</h3><p>{rich(text)}</p><p>{rich(ai['meaning'])}</p>"
        cautions = traps + ([ai["caution"]] if ai["caution"] else [])
        after = f'<p class="ss-next"><b>What to do:</b> {rich(ai["next_step"])}</p>' if ai["next_step"] else ""
    else:
        head = f"<h3>{rich(headline)}</h3><p>{rich(text)}</p>" if headline else f'<p class="plain">{rich(text)}</p>'
        cautions, after = traps, f'<p class="ss-next"><b>What to do:</b> {rich(use)}</p>' if use else ""
    return f'<div class="ss-find">{head}{evidence(trust.level, trust.reason)}{"".join(trap(t) for t in cautions[:3])}{after}</div>'


def table(df) -> str:
    head = "".join(f"<th>{rich(c)}</th>" for c in df.columns)
    rows = "".join("<tr>" + "".join(f"<td>{rich(v)}</td>" for v in r) + "</tr>" for r in df.to_numpy())
    return (
        f'<div class="ss-table" tabindex="0"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'
    )
