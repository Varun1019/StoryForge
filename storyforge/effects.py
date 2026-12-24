"""Procedural atmosphere, mood grading, kinetic FX, and safe-corner storytelling HUDs (Upgrades #3 & #4)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from storyforge.narration import _format_ass_time, get_best_subtitle_font

ATMOSPHERE_TAGS: Tuple[str, ...] = (
    "rain",
    "dust",
    "fog",
    "flicker_warm",
    "sparks_ambient",
    "paper_grain",
    "none",
)

GRADE_TAGS: Tuple[str, ...] = (
    "cold_dread",
    "warm_flashback",
    "bright_hook",
    "emergency_red",
    "neutral",
)

FX_TAGS: Tuple[str, ...] = (
    "camera_shake",
    "impact_flash",
    "speed_lines",
    "vignette_pulse",
    "none",
)

# Canonical + legacy grade filter presets
GRADE_FILTERS: Dict[str, str] = {
    "cold_dread": "colorbalance=rs=-0.12:gs=0.01:bs=0.16:rm=-0.08:gm=0.0:bm=0.12,eq=contrast=1.20:saturation=0.76:brightness=-0.03",
    "warm_flashback": "colorbalance=rs=0.10:gs=0.04:bs=-0.08:rm=0.07:gm=0.02:bm=-0.05,eq=contrast=1.08:saturation=1.06:brightness=0.02",
    "bright_hook": "colorbalance=rs=0.04:gs=0.02:bs=-0.02,eq=contrast=1.08:saturation=1.16:brightness=0.04",
    "emergency_red": "colorbalance=rs=0.18:gs=-0.06:bs=-0.06:rm=0.12:gm=-0.04:bm=-0.04,eq=contrast=1.22:saturation=1.05",
    "neutral": "",
    # Legacy aliases
    "act1_warm": "colorbalance=rs=0.08:gs=0.03:bs=-0.05:rm=0.05:gm=0.02:bm=-0.04,eq=contrast=1.05:saturation=1.10",
    "act2_cool_unease": "colorbalance=rs=-0.06:gs=0.0:bs=0.09:rm=-0.05:gm=-0.02:bm=0.06,eq=contrast=1.12:saturation=0.72",
    "act3_cold_twist": "colorbalance=rs=-0.14:gs=0.01:bs=0.18:rm=-0.10:gm=0.02:bm=0.14,eq=contrast=1.28:saturation=0.80:brightness=-0.04",
    "flashback_sepia": "hue=s=0,colorbalance=rs=0.12:gs=0.04:bs=-0.09:rm=0.08:gm=0.02:bm=-0.05,eq=contrast=1.12:brightness=0.02",
}


def build_grade_filter(grade: Optional[str]) -> Optional[str]:
    """Return FFmpeg color-balance/eq filter string for a mood grade tag."""
    if not grade:
        return None
    key = str(grade).strip().lower()
    filt = GRADE_FILTERS.get(key)
    return filt if filt else None


def build_atmosphere_filters(
    atmosphere: Optional[str],
    width: int = 1920,
    height: int = 1080,
) -> List[str]:
    """Return procedural lightweight FFmpeg filters for atmosphere tags (zero stock assets)."""
    if not atmosphere:
        return []
    key = str(atmosphere).strip().lower()
    if key == "none":
        return []
    if key == "rain":
        return [
            "vignette=PI/5.2",
            "noise=alls=8:allf=t+u",
            "eq=contrast=1.06:saturation=0.88",
        ]
    if key in ("dust", "dust_grain"):
        return [
            "vignette='PI/6+0.04*sin(t*1.5)'",
            "noise=c1s=4:c0f=u",
        ]
    if key in ("fog", "mist_rain"):
        return [
            "vignette=PI/5.5",
            "eq=contrast=0.92:brightness=0.04:saturation=0.85",
            "noise=c1s=3:c0f=u",
        ]
    if key == "flicker_warm":
        return [
            "colorbalance=rs=0.07:gs=0.03:bs=-0.04",
            "eq=eval=frame:brightness='0.03*sin(t*29)*sin(t*17)'",
        ]
    if key == "sparks_ambient":
        return [
            "vignette=PI/5.8",
            "colorbalance=rs=0.06:gs=0.02:bs=-0.03",
            "noise=c0s=5:c0f=t",
        ]
    if key == "paper_grain":
        return [
            "noise=c0s=6:c0f=t+u",
            "eq=saturation=0.92",
        ]
    return []


def build_fx_filters(
    fx_spec: Any,
    duration: float,
    fps: int = 30,
    width: int = 1920,
    height: int = 1080,
) -> List[str]:
    """Build punchy kinetic FFmpeg filters for beat FX tags."""
    if not fx_spec:
        return []
    if isinstance(fx_spec, (list, tuple)):
        names = [str(x).lower().strip() for x in fx_spec if x]
    else:
        names = [p.strip().lower() for p in re.split(r"[,+]", str(fx_spec)) if p.strip()]

    dur = max(0.1, float(duration))
    filters: List[str] = []
    for name in names:
        if name == "none":
            continue
        if name == "camera_shake":
            shake_d = min(dur, 0.6)
            filters.append(
                f"scale=iw*1.06:ih*1.06,"
                f"crop={width}:{height}:"
                f"x='(iw-{width})/2+if(lt(t,{shake_d:.3f}),(1-t/{shake_d:.3f})*14*sin(t*55),0)':"
                f"y='(ih-{height})/2+if(lt(t,{shake_d:.3f}),(1-t/{shake_d:.3f})*10*cos(t*48),0)'"
            )
        elif name in ("impact_flash", "flash_hit"):
            flash_d = min(dur, max(0.05, 3.0 / max(1, int(fps))))
            filters.append(
                f"eq=eval=frame:"
                f"brightness='if(lt(t,{flash_d:.3f}),0.65*(1-t/{flash_d:.3f}),0)':"
                f"contrast='if(lt(t,{flash_d:.3f}),1.0+0.35*(1-t/{flash_d:.3f}),1.0)'"
            )
        elif name == "speed_lines":
            # Lightweight radial edge blur + contrast punch simulating comic speed lines
            blur_d = min(dur, 0.45)
            filters.append(
                f"avgblur=sizeX=18:sizeY=2:enable='lt(t,{blur_d:.3f})',"
                f"eq=eval=frame:contrast='if(lt(t,{blur_d:.3f}),1.18,1.0)'"
            )
        elif name in ("vignette_pulse", "alert_pulse"):
            border_t = max(12, int(round(min(width, height) * 0.018)))
            outer_t = border_t * 2
            filters.append(
                f"drawbox=x=0:y=0:w=iw:h=ih:color=0xFF1A1A@0.24:t={border_t}:enable='gt(sin(t*6.283),0)',"
                f"drawbox=x=0:y=0:w=iw:h=ih:color=0x990000@0.12:t={outer_t}:enable='gt(sin(t*6.283),-0.3)'"
            )
        elif name in ("rgb_split", "chromatic_aberration"):
            mid_t = dur / 2.0
            filters.append(
                f"rgbashift=rh=10:bh=-10:enable='between(t,{mid_t:.3f},{mid_t+0.067:.3f})',"
                f"rgbashift=rh=6:bh=-6:enable='between(t,{mid_t+0.067:.3f},{mid_t+0.133:.3f})',"
                f"rgbashift=rh=2:bh=-2:enable='between(t,{mid_t+0.133:.3f},{mid_t+0.167:.3f})'"
            )
        elif name in ("flicker", "fluorescent_flicker"):
            filters.append("eq=eval=frame:brightness='0.025*sin(t*35)*sin(t*19)*(1-0.6*sin(t*2.5))'")
    return filters


def _escape_ass_text(text: str) -> str:
    return str(text).replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", "\\N")


def format_hud_text(hud_obj: Any) -> str:
    """Format a beat ``hud`` dict/string into a concise single-line corner badge."""
    if not hud_obj:
        return ""
    if isinstance(hud_obj, str):
        return hud_obj.strip()
    if not isinstance(hud_obj, dict):
        return str(hud_obj).strip()

    parts: List[str] = []
    label = str(hud_obj.get("label") or "").strip()
    value = hud_obj.get("value")
    if label and value is not None:
        parts.append(f"{label.upper()} {value}")
    elif value is not None:
        parts.append(str(value))
    elif label:
        parts.append(label.upper())

    if hud_obj.get("timer"):
        parts.append(str(hud_obj["timer"]).strip())
    if hud_obj.get("tag"):
        parts.append(str(hud_obj["tag"]).strip().upper())

    # Any additional key/value pairs (e.g. Day, Cash, Step)
    reserved = {"label", "value", "timer", "tag", "corner"}
    for k, v in hud_obj.items():
        if k in reserved or v is None or str(v).strip() == "":
            continue
        parts.append(f"{k.upper()}: {v}")

    return "  |  ".join(parts)


def generate_story_hud_ass(
    scenes: List[Dict[str, Any]],
    out_path: Path,
    width: int = 1920,
    height: int = 1080,
) -> Optional[Path]:
    """Generate ASS overlays for safe upper-left/upper-right storytelling HUDs and day/act cards.

    Never places elements in bottom-left/bottom-right (clear of subtitles and YouTube badges).
    Adds a subtle scale pulse when a HUD value changes between beats.
    """
    events: List[str] = []
    cur_t = 0.0
    prev_hud_text = ""

    for sc in scenes:
        s_start = float(sc.get("start_time", cur_t))
        s_dur = max(0.1, float(sc.get("duration", 2.0)))
        s_end = s_start + s_dur
        cur_t = max(cur_t + s_dur, s_end)

        day_card = sc.get("day_card")
        if day_card:
            if isinstance(day_card, dict):
                title = str(day_card.get("title") or "").strip()
                sub = str(day_card.get("subtitle") or "").strip()
                card_text = f"{title} — {sub}".strip(" —") if sub else title
            else:
                card_text = str(day_card).strip()
            if card_text:
                card_dur = min(1.8, s_dur)
                t0 = _format_ass_time(s_start)
                t1 = _format_ass_time(s_start + card_dur)
                escaped = _escape_ass_text(card_text.upper())
                events.append(
                    f"Dialogue: 2,{t0},{t1},DayCard,,0,0,0,,{{\\fad(150,250)}}{escaped}"
                )

        hud_raw = sc.get("hud") or sc.get("hud_stats")
        hud_text = format_hud_text(hud_raw)
        if hud_text:
            corner = "top_right"
            if isinstance(hud_raw, dict):
                c_val = str(hud_raw.get("corner") or "top_right").lower().strip()
                if c_val in ("top_left", "upper_left", "left", "tl"):
                    corner = "top_left"
            style = "HudTopLeft" if corner == "top_left" else "HudTopRight"
            t0 = _format_ass_time(s_start)
            t1 = _format_ass_time(s_end)
            escaped = _escape_ass_text(hud_text)
            pulse = (
                "{\\fscx112\\fscy112\\t(0,220,\\fscx100\\fscy100)}"
                if (prev_hud_text and hud_text != prev_hud_text)
                else ""
            )
            events.append(
                f"Dialogue: 1,{t0},{t1},{style},,0,0,0,,{pulse}{escaped}"
            )
            prev_hud_text = hud_text

    if not events:
        return None

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    font_name = get_best_subtitle_font()
    is_landscape = width >= height
    day_size = 68 if is_landscape else 58
    hud_size = 26 if is_landscape else 24
    margin_x = 40 if is_landscape else 32
    margin_v = 36 if is_landscape else 110

    content = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: DayCard,{font_name},{day_size},&H00FFFFFF,&H000000FF,&H00000000,&HB0000000,-1,0,0,0,100,100,2.0,0,3,16.0,0.0,5,60,60,0,1\n"
        # Alignment 7 = top-left, Alignment 9 = top-right (strictly clear of bottom subtitles & YT timestamp)
        f"Style: HudTopLeft,{font_name},{hud_size},&H00E8F0FF,&H000000FF,&H8812161E,&H8812161E,-1,0,0,0,100,100,0.8,0,3,10.0,0.0,7,{margin_x},30,{margin_v},1\n"
        f"Style: HudTopRight,{font_name},{hud_size},&H00E8F0FF,&H000000FF,&H8812161E,&H8812161E,-1,0,0,0,100,100,0.8,0,3,10.0,0.0,9,30,{margin_x},{margin_v},1\n"
        f"Style: HudBadge,{font_name},{hud_size},&H00E8F0FF,&H000000FF,&H8812161E,&H8812161E,-1,0,0,0,100,100,0.8,0,3,10.0,0.0,9,30,{margin_x},{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        + "\n".join(events)
        + "\n"
    )
    out_path.write_text(content, encoding="utf-8")
    return out_path
