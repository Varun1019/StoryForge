"""Eased Ken Burns camera curves, deterministic rotation, and pacing validator (Upgrade #1)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

CAMERA_PRESETS: Tuple[str, ...] = (
    "zoom_in_slow",
    "zoom_out_reveal",
    "pan_left",
    "pan_right",
    "tilt_up_rise",
    "tilt_down_drop",
)

SCENE_SHIFT_TRANSITIONS: Tuple[str, ...] = ("whip_pan", "cross_dissolve")

# Normalize legacy aliases to the 6 canonical eased presets
_PRESET_ALIASES: Dict[str, str] = {
    "zoom_in": "zoom_in_slow",
    "zoom_in_slow": "zoom_in_slow",
    "slow_push_in": "zoom_in_slow",
    "fast_push_in": "zoom_in_slow",
    "static": "zoom_in_slow",
    "static_hold": "zoom_in_slow",
    "zoom_out": "zoom_out_reveal",
    "zoom_out_reveal": "zoom_out_reveal",
    "pull_back": "zoom_out_reveal",
    "pan_left": "pan_left",
    "pan_right": "pan_right",
    "pan_up": "tilt_up_rise",
    "tilt_up": "tilt_up_rise",
    "tilt_up_rise": "tilt_up_rise",
    "pan_down": "tilt_down_drop",
    "tilt_down": "tilt_down_drop",
    "tilt_down_drop": "tilt_down_drop",
    "subtle_drift": "pan_right",
    "slow_drift": "pan_left",
}


def normalize_camera_preset(name: Optional[str]) -> Optional[str]:
    """Map legacy or canonical camera names to one of ``CAMERA_PRESETS`` (or None)."""
    if not name:
        return None
    key = str(name).strip().lower()
    return _PRESET_ALIASES.get(key)


def rotate_camera_preset(
    prev_preset: Optional[str],
    index: int,
    preferred: Optional[str] = None,
) -> str:
    """Return a camera preset guaranteed not to repeat ``prev_preset``."""
    pref = normalize_camera_preset(preferred)
    prev = normalize_camera_preset(prev_preset)
    if pref and pref != prev:
        return pref

    n = len(CAMERA_PRESETS)
    cand = CAMERA_PRESETS[index % n]
    if cand == prev:
        cand = CAMERA_PRESETS[(index + 1) % n]
    return cand


def assign_camera_presets(
    scenes: List[Dict[str, Any]],
    allow_scene_shift_transitions: bool = True,
) -> List[Dict[str, Any]]:
    """Deterministically assign non-repeating eased camera presets across beats."""
    prev: Optional[str] = None
    prev_chapter: Optional[str] = None
    for idx, sc in enumerate(scenes):
        raw_cam = sc.get("camera") or sc.get("camera_movement")
        chosen = rotate_camera_preset(prev, idx, preferred=raw_cam)
        sc["camera"] = chosen
        sc["camera_movement"] = chosen
        prev = chosen

        chapter = sc.get("chapter") or sc.get("act") or sc.get("location")
        if (
            allow_scene_shift_transitions
            and idx > 0
            and (sc.get("scene_shift") or (chapter and prev_chapter and chapter != prev_chapter))
        ):
            if not sc.get("transition_in"):
                sc["transition_in"] = "cross_dissolve" if idx % 2 == 0 else "whip_pan"
        if chapter:
            prev_chapter = str(chapter)
    return scenes


def build_eased_zoompan_expr(
    movement: str,
    total_frames: int,
    cx: float = 0.50,
    cy: float = 0.50,
) -> Tuple[str, str, str]:
    """Return FFmpeg zoompan ``(z_expr, x_expr, y_expr)`` using smooth sine ease-in-out curve.

    Progress ``p`` runs 0 -> 1 across ``total_frames``; eased curve
    ``e = 0.5*(1-cos(PI*p))`` eliminates robotic linear starts/stops.
    """
    denom = max(1, int(total_frames) - 1)
    p = f"min(1,max(0,on/{denom}))"
    # Sine ease-in-out: smooth acceleration and deceleration
    ease = f"(0.5*(1-cos(PI*{p})))"
    preset = normalize_camera_preset(movement) or "zoom_in_slow"

    if preset == "zoom_out_reveal":
        z_expr = f"1.16-0.13*{ease}"
        x_expr = f"{cx:.2f}*(iw-iw/zoom)"
        y_expr = f"{cy:.2f}*(ih-ih/zoom)"
    elif preset == "pan_left":
        z_expr = "1.12"
        x_expr = f"(1-{ease})*(iw-iw/zoom)"
        y_expr = f"{cy:.2f}*(ih-ih/zoom)"
    elif preset == "pan_right":
        z_expr = "1.12"
        x_expr = f"{ease}*(iw-iw/zoom)"
        y_expr = f"{cy:.2f}*(ih-ih/zoom)"
    elif preset == "tilt_up_rise":
        z_expr = "1.12"
        x_expr = f"{cx:.2f}*(iw-iw/zoom)"
        y_expr = f"(1-{ease})*(ih-ih/zoom)"
    elif preset == "tilt_down_drop":
        z_expr = "1.12"
        x_expr = f"{cx:.2f}*(iw-iw/zoom)"
        y_expr = f"{ease}*(ih-ih/zoom)"
    else:  # zoom_in_slow
        z_expr = f"1.02+0.13*{ease}"
        x_expr = f"{cx:.2f}*(iw-iw/zoom)"
        y_expr = f"{cy:.2f}*(ih-ih/zoom)"

    return z_expr, x_expr, y_expr


def validate_pacing(scenes: List[Dict[str, Any]]) -> List[str]:
    """Check dynamic pacing targets: 2.0-3.0s hook/climax, 3.5-5.5s body. Returns warnings."""
    warnings: List[str] = []
    elapsed = 0.0
    for idx, sc in enumerate(scenes, start=1):
        dur = float(sc.get("duration") or sc.get("duration_s") or 0.0)
        if dur <= 0:
            continue
        is_hook = elapsed < 30.0
        is_climax = bool(
            sc.get("is_climax")
            or sc.get("is_twist")
            or sc.get("is_twist_reveal")
            or sc.get("beat_type") in ("hook", "climax", "twist", "twist_reveal")
        )
        if is_hook or is_climax:
            if dur < 1.5 or dur > 3.5:
                zone = "hook" if is_hook else "climax/twist"
                warnings.append(f"Beat {idx} ({zone}): {dur:.2f}s outside target 2.0-3.0s window")
        else:
            if dur < 2.8 or dur > 6.5:
                warnings.append(f"Beat {idx} (body): {dur:.2f}s outside target 3.5-5.5s window")
        elapsed += dur
    return warnings
