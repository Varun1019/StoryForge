"""FFmpeg video composition engine for StoryForge."""

from __future__ import annotations

import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Dict, Any, Optional

from storyforge.audio_manager import AudioManager
from storyforge.audio_mixer import AudioMixer
from storyforge.camera import assign_camera_presets, build_eased_zoompan_expr
from storyforge.effects import (
    build_atmosphere_filters,
    build_fx_filters,
    build_grade_filter,
    generate_story_hud_ass,
)
from storyforge.narration import _format_ass_time, get_best_subtitle_font
from storyforge.parallax import ParallaxEngine, batch_generate_depth_maps
from storyforge.project_layout import assert_not_raw_paths
from storyforge.vram_guard import (
    DEFAULT_AUDIO_BITRATE,
    DEFAULT_CODEC,
    DEFAULT_QUALITY,
    GpuGuardError,
    build_audio_encode_args,
    build_video_encode_args,
    get_runtime_flags,
    normalize_codec,
    normalize_quality_preset,
    require_gpu,
    unload_gpu_stage,
)

EXPORT_PROFILE_LANDSCAPE = {
    "name": "16:9 Landscape Master",
    "width": 1920,
    "height": 1080,
    "aspect_ratio": "16:9",
    "fps": 30,
    "vcodec": "h264_nvenc",
    "pix_fmt": "yuv420p",
}

EXPORT_PROFILE_VERTICAL = {
    "name": "9:16 Vertical Short/Reel",
    "width": 1080,
    "height": 1920,
    "aspect_ratio": "9:16",
    "fps": 30,
    "vcodec": "h264_nvenc",
    "pix_fmt": "yuv420p",
}


def build_kinetic_fx_filters(
    fx_spec: Any,
    duration: float,
    fps: int = 30,
    width: int = 1920,
    height: int = 1080,
) -> List[str]:
    """Delegate kinetic beat FX filter construction to ``storyforge.effects``."""
    return build_fx_filters(fx_spec, duration=duration, fps=fps, width=width, height=height)


def _escape_ass_text(text: str) -> str:
    return str(text).replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", "\\N")


def generate_hud_overlay_ass(
    scenes: List[Dict[str, Any]],
    out_path: Path,
    width: int = 1920,
    height: int = 1080,
) -> Optional[Path]:
    """Generate non-colliding upper-left/upper-right storytelling HUDs and day/act cards."""
    return generate_story_hud_ass(scenes=scenes, out_path=out_path, width=width, height=height)


class VideoEngine:
    """Composes scenes, Ken Burns camera movements, audio tracks, and subtitles into MP4."""

    def __init__(self, audio_manager: Optional[AudioManager] = None):
        self.audio_manager = audio_manager or AudioManager()
        self.nvenc_available = self._detect_nvenc()

    def _detect_nvenc(self) -> bool:
        """Detect whether FFmpeg supports NVIDIA NVENC hardware acceleration."""
        try:
            res = subprocess.run(
                ["ffmpeg", "-hide_banner", "-encoders"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return "h264_nvenc" in res.stdout
        except Exception:
            return False

    def reframe_to_vertical(
        self,
        input_video: Path,
        output_video: Path,
        mode: str = "smart_crop",
        start_time: Optional[float] = None,
        duration: Optional[float] = None,
        fps: int = 30,
        quality_preset: Optional[str] = None,
        allow_cpu: Optional[bool] = None,
    ) -> Path:
        """Reframe landscape 16:9 video into vertical 9:16 (1080x1920) without stretching."""
        output_video.parent.mkdir(parents=True, exist_ok=True)
        time_args = []
        if start_time is not None:
            time_args.extend(["-ss", f"{start_time:.3f}"])
        if duration is not None:
            time_args.extend(["-t", f"{duration:.3f}"])

        v_args = build_video_encode_args(quality=quality_preset, fps=fps, allow_cpu=allow_cpu)
        a_args = build_audio_encode_args(bitrate=DEFAULT_AUDIO_BITRATE, sample_rate=48000, channels=2)

        if mode == "blur_backdrop":
            # Ambient blurred background + centered crisp 16:9 foreground
            filter_complex = (
                "[0:v]split=2[bg_src][fg_src];"
                "[bg_src]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=luma_radius=25:luma_power=2[bg];"
                "[fg_src]scale=1080:-1[fg];"
                "[bg][fg]overlay=(W-w)/2:(H-h)/2[outv]"
            )
            cmd = [
                "ffmpeg", "-y",
                *time_args,
                "-i", str(input_video),
                "-filter_complex", filter_complex,
                "-map", "[outv]",
                "-map", "0:a?",
                *v_args,
                *a_args,
                str(output_video)
            ]
        else:
            # Default "smart_crop": Scale height to 1920 and center crop 1080 width (safe-area centered)
            vf = "scale=-1:1920:force_original_aspect_ratio=increase,crop=1080:1920:(in_w-1080)/2:0,fps=" + str(fps)
            cmd = [
                "ffmpeg", "-y",
                *time_args,
                "-i", str(input_video),
                "-vf", vf,
                *v_args,
                *a_args,
                str(output_video)
            ]

        subprocess.run(cmd, check=True, capture_output=True)
        return output_video

    def render_scene_clip(
        self,
        image_path: Path,
        duration: float,
        out_clip: Path,
        movement: str = "zoom_in",
        fps: int = 30,
        width: int = 1920,
        height: int = 1080,
        emotion: Optional[str] = None,
        shot_type: Optional[str] = None,
        subject_position: Optional[str] = None,
        transition_in: Optional[str] = None,
        transition_out: Optional[str] = None,
        apply_effects: bool = True,
        style_preset: str = "dark_cinematic",
        flash_color: str = "white",
        atmosphere: Optional[str] = None,
        color_grade: Optional[str] = None,
        accent_fx: Optional[str] = None,
        use_nvenc: bool = True,
        quality_preset: Optional[str] = None,
        allow_cpu: Optional[bool] = None,
        depth_path: Optional[Path] = None,
    ) -> Path:
        """Render a single still image or video clip (CUDA compositor + h264_nvenc by default)."""
        out_clip.parent.mkdir(parents=True, exist_ok=True)
        eff_allow_cpu = get_runtime_flags()["allow_cpu"] if allow_cpu is None else bool(allow_cpu)
        eff_quality = normalize_quality_preset(quality_preset or get_runtime_flags()["quality"])
        total_frames = max(1, int(round(duration * fps)))

        # If image_path is already a video clip (e.g. from Flow video generation), format/loop it
        if image_path.suffix.lower() in [".mp4", ".mov", ".webm", ".mkv"]:
            filter_chain = (
                f"scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},"
                f"fps={fps}"
            )
            cmd = [
                "ffmpeg", "-y",
                "-stream_loop", "-1",
                "-i", str(image_path),
                "-t", f"{duration:.3f}",
                "-vf", filter_chain,
                "-an",
                *build_video_encode_args(quality=eff_quality, fps=fps, allow_cpu=eff_allow_cpu),
                str(out_clip)
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            return out_clip

        # Default GPU path: PyTorch CUDA compositor piped directly into h264_nvenc (zero CPU zoompan)
        if not eff_allow_cpu:
            require_gpu("render_scene_clip", allow_cpu=False, check_vram=False)
            from storyforge.gpu_compositor import GpuCompositor

            comp = GpuCompositor(
                width=width,
                height=height,
                fps=fps,
                quality=eff_quality,
                allow_cpu=False,
            )
            try:
                scene_spec = {
                    "image_path": str(image_path),
                    "duration": float(duration),
                    "camera_movement": movement,
                    "emotion": emotion,
                    "shot_type": shot_type,
                    "subject_position": subject_position,
                    "transition_in": transition_in,
                    "transition_out": transition_out,
                    "apply_effects": apply_effects,
                    "style_preset": style_preset,
                    "flash_color": flash_color,
                    "atmosphere": atmosphere,
                    "color_grade": color_grade,
                    "fx": accent_fx,
                }
                depth_map = {0: Path(depth_path)} if depth_path else None
                comp.render_timeline_to_mp4(
                    scenes=[scene_spec],
                    output_mp4=out_clip,
                    depth_map_by_idx=depth_map,
                    burn_subtitles=False,
                    style_preset=style_preset,
                    apply_effects=apply_effects,
                )
            finally:
                comp.unload()
            return out_clip

        # Explicit --allow-cpu legacy FFmpeg zoompan path (only reachable when allow_cpu=True)
        pos = (subject_position or "").lower()
        cx = 0.35 if "left" in pos else (0.65 if "right" in pos else 0.50)
        st = (shot_type or "").upper()
        cy = 0.65 if ("background_isolated" in pos or st == "LOW_ANGLE_HEROIC") else (0.35 if st == "HIGH_ANGLE_VULNERABLE" else 0.50)
        emo = (emotion or "").upper()
        mov = movement.lower().strip()
        if mov in ["tension_shake", "shake"]:
            zoom_expr = "1.06"
            x_expr = f"({cx:.2f}*(iw-iw/zoom) + sin(on*0.75)*6)"
            y_expr = f"({cy:.2f}*(ih-ih/zoom) + cos(on*0.85)*6)"
        else:
            effective_mov = mov
            if emo in ["PANIC", "ACTION", "CHASE"] and mov == "zoom_in":
                effective_mov = "zoom_in_slow"
            elif st == "HIGH_ANGLE_VULNERABLE" and mov == "zoom_in":
                effective_mov = "zoom_out_reveal"
            elif emo in ["DISCOVERY", "EXPLORATION"] and mov == "zoom_in":
                effective_mov = "pan_right"
            zoom_expr, x_expr, y_expr = build_eased_zoompan_expr(
                movement=effective_mov,
                total_frames=total_frames,
                cx=cx,
                cy=cy,
            )

        pre_w = width * 2
        pre_h = height * 2
        filter_steps = [
            f"scale={pre_w}:{pre_h}:force_original_aspect_ratio=increase",
            f"crop={pre_w}:{pre_h}",
            f"zoompan=z='{zoom_expr}':x='{x_expr}':y='{y_expr}':d={total_frames}:s={pre_w}x{pre_h}:fps={fps}",
            f"scale={width}:{height}:flags=lanczos",
        ]
        grade_filt = build_grade_filter(color_grade)
        if grade_filt:
            filter_steps.append(grade_filt)
        filter_steps.extend(build_fx_filters(accent_fx, duration=duration, fps=fps, width=width, height=height))
        atmos = (atmosphere or "").lower().strip()
        if not atmos and apply_effects and style_preset == "dark_cinematic":
            atmos = "dust"
        atmos_filters = build_atmosphere_filters(atmos, width=width, height=height)
        if atmos_filters:
            filter_steps.extend(atmos_filters)
        elif atmos != "none" and apply_effects:
            if emo in ["DREAD", "SUSPENSE", "SHOCK"]:
                filter_steps.append("vignette=PI/6")
            filter_steps.append("noise=c1s=4:c0f=u")

        if transition_in == "dip_to_black":
            filter_steps.append(f"fade=t=in:st=0:d={min(0.20, max(0.12, duration / 6)):.3f}:c=black")
        elif transition_in in ("crossfade", "cross_dissolve"):
            filter_steps.append(f"fade=t=in:st=0:d={min(0.35, max(0.1, duration / 4)):.2f}")
        elif transition_in == "flash_frame":
            col = flash_color if flash_color in ["white", "black", "dark_red", "red"] else "white"
            col_code = "0x8B0000" if col == "dark_red" else col
            filter_steps.append(f"fade=t=in:st=0:d={max(0.067, 3.0 / fps):.3f}:c={col_code}")
        elif transition_in == "whip_pan":
            filter_steps.append(f"avgblur=sizeX=36:sizeY=0:enable='lte(t,{max(0.067, 3.0 / fps):.3f})'")

        if transition_out == "dip_to_black":
            fade_out_d = min(0.35, max(0.25, duration / 5))
            filter_steps.append(f"fade=t=out:st={max(0.0, duration - fade_out_d):.3f}:d={fade_out_d:.3f}:c=black")
        elif transition_out in ("crossfade", "cross_dissolve"):
            fade_out_d = min(0.35, max(0.1, duration / 4))
            filter_steps.append(f"fade=t=out:st={max(0.0, duration - fade_out_d):.2f}:d={fade_out_d:.2f}")
        elif transition_out == "flash_frame":
            flash_d = max(0.066, 2.0 / fps)
            col = flash_color if flash_color in ["white", "black", "dark_red", "red"] else "white"
            col_code = "0x8B0000" if col == "dark_red" else col
            filter_steps.append(f"fade=t=out:st={max(0.0, duration - flash_d):.3f}:d={flash_d:.3f}:c={col_code}")
        elif transition_out == "whip_pan":
            filter_steps.append(f"avgblur=sizeX=36:sizeY=0:enable='gte(t,{max(0.0, duration - max(0.067, 3.0 / fps)):.3f})'")

        cmd = [
            "ffmpeg", "-y",
            "-loop", "1",
            "-i", str(image_path),
            "-t", f"{duration:.3f}",
            "-vf", ",".join(filter_steps),
            *build_video_encode_args(quality=eff_quality, fps=fps, allow_cpu=True),
            str(out_clip)
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return out_clip

    def render_scene_video_clip(
        self,
        video_path: Path,
        duration: float,
        out_clip: Path,
        fps: int = 30,
        width: int = 1920,
        height: int = 1080,
        accent_fx: Optional[Any] = None,
        quality_preset: Optional[str] = None,
        allow_cpu: Optional[bool] = None,
    ) -> Path:
        """Scale, crop, and trim/loop video clip to match exact scene duration."""
        vf_parts = [
            f"scale={width}:{height}:force_original_aspect_ratio=increase",
            f"crop={width}:{height}",
            f"fps={fps}",
        ]
        vf_parts.extend(build_kinetic_fx_filters(accent_fx, duration=duration, fps=fps, width=width, height=height))
        vf = ",".join(vf_parts)
        cmd = [
            "ffmpeg", "-y",
            "-stream_loop", "-1",
            "-i", str(video_path),
            "-t", f"{duration:.3f}",
            "-vf", vf,
            *build_video_encode_args(quality=quality_preset, fps=fps, allow_cpu=allow_cpu),
            "-an",
            str(out_clip)
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return out_clip

    def build_full_video(
        self,
        scenes: List[Dict[str, Any]],
        narration_audio: Path,
        subtitles_ass: Optional[Path],
        output_mp4: Path,
        temp_dir: Path,
        fps: int = 30,
        width: int = 1920,
        height: int = 1080,
        bgm_path: Optional[Path] = None,
        room_tone_path: Optional[Path] = None,
        ambience_bed: Optional[str] = None,
        burn_subtitles: bool = True,
        require_video_clips: bool = False,
        use_nvenc: bool = True,
        quality_preset: str = DEFAULT_QUALITY,
        codec: Optional[str] = None,
        style_preset: str = "dark_cinematic",
        apply_effects: bool = True,
        parallax_mode: str = "off",
        depth_dir: Optional[Path] = None,
        allow_cpu: Optional[bool] = None,
    ) -> Path:
        """Combine all scenes, FX, 3-layer audio, HUDs, and subtitles into final MP4.

        Default path runs strictly on CUDA via ``GpuCompositor`` piped directly to
        FFmpeg ``hevc_nvenc`` (or ``h264_nvenc`` fallback) with zero CPU ``zoompan``,
        zero disk frame dumps, and zero silent CPU fallback.
        """
        from storyforge.flow_clean import assert_no_raw_images

        eff_allow_cpu = get_runtime_flags()["allow_cpu"] if allow_cpu is None else bool(allow_cpu)
        eff_quality = normalize_quality_preset(quality_preset or get_runtime_flags()["quality"])
        eff_codec = normalize_codec(codec if codec is not None else get_runtime_flags().get("codec", DEFAULT_CODEC))
        require_gpu("render", allow_cpu=eff_allow_cpu)

        asset_paths = [sc.get("image_path") for sc in scenes if sc.get("image_path")]
        video_paths = [sc.get("video_path") for sc in scenes if sc.get("video_path")]
        assert_no_raw_images(asset_paths)
        assert_not_raw_paths(asset_paths + video_paths)
        temp_dir.mkdir(parents=True, exist_ok=True)
        output_mp4.parent.mkdir(parents=True, exist_ok=True)

        # Deterministic non-repeating eased camera preset rotation (Upgrade #1)
        assign_camera_presets(scenes)

        # Pre-compute depth maps if 2.5D parallax enabled, then free VRAM immediately (Upgrade #2)
        depth_map_by_idx: Dict[int, Path] = {}
        if parallax_mode and parallax_mode != "off":
            p_depth_dir = Path(depth_dir) if depth_dir else (temp_dir.parent / "depth")
            depth_map_by_idx = batch_generate_depth_maps(
                scenes,
                work_depth_dir=p_depth_dir,
                mode=parallax_mode,
                allow_cpu=eff_allow_cpu,
            )
            if not depth_map_by_idx:
                print("  [!] 2.5D parallax weights absent locally; using GPU Eased Ken Burns.")

        # Automatically detect silence drops, twist reveals, and pair transitions
        for i, sc in enumerate(scenes):
            bgm_act = str(sc.get("bgm_action") or sc.get("bgm_mood") or "").lower()
            is_twist = bool(sc.get("is_twist_reveal") or sc.get("is_twist") or sc.get("beat_type") in ["twist", "twist_reveal"])

            trans_out = sc.get("transition_out")
            if not trans_out:
                if bgm_act in ["drop_to_silence", "silence", "mute"] or is_twist:
                    trans_out = "dip_to_black"
                    sc["transition_out"] = trans_out
                else:
                    trans_out = "hard_cut"

            # Auto-pair exit transitions with corresponding entrance transition on next beat
            if trans_out in ["dip_to_black", "flash_frame", "whip_pan"]:
                if i + 1 < len(scenes) and not scenes[i + 1].get("transition_in"):
                    scenes[i + 1]["transition_in"] = trans_out

            if is_twist:
                if not sc.get("transition_in"):
                    sc["transition_in"] = "dip_to_black"
                if i > 0 and not scenes[i - 1].get("transition_out"):
                    scenes[i - 1]["transition_out"] = "dip_to_black"

            # Automatic act-based color grading progression across story (respects explicit grade tag)
            if not sc.get("color_grade") and not sc.get("grade"):
                if sc.get("is_flashback"):
                    sc["color_grade"] = "warm_flashback"
                elif len(scenes) > 1:
                    progress = i / max(1, len(scenes) - 1)
                    if progress < 0.35:
                        sc["color_grade"] = "bright_hook"
                    elif progress < 0.75:
                        sc["color_grade"] = "cold_dread"
                    else:
                        sc["color_grade"] = "cold_dread"
            elif sc.get("grade") and not sc.get("color_grade"):
                sc["color_grade"] = sc["grade"]

        if require_video_clips:
            for idx, sc in enumerate(scenes, start=1):
                if not (sc.get("video_path") and Path(sc["video_path"]).is_file()):
                    raise ValueError(
                        f"Scene {idx} missing required AI video clip: '{sc.get('video_path')}'. "
                        "Per production requirements, long-form videos must use actual video clips."
                    )

        # Compute exact start timestamps & 3-layer audio graph BEFORE rendering
        total_duration = sum(float(s["duration"]) for s in scenes)
        current_time = 0.0
        for scene in scenes:
            scene["start_time"] = current_time
            current_time += float(scene["duration"])

        mixer = AudioMixer(self.audio_manager)
        audio_inputs, audio_filter_str, _ = mixer.build_audio_filter_graph(
            scenes=scenes,
            narration_audio=narration_audio,
            bgm_path=bgm_path,
            room_tone_path=room_tone_path,
            ambience_bed=ambience_bed,
            total_duration=total_duration,
        )

        # DEFAULT GPU PATH: single-pass PyTorch CUDA compositor -> raw RGB24 pipe -> h264_nvenc
        if not eff_allow_cpu:
            from storyforge.gpu_compositor import GpuCompositor

            compositor = GpuCompositor(
                width=width,
                height=height,
                fps=fps,
                quality=eff_quality,
                codec=eff_codec,
                allow_cpu=False,
            )
            try:
                compositor.render_timeline_to_mp4(
                    scenes=scenes,
                    output_mp4=output_mp4,
                    depth_map_by_idx=depth_map_by_idx,
                    subtitles_ass=subtitles_ass,
                    audio_inputs=audio_inputs,
                    audio_filter_complex=audio_filter_str,
                    audio_map="[out_audio]",
                    audio_bitrate=DEFAULT_AUDIO_BITRATE,
                    style_preset=style_preset,
                    apply_effects=apply_effects,
                    burn_subtitles=burn_subtitles,
                )
            finally:
                compositor.unload()
            return output_mp4

        # EXPLICIT --allow-cpu PATH (legacy FFmpeg clip rendering + libx264)
        parallax_engine: Optional[ParallaxEngine] = None
        if parallax_mode and parallax_mode != "off" and depth_map_by_idx:
            p_depth_dir = Path(depth_dir) if depth_dir else (temp_dir.parent / "depth")
            parallax_engine = ParallaxEngine(work_depth_dir=p_depth_dir, mode=parallax_mode, allow_cpu=True)

        def _render_scene_worker(item):
            idx, scene = item
            clip_path = temp_dir / f"clip_{idx:02d}.mp4"
            duration = scene["duration"]
            if scene.get("video_path") and Path(scene["video_path"]).is_file():
                self.render_scene_video_clip(
                    Path(scene["video_path"]),
                    duration,
                    clip_path,
                    fps=fps,
                    width=width,
                    height=height,
                    accent_fx=scene.get("fx") or scene.get("accent_fx"),
                    quality_preset=eff_quality,
                    allow_cpu=True,
                )
            else:
                image_path = Path(scene["image_path"])
                movement = scene.get("camera_movement", "zoom_in")
                if parallax_engine is not None and (idx - 1) in depth_map_by_idx:
                    rendered_p = parallax_engine.render_parallax_clip(
                        image_path=image_path,
                        depth_path=depth_map_by_idx[idx - 1],
                        out_clip=clip_path,
                        duration=duration,
                        fps=fps,
                        width=width,
                        height=height,
                        direction=movement,
                    )
                    if rendered_p is not None:
                        return idx, clip_path
                self.render_scene_clip(
                    image_path,
                    duration,
                    clip_path,
                    movement=movement,
                    fps=fps,
                    width=width,
                    height=height,
                    emotion=scene.get("emotion"),
                    shot_type=scene.get("shot_type"),
                    subject_position=scene.get("subject_position"),
                    transition_in=scene.get("transition_in"),
                    transition_out=scene.get("transition_out"),
                    flash_color=scene.get("flash_color", "white"),
                    atmosphere=scene.get("atmosphere"),
                    color_grade=scene.get("grade") or scene.get("color_grade"),
                    accent_fx=scene.get("fx") or scene.get("accent_fx"),
                    apply_effects=scene.get("apply_effects", apply_effects),
                    style_preset=scene.get("style_preset", style_preset),
                    quality_preset=eff_quality,
                    allow_cpu=True,
                )
            return idx, clip_path

        max_workers = min(os.cpu_count() or 4, 4)
        try:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                results = list(executor.map(_render_scene_worker, enumerate(scenes, start=1)))
        finally:
            if parallax_engine is not None:
                parallax_engine.unload()

        results.sort(key=lambda x: x[0])
        clip_paths = [r[1] for r in results]

        concat_list = temp_dir / "concat_list.txt"
        with open(concat_list, "w", encoding="utf-8") as f:
            for cp in clip_paths:
                f.write(f"file '{cp.resolve()}'\n")

        raw_video = temp_dir / "concatenated_visual.mp4"
        subprocess.run([
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_list),
            "-c", "copy",
            str(raw_video)
        ], check=True, capture_output=True)

        hud_ass = generate_hud_overlay_ass(
            scenes=scenes,
            out_path=temp_dir / "hud_overlays.ass",
            width=width,
            height=height,
        )
        should_burn = burn_subtitles and subtitles_ass and Path(subtitles_ass).is_file()
        v_filters: List[str] = []
        if should_burn:
            sub_path_escaped = str(Path(subtitles_ass).resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
            v_filters.append(f"ass='{sub_path_escaped}'")
        if hud_ass and hud_ass.is_file():
            hud_path_escaped = str(hud_ass.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
            v_filters.append(f"ass='{hud_path_escaped}'")

        if v_filters:
            video_filter_str = f";[0:v]{','.join(v_filters)}[out_video]"
            video_map = "[out_video]"
        else:
            video_filter_str = ""
            video_map = "0:v"

        final_cmd = [
            "ffmpeg", "-y",
            "-i", str(raw_video),
            *audio_inputs,
            "-filter_complex", f"{audio_filter_str}{video_filter_str}",
            "-map", video_map,
            "-map", "[out_audio]",
            *build_video_encode_args(quality=eff_quality, fps=fps, allow_cpu=True, codec=eff_codec),
            *build_audio_encode_args(bitrate=DEFAULT_AUDIO_BITRATE, sample_rate=48000, channels=2),
            "-shortest",
            str(output_mp4)
        ]
        subprocess.run(final_cmd, check=True, capture_output=True, text=True)
        return output_mp4
