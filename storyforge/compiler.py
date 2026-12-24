"""Seamless Recap-Free Movie Compiler & 16:9 FB/IG Clip Slicer (Upgrade #10)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from storyforge.metadata_generator import (
    MetadataGenerator,
    format_hms,
    format_timestamp,
    sanitize_longform_title,
)
from storyforge.narration import get_audio_duration, get_best_subtitle_font
from storyforge.project_layout import ProjectLayout, find_project_layout
from storyforge.settings import resolve_channel_defaults
from storyforge.vram_guard import (
    DEFAULT_AUDIO_BITRATE,
    DEFAULT_CODEC,
    DEFAULT_QUALITY,
    build_audio_encode_args,
    build_video_encode_args,
    get_runtime_flags,
    normalize_codec,
    require_gpu,
)


def strip_recap_beats(
    beats: Sequence[Dict[str, Any]],
    is_first_part: bool,
    keep_recaps: bool = False,
) -> Tuple[List[Dict[str, Any]], int, float]:
    """Strip opening beats tagged ``is_recap: true`` on Parts 2..N.

    Returns ``(kept_beats, stripped_count, stripped_duration_s)``.
    """
    if is_first_part or keep_recaps:
        return list(beats), 0, 0.0

    stripped = 0
    stripped_dur = 0.0
    start_idx = 0
    for b in beats:
        if bool(b.get("is_recap")):
            stripped += 1
            stripped_dur += float(b.get("duration") or b.get("duration_s") or 0.0)
            start_idx += 1
        else:
            break
    return list(beats[start_idx:]), stripped, stripped_dur


def compute_merged_chapters(
    part_entries: Sequence[Dict[str, Any]],
    stinger_duration_s: float = 2.0,
) -> List[Dict[str, Any]]:
    """Compute exact YouTube chapter timestamps starting at ``0:00`` for merged parts."""
    chapters: List[Dict[str, Any]] = []
    elapsed = 0.0
    for idx, entry in enumerate(part_entries, start=1):
        if idx > 1:
            elapsed += stinger_duration_s
        title = str(entry.get("title") or f"Part {idx}").strip()
        sec = 0 if idx == 1 else int(round(elapsed))
        chapters.append({
            "part": idx,
            "seconds": sec,
            "timestamp": format_timestamp(sec),
            "title": f"Part {idx}: {title}" if not title.lower().startswith(f"part {idx}") else title,
        })
        elapsed += float(entry.get("effective_duration_s", 0.0))
    return chapters


def render_chapter_card(
    title_text: str,
    out_mp4: Path,
    duration_s: float = 2.0,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    quality: Optional[str] = None,
    codec: Optional[str] = None,
    allow_cpu: Optional[bool] = None,
) -> Path:
    """Render a sleek 1.5-2.5s chapter title card MP4 with subtle riser/chime audio."""
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    font = get_best_subtitle_font()
    safe_txt = title_text.upper().replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    fade_d = min(0.35, duration_s * 0.2)
    fade_out_st = max(0.0, duration_s - fade_d)

    vf = (
        f"drawbox=x=0:y=0:w=iw:h=ih:color=0x0E1218:t=fill,"
        f"drawbox=x={int(width*0.18)}:y={int(height*0.48)}:w={int(width*0.64)}:h=3:color=0xE8B931@0.85:t=fill,"
        f"drawtext=font='{font}':text='{safe_txt}':fontcolor=white:fontsize={int(height*0.048)}:"
        f"x=(w-text_w)/2:y=(h-text_h)/2-24,"
        f"fade=t=in:st=0:d={fade_d:.2f},fade=t=out:st={fade_out_st:.2f}:d={fade_d:.2f},"
        f"fps={fps}"
    )
    # Synthesize subtle low riser + soft chime tone normalized to -14 LUFS
    af = (
        f"aevalsrc='0.14*sin(2*PI*(75+60*t/{duration_s:.2f})*t)*sin(PI*t/{duration_s:.2f})"
        f"+0.08*sin(2*PI*523.25*t)*exp(-2.8*t)':s=48000:d={duration_s:.2f},"
        f"loudnorm=I=-14:TP=-1.5:LRA=7"
    )
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"color=c=0x0E1218:s={width}x{height}:d={duration_s:.2f}:r={fps}",
        "-f", "lavfi", "-i", af,
        "-vf", vf,
        *build_video_encode_args(quality=quality, fps=fps, allow_cpu=allow_cpu, codec=codec, probe_flags=not allow_cpu),
        *build_audio_encode_args(bitrate=DEFAULT_AUDIO_BITRATE, sample_rate=48000, channels=2),
        "-shortest",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out_mp4


def _can_stream_copy_segment(
    src_mp4: Path,
    width: int,
    height: int,
    fps: int,
    trim_start_s: float = 0.0,
    codec: Optional[str] = None,
) -> bool:
    """Return True if ``src_mp4`` already matches target HEVC/H.264, BT.709, timescale, and AAC params."""
    if trim_start_s > 0.05 or not src_mp4.is_file():
        return False
    try:
        res = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=codec_type,codec_name,width,height,pix_fmt,r_frame_rate,color_space,time_base,sample_rate,channels",
                "-of", "json",
                str(src_mp4),
            ],
            capture_output=True, text=True, timeout=5,
        )
        if res.returncode != 0:
            return False
        streams = json.loads(res.stdout or "{}").get("streams") or []
        v = next((s for s in streams if s.get("codec_type") == "video"), None)
        a = next((s for s in streams if s.get("codec_type") == "audio"), None)
        if not v or not a:
            return False
        rfr = str(v.get("r_frame_rate", "0/1"))
        num, den = (rfr.split("/") + ["1"])[:2]
        src_fps = float(num) / max(1.0, float(den))
        if codec is not None:
            codec_ok = v.get("codec_name") == normalize_codec(codec)
        else:
            codec_ok = v.get("codec_name") in ("hevc", "h264")
        return (
            codec_ok
            and int(v.get("width", 0)) == width
            and int(v.get("height", 0)) == height
            and v.get("pix_fmt") == "yuv420p"
            and abs(src_fps - float(fps)) < 0.05
            and v.get("time_base") == "1/15360"
            and a.get("codec_name") == "aac"
            and str(a.get("sample_rate")) == "48000"
            and int(a.get("channels", 0)) == 2
        )
    except Exception:
        return False


def _normalize_segment(
    src_mp4: Path,
    dst_mp4: Path,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    trim_start_s: float = 0.0,
    quality: Optional[str] = None,
    codec: Optional[str] = None,
    allow_cpu: Optional[bool] = None,
) -> Path:
    """Zero-CPU stream-copy when stream parameters already match, else normalize to target NVENC profile."""
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    if _can_stream_copy_segment(
        src_mp4, width=width, height=height, fps=fps, trim_start_s=trim_start_s, codec=codec
    ):
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(src_mp4), "-c:v", "copy", "-c:a", "copy", str(dst_mp4)],
            check=True, capture_output=True,
        )
        return dst_mp4

    cmd = ["ffmpeg", "-y"]
    if trim_start_s > 0.05:
        cmd.extend(["-ss", f"{trim_start_s:.3f}"])
    cmd.extend([
        "-i", str(src_mp4),
        "-vf", f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},fps={fps}",
        "-af", "aresample=48000,aformat=channel_layouts=stereo,loudnorm=I=-14:TP=-1.5:LRA=9",
        *build_video_encode_args(quality=quality, fps=fps, allow_cpu=allow_cpu, codec=codec, probe_flags=not allow_cpu),
        *build_audio_encode_args(bitrate=DEFAULT_AUDIO_BITRATE, sample_rate=48000, channels=2),
        str(dst_mp4),
    ])
    subprocess.run(cmd, check=True, capture_output=True)
    return dst_mp4


def slice_cliffhanger_clips(
    master_mp4: Path,
    story_data: Dict[str, Any],
    clips_dir: Optional[Path] = None,
    min_clip_s: int = 45,
    max_clip_s: int = 90,
    channel_label: str = "main",
    export_files: bool = False,
) -> List[Dict[str, Any]]:
    """Build (and optionally export) 45-90s 16:9 FB/IG cliffhanger clip specs & ffmpeg cmds."""
    master_mp4 = Path(master_mp4)
    total_s = 0.0
    if master_mp4.is_file():
        try:
            total_s = get_audio_duration(master_mp4)
        except Exception:
            total_s = 0.0
    if total_s <= 0:
        for sc in story_data.get("scenes") or story_data.get("beats") or []:
            if sc.get("end_time") is not None:
                total_s = max(total_s, float(sc["end_time"]))
            else:
                total_s += float(sc.get("duration") or sc.get("duration_s") or 4.0)

    if total_s <= 0:
        return []

    title = str(story_data.get("story_title") or story_data.get("title") or master_mp4.stem).strip()
    target_len = min(max_clip_s, max(min_clip_s, 65))
    clips: List[Dict[str, Any]] = []
    start = 0.0
    part_idx = 1

    while start < total_s and part_idx <= 6:
        remaining = total_s - start
        if remaining < 20 and part_idx > 1:
            break
        end = min(total_s, start + target_len)
        # Avoid tiny leftover tail by extending last clip within max_clip_s
        if 0 < (total_s - end) < 25 and (total_s - start) <= max_clip_s:
            end = total_s
        ss = format_hms(start)
        to = format_hms(end)
        out_name = f"clip_{part_idx:02d}.mp4"
        out_rel = f"final/clips/{out_name}"
        ffmpeg_cmd = f'ffmpeg -y -ss {ss} -to {to} -i "{master_mp4.name}" -c:v copy -c:a copy "{out_rel}"'
        caption = f"Part {part_idx} — {title}. Watch what happens next."
        pinned = f"Full movie streaming now on {channel_label}."
        entry = {
            "part": part_idx,
            "start_s": round(start, 2),
            "end_s": round(end, 2),
            "start_hms": ss,
            "end_hms": to,
            "duration_s": round(end - start, 2),
            "filename": out_name,
            "ffmpeg_cmd": ffmpeg_cmd,
            "caption": caption,
            "pinned_comment": pinned,
        }
        if export_files and clips_dir is not None and master_mp4.is_file():
            cdir = Path(clips_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            dst = cdir / out_name
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-ss", f"{start:.3f}",
                    "-to", f"{end:.3f}",
                    "-i", str(master_mp4),
                    "-c:v", "copy",
                    "-c:a", "copy",
                    "-movflags", "+faststart",
                    str(dst),
                ],
                check=True,
                capture_output=True,
            )
            entry["output_path"] = str(dst)
        clips.append(entry)
        if end >= total_s:
            break
        start = end
        part_idx += 1
    return clips


def compile_movie(
    movie_slug: str,
    part_slugs: Sequence[str],
    channel: str = "main",
    keep_recaps: bool = False,
    keep_temp: bool = False,
    export_clips: bool = False,
    stinger_duration_s: float = 2.0,
    workspace_dir: Optional[Path] = None,
    work_root: Optional[Path] = None,
    quality: Optional[str] = None,
    codec: Optional[str] = None,
    allow_cpu: Optional[bool] = None,
) -> Dict[str, Any]:
    """Compile multiple part bundles seamlessly into one Full Movie with chapter cards."""
    if not part_slugs:
        raise ValueError("compile_movie requires at least one part slug.")

    eff_codec = normalize_codec(codec if codec is not None else get_runtime_flags().get("codec", DEFAULT_CODEC))
    require_gpu("compile", allow_cpu=allow_cpu)

    ws = Path(workspace_dir or Path.cwd()).resolve()
    ch = resolve_channel_defaults(channel=channel, fallback_aspect_ratio="16:9")
    width, height, fps = int(ch["width"]), int(ch["height"]), int(ch["fps"])

    movie_layout = ProjectLayout(slug=movie_slug, workspace_dir=ws, work_root=work_root)
    movie_layout.ensure_dirs(include_clips=export_clips)

    part_entries: List[Dict[str, Any]] = []
    concat_files: List[Path] = []
    merged_scenes: List[Dict[str, Any]] = []
    stripped_total = 0

    try:
        for idx, p_slug in enumerate(part_slugs, start=1):
            p_layout = find_project_layout(p_slug, workspace_dir=ws, work_root=work_root)
            mp4 = p_layout.resolve_final_mp4()
            if mp4 is None or not mp4.is_file():
                raise FileNotFoundError(f"Part {idx} MP4 not found for '{p_slug}' in {p_layout.root}")

            script_path = p_layout.resolve_script_json()
            p_data: Dict[str, Any] = {}
            if script_path is not None:
                p_data = json.loads(script_path.read_text(encoding="utf-8"))

            raw_beats = p_data.get("scenes") or p_data.get("beats") or []
            kept_beats, stripped_n, trim_s = strip_recap_beats(
                raw_beats, is_first_part=(idx == 1), keep_recaps=keep_recaps
            )
            stripped_total += stripped_n

            # Determine trim duration precisely if recap beats have end_time
            if stripped_n > 0 and trim_s <= 0.0:
                last_recap = raw_beats[stripped_n - 1]
                if last_recap.get("end_time") is not None:
                    trim_s = float(last_recap["end_time"])

            raw_dur = get_audio_duration(mp4)
            eff_dur = max(0.2, raw_dur - trim_s)
            p_title = str(p_data.get("story_title") or p_data.get("title") or p_layout.slug.replace("_", " ").title())

            if idx > 1:
                card_path = movie_layout.work_render_dir / f"stinger_{idx:02d}.mp4"
                card_label = f"PART {idx} — {p_title}"
                render_chapter_card(
                    card_label, card_path,
                    duration_s=stinger_duration_s, width=width, height=height, fps=fps,
                    quality=quality, codec=eff_codec, allow_cpu=allow_cpu,
                )
                concat_files.append(card_path)

            seg_path = movie_layout.work_render_dir / f"part_{idx:02d}.mp4"
            _normalize_segment(
                mp4, seg_path,
                width=width, height=height, fps=fps, trim_start_s=trim_s,
                quality=quality, codec=eff_codec, allow_cpu=allow_cpu,
            )
            concat_files.append(seg_path)

            seg_real_dur = get_audio_duration(seg_path)
            part_entries.append({
                "part": idx,
                "slug": p_layout.slug,
                "title": p_title,
                "stripped_recap_beats": stripped_n,
                "trimmed_recap_s": round(trim_s, 3),
                "effective_duration_s": seg_real_dur,
                "source_mp4": str(mp4),
            })

            for b in kept_beats:
                b_copy = dict(b)
                b_copy.setdefault("chapter", f"Part {idx}: {p_title}")
                merged_scenes.append(b_copy)

        chapters = compute_merged_chapters(part_entries, stinger_duration_s=stinger_duration_s)

        concat_txt = movie_layout.work_render_dir / "compile_concat.txt"
        concat_txt.write_text(
            "\n".join(f"file '{p.resolve()}'" for p in concat_files) + "\n",
            encoding="utf-8",
        )
        out_mp4 = movie_layout.final_mp4
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "concat", "-safe", "0",
                "-i", str(concat_txt),
                "-c:v", "copy",
                "-c:a", "copy",
                "-movflags", "+faststart",
                str(out_mp4),
            ],
            check=True,
            capture_output=True,
        )

        # Build merged story_script.json + publish_pack.md
        raw_movie_title = movie_slug.replace("_", " ").title()
        if "full movie" not in raw_movie_title.lower():
            movie_title = sanitize_longform_title(f"{raw_movie_title} (Full Movie)", is_subsequent_part=True, max_chars=64)
        else:
            movie_title = sanitize_longform_title(raw_movie_title, is_subsequent_part=True, max_chars=64)

        merged_story: Dict[str, Any] = {
            "story_title": movie_title,
            "channel": ch["channel"] or channel,
            "aspect_ratio": ch["aspect_ratio"],
            "is_compilation": True,
            "parts": part_entries,
            "chapters": [{"seconds": c["seconds"], "timestamp": c["timestamp"], "title": c["title"]} for c in chapters],
            "scenes": merged_scenes,
            "summary": f"Complete uninterrupted compilation of {', '.join(e['title'] for e in part_entries)}.",
        }
        movie_layout.script_json.write_text(json.dumps(merged_story, indent=2), encoding="utf-8")

        clips = slice_cliffhanger_clips(
            master_mp4=out_mp4,
            story_data=merged_story,
            clips_dir=movie_layout.clips_dir,
            channel_label=str(ch["channel"] or "main"),
            export_files=export_clips,
        )
        merged_story["reels_shorts_pack"] = clips

        meta_gen = MetadataGenerator()
        pack_md = meta_gen.generate_publish_pack(
            bundle_dir=movie_layout.root,
            story_data=merged_story,
            channel=ch["channel"] or channel,
        )
        total_dur = get_audio_duration(out_mp4)
        return {
            "movie_slug": movie_layout.slug,
            "mp4_path": out_mp4,
            "publish_pack_path": pack_md,
            "script_path": movie_layout.script_json,
            "chapters": chapters,
            "parts": part_entries,
            "stripped_recap_beats": stripped_total,
            "total_duration_s": total_dur,
            "clips": clips,
        }
    finally:
        movie_layout.cleanup_work_dir(keep_temp=keep_temp)


def _probe_media_integrity(path: Path) -> Dict[str, Any]:
    """Probe streams, duration, fps, and packet/frame count via ``ffprobe``."""
    res = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-count_packets",
            "-show_entries", "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,nb_read_packets",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {(res.stderr or '').strip()}")
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    dur = float((data.get("format") or {}).get("duration") or 0.0)
    fps = 30.0
    frames = 0
    if v:
        rfr = str(v.get("r_frame_rate", "30/1"))
        num, den = (rfr.split("/") + ["1"])[:2]
        fps = float(num) / max(1.0, float(den))
        raw_cnt = v.get("nb_read_packets")
        if raw_cnt is not None and str(raw_cnt).isdigit():
            frames = int(raw_cnt)
    return {
        "has_video": v is not None,
        "has_audio": a is not None,
        "video_codec": (v or {}).get("codec_name"),
        "audio_codec": (a or {}).get("codec_name"),
        "width": int((v or {}).get("width") or 0),
        "height": int((v or {}).get("height") or 0),
        "fps": fps,
        "frames": frames,
        "duration_s": dur,
    }


def compress_video(
    input_mp4: Path,
    output_mp4: Optional[Path] = None,
    codec: str = DEFAULT_CODEC,
    cq: Optional[int] = None,
    quality: str = DEFAULT_QUALITY,
    in_place: bool = False,
) -> Dict[str, Any]:
    """GPU-compress an MP4 via tuned RTX 3050 NVENC while copying audio untouched (``-c:a copy``).

    Writes to a temp file first, verifies duration, frame count, and streams via ``ffprobe``,
    and replaces the original ONLY when ``in_place=True``.
    """
    eff_codec = normalize_codec(codec)
    require_gpu("compress", allow_cpu=False)

    src = Path(input_mp4).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Input video not found: {src}")

    if in_place:
        dst = src
    elif output_mp4 is not None:
        dst = Path(output_mp4).resolve()
    else:
        dst = src.with_name(f"{src.stem}_compact{src.suffix}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dst.parent / f".{dst.stem}.tmp.{os.getpid()}{dst.suffix}"

    src_info = _probe_media_integrity(src)
    if not src_info["has_video"]:
        raise RuntimeError(f"Input has no video stream: {src}")

    fps_int = max(1, int(round(src_info["fps"])))
    v_args = build_video_encode_args(
        quality=quality,
        fps=fps_int,
        allow_cpu=False,
        codec=eff_codec,
        cq=cq,
        probe_flags=True,
    )
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
        "-map", "0:v:0",
    ]
    if src_info["has_audio"]:
        cmd.extend(["-map", "0:a?", "-c:a", "copy"])
    else:
        cmd.append("-an")
    cmd.extend(v_args)
    cmd.append(str(tmp_out))

    before_bytes = src.stat().st_size
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg compress failed: {(res.stderr or '').strip()[-800:]}")

        dst_info = _probe_media_integrity(tmp_out)
        if not dst_info["has_video"]:
            raise RuntimeError("Compressed output is missing video stream.")
        if src_info["has_audio"] and not dst_info["has_audio"]:
            raise RuntimeError("Compressed output dropped audio stream.")
        dur_diff = abs(dst_info["duration_s"] - src_info["duration_s"])
        if dur_diff > max(0.25, 2.0 / fps_int):
            raise RuntimeError(
                f"Duration mismatch after compress: src={src_info['duration_s']:.3f}s "
                f"dst={dst_info['duration_s']:.3f}s (diff={dur_diff:.3f}s)"
            )
        if src_info["frames"] > 0 and dst_info["frames"] != src_info["frames"]:
            raise RuntimeError(
                f"Frame count mismatch after compress: src={src_info['frames']} dst={dst_info['frames']}"
            )

        after_bytes = tmp_out.stat().st_size
        import time as _time
        last_perm_err: Optional[PermissionError] = None
        for _attempt in range(5):
            try:
                os.replace(tmp_out, dst)
                last_perm_err = None
                break
            except PermissionError as _exc:
                last_perm_err = _exc
                _time.sleep(0.2 * (_attempt + 1))
        if last_perm_err is not None:
            raise last_perm_err
    except Exception:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
        raise

    before_mb = before_bytes / (1024.0 * 1024.0)
    after_mb = after_bytes / (1024.0 * 1024.0)
    saved_pct = ((before_bytes - after_bytes) / before_bytes * 100.0) if before_bytes > 0 else 0.0
    return {
        "input_mp4": str(src),
        "output_mp4": str(dst),
        "codec": eff_codec,
        "encoder": f"{eff_codec}_nvenc",
        "in_place": bool(in_place),
        "before_bytes": before_bytes,
        "after_bytes": after_bytes,
        "before_mb": round(before_mb, 2),
        "after_mb": round(after_mb, 2),
        "saved_pct": round(saved_pct, 1),
        "duration_s": round(dst_info["duration_s"], 3),
        "frames": dst_info["frames"],
    }
