"""Publishing & Metadata Engine for StoryForge.

Generates YouTube-ready viral title, high-CTR description, targeted hashtags,
short social caption, and extracts optimal high-contrast thumbnail frames.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple


_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F000-\U0001F2FF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)

BANNED_AI_HASHTAGS = {
    "#aivideo",
    "#ai",
    "#aistory",
    "#aigenerated",
    "#aiart",
    "#aifilm",
    "#aishorts",
    "#storyforge",
    "#autostudio",
    "#viralstories",
    "#fyp",
    "#viral",
}
BANNED_LONGFORM_HASHTAGS = BANNED_AI_HASHTAGS | {"#shorts", "#reels", "#shortschannel"}
BANNED_AI_TAG_TERMS = {
    "ai",
    "ai video",
    "ai story",
    "aivideo",
    "aistory",
    "ai generated",
    "ai art",
    "ai film",
    "ai shorts",
    "storyforge",
    "autostudio",
    "viralstories",
    "fyp",
    "viral",
}

_LEFTOVER_NICHE_TAGS = {
    "#thriftfinds": ("thrift", "thrifted", "thrift store", "vintage shop"),
    "#garagesale": ("garage sale", "yard sale", "estate sale"),
}

_GENERIC_DESCRIPTION_PHRASES = (
    "lorem ipsum",
    "insert description here",
    "placeholder description",
    "add your story summary",
    "story description goes here",
)


def strip_banned_ai_hashtags(text: str) -> str:
    """Remove banned AI, tool-leak, and spam hashtags from text."""
    if not text:
        return ""
    cleaned = re.sub(
        r"(?<!\w)#(?:aivideo|ai|aistory|aigenerated|aiart|aifilm|aishorts|storyforge|autostudio|viralstories|fyp|viral)\b",
        "",
        text,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def sanitize_hashtags_for_channel(
    hashtags: List[str],
    channel: Optional[str] = None,
    aspect_ratio: str = "16:9",
    script_text: str = "",
    min_tags: int = 3,
    max_tags: int = 5,
) -> List[str]:
    """Strip banned, tool-leak, cross-channel, and unrelated niche hashtags."""
    ch_l = str(channel or "").strip().lower()
    is_main_16_9 = (aspect_ratio == "16:9") or ch_l in ("main", "longform_30m", "feelgood_15m")
    script_l = (script_text or "").lower()

    kept: List[str] = []
    seen = set()
    for raw in hashtags or []:
        t = str(raw).strip()
        if not t:
            continue
        if not t.startswith("#"):
            t = "#" + re.sub(r"\s+", "", t)
        tl = t.lower()
        if tl in BANNED_AI_HASHTAGS:
            continue
        if is_main_16_9 and tl in {"#shorts", "#reels", "#shortschannel"}:
            continue
        if tl in _LEFTOVER_NICHE_TAGS:
            if not any(kw in script_l for kw in _LEFTOVER_NICHE_TAGS[tl]):
                continue
        if tl not in seen:
            seen.add(tl)
            kept.append(t)

    fallbacks = (
        ["#survival", "#storytime", "#animation", "#thriller"]
        if is_main_16_9
        else ["#shorts", "#storytime", "#animation", "#suspense"]
    )
    for fb in fallbacks:
        if len(kept) >= min_tags:
            break
        if fb not in seen:
            seen.add(fb)
            kept.append(fb)
    return kept[:max_tags]


def validate_publish_pack(
    pack_data: Dict[str, Any],
    story_data: Optional[Dict[str, Any]] = None,
    channel: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate publish pack against Upgrade #10 leak, title, chapter, and tag rules."""
    story_data = story_data or {}
    ch_l = str(channel or pack_data.get("channel") or story_data.get("channel") or "").strip().lower()
    ar = str(story_data.get("aspect_ratio") or ("16:9" if "youtube_longform" in pack_data else "9:16"))
    is_longform = "youtube_longform" in pack_data or (
        ar == "16:9" and ch_l not in ("shorts", "shorts_9_16")
    )
    is_compilation = bool(story_data.get("is_compilation") or pack_data.get("is_compilation"))

    script_chunks = [str(story_data.get("story_title") or ""), str(story_data.get("summary") or "")]
    for sc in story_data.get("scenes") or story_data.get("beats") or []:
        script_chunks.append(str(sc.get("subtitle_text") or sc.get("narration") or ""))
    script_text = " ".join(script_chunks).lower()

    issues: List[str] = []
    block = pack_data.get("youtube_longform" if is_longform else "youtube_shorts") or {}
    titles = block.get("titles") or []
    max_len = 65 if is_longform else 55

    if len(titles) < 5:
        issues.append(f"Expected 5 title options, found {len(titles)}.")
    for t in titles:
        if len(t) > max_len:
            issues.append(f"Title exceeds {max_len} chars ({len(t)}): '{t}'")
        if _EMOJI_PATTERN.search(t):
            issues.append(f"Emoji detected in title: '{t}'")
        if re.match(r"^(?:ep|episode)\.?\s*\d+\b", t.strip(), re.IGNORECASE) and not is_compilation:
            issues.append(f"Bare leading 'Ep X' on standalone title: '{t}'")
    if is_compilation and titles and not any("full movie" in t.lower() for t in titles):
        issues.append("Compilation title options must include '(Full Movie)'.")

    desc = str(block.get("description") or "")
    desc_l = desc.lower()
    if any(p in desc_l for p in _GENERIC_DESCRIPTION_PHRASES) or len(desc.strip()) < 30:
        issues.append("Description is generic/placeholder or too short.")
    if is_longform and "0:00" not in desc:
        issues.append("Long-form description missing '0:00' chapter marker.")

    tags = block.get("hashtags") or []
    for raw_t in tags:
        tl = str(raw_t).lower()
        if not tl.startswith("#"):
            tl = "#" + tl
        if tl in BANNED_AI_HASHTAGS:
            issues.append(f"Banned/leak hashtag detected: {raw_t}")
        if is_longform and tl in {"#shorts", "#reels", "#shortschannel"}:
            issues.append(f"Cross-channel/shorts hashtag forbidden on 16:9 main: {raw_t}")
        if tl in _LEFTOVER_NICHE_TAGS and not any(kw in script_text for kw in _LEFTOVER_NICHE_TAGS[tl]):
            issues.append(f"Unrelated leftover niche hashtag detected: {raw_t}")
    if not (3 <= len(tags) <= 5):
        issues.append(f"Hashtag count {len(tags)} outside required 3-5 range.")

    # Also check raw description text for leaked tool/AI hashtags
    for leak in re.findall(r"(?<!\w)#[A-Za-z0-9_]+", desc):
        ll = leak.lower()
        if ll in BANNED_AI_HASHTAGS:
            issues.append(f"Banned/leak hashtag inside description: {leak}")
        if is_longform and ll in {"#shorts", "#shortschannel"}:
            issues.append(f"Forbidden hashtag inside 16:9 description: {leak}")
        if ll in _LEFTOVER_NICHE_TAGS and not any(kw in script_text for kw in _LEFTOVER_NICHE_TAGS[ll]):
            issues.append(f"Unrelated leftover niche hashtag inside description: {leak}")

    return {"valid": len(issues) == 0, "issues": issues}


def sanitize_seo_tags_csv(tags_csv: str, max_chars: int = 390) -> str:
    """Clean comma-separated SEO tags and strip banned AI spam terms."""
    parts = [p.strip() for p in (tags_csv or "").split(",") if p.strip()]
    kept: List[str] = []
    seen = set()
    for p in parts:
        norm = p.lower().lstrip("#").strip()
        if norm in BANNED_AI_TAG_TERMS or f"#{norm}" in BANNED_AI_HASHTAGS:
            continue
        if norm not in seen:
            seen.add(norm)
            kept.append(p)
    joined = ", ".join(kept)
    if len(joined) > max_chars:
        joined = joined[:max_chars].rsplit(",", 1)[0].strip()
    return joined

_SMALL_TITLE_WORDS = {"a", "an", "and", "as", "at", "but", "by", "for", "from", "in", "into", "of", "on", "or", "the", "to", "with"}


def strip_emojis(text: str) -> str:
    """Remove all emoji/symbol characters and collapse extra whitespace."""
    cleaned = _EMOJI_PATTERN.sub("", text or "")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def format_timestamp(seconds: float) -> str:
    """Format seconds into YouTube chapter timestamp M:SS (or H:MM:SS if >= 1 hour)."""
    total_sec = max(0, int(round(seconds)))
    hours = total_sec // 3600
    minutes = (total_sec % 3600) // 60
    secs = total_sec % 60
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def format_hms(seconds: float) -> str:
    """Format seconds into strict HH:MM:SS for FFmpeg slicing and Reels timestamps."""
    total_sec = max(0, int(round(seconds)))
    hours = total_sec // 3600
    minutes = (total_sec % 3600) // 60
    secs = total_sec % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def sanitize_reel_title(part_num: int, hook_phrase: str, max_chars: int = 54) -> str:
    """Format 'Part [N] — [3-6 Word Cliffhanger Hook]' in Title Case, zero emojis, <55 chars."""
    prefix = f"Part {part_num} — "
    cleaned = strip_emojis(hook_phrase or "").strip(" .,:;!?-\"'")
    words = [w for w in cleaned.split() if w]
    if len(words) > 6:
        words = words[:6]
    elif len(words) < 3:
        words = (words + ["Nobody", "Expected", "This"])[:4]
    hook_tc = clean_title_case(" ".join(words))
    full = f"{prefix}{hook_tc}"
    if len(full) <= max_chars:
        return full
    kept: List[str] = []
    for w in hook_tc.split():
        candidate = prefix + " ".join(kept + [w])
        if len(candidate) <= max_chars:
            kept.append(w)
        else:
            break
    if len(kept) < 2:
        return full[:max_chars].rstrip(" ,:-")
    return prefix + " ".join(kept).rstrip(" ,:-")


def clean_title_case(text: str) -> str:
    """Convert text to clean YouTube Title Case while preserving intentional 'YOU' emphasis."""
    words = strip_emojis(text).split()
    if not words:
        return ""
    out: List[str] = []
    last_idx = len(words) - 1
    for idx, w in enumerate(words):
        stripped = w.strip("()[]{}:;,.!?")
        if stripped.upper() == "YOU":
            out.append(w.upper())
        elif idx not in (0, last_idx) and stripped.lower() in _SMALL_TITLE_WORDS and not w.startswith("("):
            out.append(w.lower())
        else:
            # Preserve parenthetical like (Animated)
            if w.startswith("(") and len(w) > 1:
                out.append("(" + w[1:].capitalize())
            else:
                out.append(w[0].upper() + w[1:] if len(w) > 1 else w.upper())
    return " ".join(out)


def sanitize_longform_title(title: str, is_subsequent_part: bool = False, max_chars: int = 64) -> str:
    """Enforce zero emojis, Title Case, no Part 1/Ep 1/01 on standalone videos, and <65 chars."""
    t = strip_emojis(title)
    if not is_subsequent_part:
        t = re.sub(r"\s*[-:|]?\s*\b(?:part|pt|episode|ep)\.?\s*0?1\b", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s*[\(\[]\s*(?:part|pt|ep\.?|episode)?\s*0?1\s*[\)\]]", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s+(?:01|#1)\s*$", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s{2,}", " ", t).strip(" -:|")
    t = clean_title_case(t)

    if len(t) > max_chars:
        # Drop trailing (Animated) first if that brings it cleanly under limit
        no_paren = re.sub(r"\s*\(Animated\)\s*$", "", t, flags=re.IGNORECASE).strip()
        if len(no_paren) <= max_chars:
            t = no_paren
        else:
            words = t.split()
            kept: List[str] = []
            for w in words:
                candidate = " ".join(kept + [w])
                if len(candidate) <= max_chars:
                    kept.append(w)
                else:
                    break
            t = " ".join(kept).rstrip(" ,:-")
    return t


def compute_youtube_chapters(story_data: Dict[str, Any], tone: Optional[str] = None) -> List[Dict[str, Any]]:
    """Compute monotonic YouTube chapters starting at 0:00 from story_script.json boundaries."""
    is_feelgood = (tone or story_data.get("tone") or "standard").strip().lower() == "feelgood"
    explicit_chapters = story_data.get("chapters")
    if isinstance(explicit_chapters, list) and explicit_chapters:
        parsed: List[Dict[str, Any]] = []
        last_sec = -1
        for idx, ch in enumerate(explicit_chapters):
            raw_t = ch.get("start_time", ch.get("time_s", ch.get("seconds", 0)))
            if isinstance(raw_t, str) and ":" in raw_t:
                parts = [int(p) for p in raw_t.split(":")]
                sec = parts[0] * 60 + parts[1] if len(parts) == 2 else parts[0] * 3600 + parts[1] * 60 + parts[2]
            else:
                sec = int(round(float(raw_t or 0)))
            if idx == 0:
                sec = 0
            elif sec <= last_sec:
                sec = last_sec + 15
            last_sec = sec
            label = strip_emojis(str(ch.get("title") or ch.get("label") or f"Chapter {idx + 1}"))[:55]
            parsed.append({"seconds": sec, "timestamp": format_timestamp(sec), "title": label})
        return parsed

    items = story_data.get("scenes") or story_data.get("beats") or []
    if not items:
        title = strip_emojis(story_data.get("story_title") or story_data.get("title") or "The Opening")
        return [{"seconds": 0, "timestamp": "0:00", "title": title[:50]}]

    # Build real timeline from start_time, duration, or WPM narration estimate
    timeline: List[Tuple[float, Dict[str, Any]]] = []
    elapsed = 0.0
    for item in items:
        if item.get("start_time") is not None:
            start_s = float(item["start_time"])
        else:
            start_s = elapsed
        dur = item.get("duration") or item.get("duration_s")
        if dur is not None and float(dur) > 0:
            dur_s = float(dur)
        else:
            text = (item.get("narration") or item.get("spoken_text") or "").strip()
            words = len(text.split())
            dur_s = max(4.0, (words / 2.35) if words > 0 else 5.0)
        timeline.append((start_s, item))
        elapsed = max(elapsed, start_s) + dur_s

    # Detect explicit chapter / act / day boundaries
    chapters: List[Dict[str, Any]] = []
    last_marker: Optional[str] = None
    last_sec = -1

    for idx, (start_s, item) in enumerate(timeline):
        sec = 0 if idx == 0 else int(round(start_s))
        marker = (
            item.get("chapter")
            or item.get("chapter_title")
            or item.get("act")
            or item.get("day")
            or item.get("section")
        )
        raw_title = (item.get("title") or "").strip()
        narration = (item.get("narration") or item.get("spoken_text") or "").strip()

        # Check day marker in title or narration if no explicit marker key
        day_match = re.match(r"^(Day\s+\d+(?:\s*[-—:]\s*[^.!?]+)?)", raw_title or narration, re.IGNORECASE)
        if not marker and day_match and idx > 0:
            marker = day_match.group(1)

        if idx == 0:
            default_first = "An Ordinary Morning" if is_feelgood else "The Emergency Alert"
            first_label = strip_emojis(str(marker or raw_title or default_first))
            chapters.append({"seconds": 0, "timestamp": "0:00", "title": first_label[:55]})
            last_marker = str(marker) if marker else first_label
            last_sec = 0
            continue

        if marker and str(marker) != last_marker and sec > last_sec:
            label = strip_emojis(str(marker))
            if raw_title and raw_title.lower() not in label.lower() and len(label) < 25:
                label = f"{label} — {strip_emojis(raw_title)}"
            chapters.append({"seconds": sec, "timestamp": format_timestamp(sec), "title": label[:55]})
            last_marker = str(marker)
            last_sec = sec

    # If fewer than 3 chapters were detected, synthesize clean evenly spaced narrative chapters
    if len(chapters) < 3 and len(timeline) >= 3:
        chapters = []
        if is_feelgood:
            target_count = min(8, max(5, len(timeline) // 24))
        elif elapsed >= 600.0 or len(timeline) >= 60:
            target_count = min(14, max(8, len(timeline) // 24))
        else:
            target_count = min(6, max(3, len(timeline) // max(1, len(timeline) // 5)))
        step = max(1, len(timeline) // target_count)
        last_sec = -1
        for pos in range(0, len(timeline), step):
            if len(chapters) >= target_count:
                break
            start_s, item = timeline[pos]
            sec = 0 if pos == 0 else int(round(start_s))
            if pos > 0 and sec <= last_sec:
                continue
            raw_label = item.get("chapter_title") or item.get("title") or item.get("act")
            if not raw_label:
                narr = (item.get("narration") or item.get("spoken_text") or "").strip()
                first_words = " ".join(narr.split()[:6]).rstrip(".,!?:;")
                raw_label = first_words or f"Turning Point {len(chapters) + 1}"
            label = clean_title_case(strip_banned_ai_hashtags(strip_emojis(str(raw_label))))[:55]
            chapters.append({"seconds": sec, "timestamp": format_timestamp(sec), "title": label})
            last_sec = sec

    return chapters


@dataclass
class PublishingMetadata:
    youtube_title: str
    description: str
    hashtags: List[str]
    social_caption: str
    recommended_thumbnail_path: Optional[Path] = None
    character_focus: str = "The Wanderer"

    def format_summary(self) -> str:
        tag_str = " ".join(self.hashtags)
        lines = [
            "=== YOUTUBE / SOCIAL PUBLISHING METADATA ===",
            f"Title: {self.youtube_title}",
            "",
            "Description:",
            self.description,
            "",
            f"Hashtags: {tag_str}",
            "",
            f"Social Caption: {self.social_caption}",
        ]
        if self.recommended_thumbnail_path:
            lines.append(f"Recommended Thumbnail Frame: {self.recommended_thumbnail_path.name}")
        return "\n".join(lines)


class MetadataGenerator:
    """Produces optimized YouTube Shorts & TikTok metadata and extracts thumbnail frames."""

    def generate_metadata(
        self,
        story_title: str,
        story_summary: str,
        scenes: List[Dict[str, Any]],
        hook_text: str = "",
        video_path: Optional[Path] = None,
        output_dir: Optional[Path] = None,
        thumbnail_path: Optional[Path] = None,
        extract_frame: bool = False,
    ) -> PublishingMetadata:
        # 1. Clean Title: High intrigue, under 60 chars for mobile shorts
        clean_title = story_title.strip()
        if not clean_title.endswith("?"):
            yt_title = f"{clean_title} | Psychological Thriller"
        else:
            yt_title = clean_title

        # 2. Description: 2-line hook + story premise + credit + channel tags
        desc_lines = [
            f"'{hook_text or scenes[0].get('narration', '')}'",
            "",
            f"{story_summary}",
            "",
            "Starring The Wanderer.",
            "Created with StoryForge — dark comic animated suspense.",
            "",
            "#Shorts #Suspense #Mystery #Horror #AnimatedShorts #TheWanderer #StoryForge",
        ]
        description = "\n".join(desc_lines)

        # 3. Targeted Hashtags
        hashtags = [
            "#Shorts",
            "#Suspense",
            "#Mystery",
            "#Thriller",
            "#HorrorShorts",
            "#AnimatedShorts",
            "#TheWanderer",
            "#CreepyStories",
        ]

        # 4. Social Caption (Punchy 1-liner for TikTok / IG Reels)
        social_caption = f"Whatever you do, do NOT look behind you. ⚠️ {clean_title} #shorts #mystery #suspense"

        # 5. Dedicated AI Thumbnail resolution
        # Preference: Explicit thumbnail_path > Existing Flow AI thumbnail in output_dir > extract_frame (if allowed)
        thumb_path = None
        if thumbnail_path and Path(thumbnail_path).is_file():
            thumb_path = Path(thumbnail_path)
        elif output_dir:
            existing_ai_thumb = Path(output_dir) / "thumbnail.png"
            existing_ai_jpg = Path(output_dir) / "thumbnail_recommended.jpg"
            if existing_ai_thumb.is_file():
                thumb_path = existing_ai_thumb
            elif existing_ai_jpg.is_file():
                thumb_path = existing_ai_jpg

        # Fallback to frame extraction ONLY if explicitly requested and no AI thumbnail exists
        if thumb_path is None and extract_frame and video_path and Path(video_path).is_file() and output_dir:
            thumb_path = self.extract_best_thumbnail_frame(Path(video_path), Path(output_dir))

        return PublishingMetadata(
            youtube_title=yt_title[:100],
            description=description,
            hashtags=hashtags,
            social_caption=social_caption,
            recommended_thumbnail_path=thumb_path,
        )

    def extract_best_thumbnail_frame(self, video_path: Path, output_dir: Path) -> Optional[Path]:
        """Extract optimal high-contrast representative frame using FFmpeg thumbnail filter."""
        output_dir.mkdir(parents=True, exist_ok=True)
        thumb_out = output_dir / "thumbnail_recommended.jpg"

        # Use FFmpeg thumbnail filter to select the most visually representative frame
        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-vf", "thumbnail=30",
            "-frames:v", "1",
            str(thumb_out)
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            if res.returncode == 0 and thumb_out.is_file() and thumb_out.stat().st_size > 10000:
                return thumb_out
        except Exception:
            pass

        # Fallback: grab frame at 2.0s mark
        fallback_cmd = [
            "ffmpeg", "-y",
            "-ss", "00:00:02.000",
            "-i", str(video_path),
            "-vframes", "1",
            "-q:v", "2",
            str(thumb_out)
        ]
        try:
            res = subprocess.run(fallback_cmd, capture_output=True, text=True, timeout=10)
            if res.returncode == 0 and thumb_out.is_file():
                return thumb_out
        except Exception:
            pass

        return None

    def _extract_survival_value(self, story_data: Dict[str, Any]) -> str:
        """Summarize real survival facts and tactics covered in the story for YouTube search/browse."""
        explicit = story_data.get("survival_value") or story_data.get("survival_facts")
        if isinstance(explicit, list) and explicit:
            joined = "; ".join(strip_emojis(str(x)) for x in explicit[:4] if str(x).strip())
            return f"Covers practical survival tactics including {joined}."
        if isinstance(explicit, str) and explicit.strip():
            return strip_emojis(explicit)

        scenes = story_data.get("scenes") or story_data.get("beats") or []
        corpus = " ".join([
            str(story_data.get("summary") or story_data.get("story_summary") or ""),
            " ".join(str(s.get("narration") or s.get("spoken_text") or "") for s in scenes),
        ]).lower()

        tactics: List[str] = []
        topic_map = [
            (["water", "ration", "filter", "rain", "bottle"], "emergency water storage and rationing"),
            (["power", "battery", "blackout", "grid", "generator", "flashlight"], "blackout power and battery management"),
            (["barricade", "door", "lock", "seal", "window", "hatch"], "shelter fortification and barricading"),
            (["radio", "signal", "flare", "sos", "frequency", "broadcast"], "emergency signaling and shortwave communication"),
            (["air", "vent", "oxygen", "co2", "smoke", "duct"], "air filtration and ventilation awareness"),
            (["food", "calorie", "canned", "supply", "supplies"], "long-term food rationing"),
            (["cold", "heat", "hypothermia", "blanket", "fire", "freeze"], "thermal insulation and cold-weather survival"),
        ]
        for keywords, label in topic_map:
            if any(k in corpus for k in keywords):
                tactics.append(label)

        if not tactics:
            tactics = [
                "emergency water storage",
                "blackout power conservation",
                "shelter barricading",
                "crisis signaling",
            ]

        chosen = tactics[:4]
        if len(chosen) == 1:
            tactic_str = chosen[0]
        else:
            tactic_str = ", ".join(chosen[:-1]) + f", and {chosen[-1]}"
        return (
            f"Built around real-world survival fundamentals including {tactic_str}. "
            f"Every supply decision shows what actually extends survival odds when infrastructure fails."
        )

    def _select_longform_hashtags(
        self, story_data: Dict[str, Any], channel: str = "main", tone: Optional[str] = None
    ) -> List[str]:
        """Select 3-5 clean long-form hashtags, hard-banning AI/spam tags."""
        raw_tags = story_data.get("hashtags") or []
        clean_tags: List[str] = []
        for tag in raw_tags:
            t = strip_emojis(str(tag)).strip().lower()
            if not t:
                continue
            if not t.startswith("#"):
                t = f"#{t}"
            t = re.sub(r"[^#a-z0-9_]", "", t)
            if t in BANNED_AI_HASHTAGS or t == "#" or len(t) < 3:
                continue
            if t not in clean_tags:
                clean_tags.append(t)

        ch = (channel or "main").strip().lower()
        eff_tone = (tone or story_data.get("tone") or "standard").strip().lower()
        if eff_tone == "feelgood" and ch in ("main",):
            defaults = ["#mainchannel", "#feelgoodstory", "#wholesomestory", "#stickmananimation", "#storytime"]
            if "#mainchannel" not in clean_tags:
                clean_tags = (["#mainchannel"] + clean_tags)[:5]
            for dt in defaults:
                if len(clean_tags) >= 5:
                    break
                if dt not in clean_tags and dt not in BANNED_AI_HASHTAGS:
                    clean_tags.append(dt)
            return clean_tags[:5]

        if ch == "feelgood_15m":
            defaults = ["#storytime", "#heartwarming", "#uplifting", "#animation", "#feelgood"]
            for dt in defaults:
                if len(clean_tags) >= 5:
                    break
                if dt not in clean_tags and dt not in BANNED_AI_HASHTAGS:
                    clean_tags.append(dt)
            return clean_tags[:5]

        if ch in ("longform_30m", "main"):
            channel_tag = "#mainchannel"
            defaults = ["#mainchannel", "#survivalstory", "#stickmananimation", "#storytime"]
            if channel_tag not in clean_tags:
                if len(clean_tags) >= 5:
                    clean_tags = clean_tags[:4] + [channel_tag]
                else:
                    clean_tags.append(channel_tag)
        else:
            channel_tag = "#mainchannel" if ch == "main" else "#shortschannel"
            defaults = ["#survival", "#animation", "#survivalstory", channel_tag]
            if channel_tag not in clean_tags:
                if len(clean_tags) >= 5:
                    clean_tags = clean_tags[:4] + [channel_tag]
                else:
                    clean_tags.append(channel_tag)

        corpus = f"{story_data.get('story_title', '')} {story_data.get('title', '')} {story_data.get('genre', '')} {story_data.get('summary', '')}".lower()
        if "zombie" in corpus or "outbreak" in corpus:
            defaults.insert(2, "#zombieapocalypse")
        elif "bunker" in corpus:
            defaults.insert(2, "#bunkersurvival")
        elif "oil rig" in corpus or "ocean" in corpus:
            defaults.insert(2, "#ocean")

        for dt in defaults:
            if len(clean_tags) >= 5:
                break
            if dt not in clean_tags and dt not in BANNED_AI_HASHTAGS:
                clean_tags.append(dt)

        return clean_tags[:5]

    def _select_shorts_hashtags(self, story_data: Dict[str, Any], channel: str = "shorts") -> List[str]:
        """Select 3-5 clean Feel-Good Shorts/Reels hashtags including #shortschannel, hard-banning AI/spam tags."""
        raw_tags = story_data.get("hashtags") or []
        clean_tags: List[str] = []
        for tag in raw_tags:
            t = strip_emojis(str(tag)).strip().lower()
            if not t:
                continue
            if not t.startswith("#"):
                t = f"#{t}"
            t = re.sub(r"[^#a-z0-9_]", "", t)
            if t in BANNED_AI_HASHTAGS or t == "#" or len(t) < 3:
                continue
            if t not in clean_tags:
                clean_tags.append(t)

        ch = (channel or "shorts").strip().lower()
        is_shorts = ch in ("shorts",)
        defaults = (
            ["#shortschannel", "#feelgoodstory", "#wholesome", "#stickmananimation", "#kindness"]
            if is_shorts
            else ["#feelgoodstory", "#wholesome", "#stickmananimation", "#kindness", "#shorts"]
        )

        if is_shorts and "#shortschannel" not in clean_tags:
            clean_tags = (["#shortschannel"] + clean_tags)[:5]

        for dt in defaults:
            if len(clean_tags) >= 5:
                break
            if dt not in clean_tags and dt not in BANNED_AI_HASHTAGS:
                clean_tags.append(dt)

        return clean_tags[:5]

    def _build_feelgood_shorts_titles(
        self,
        title: str,
        story_data: Dict[str, Any],
        is_subsequent_part: bool = False,
        part_num: int = 1,
    ) -> List[str]:
        """Generate 5 uplifting, curiosity-driven Shorts titles (<55 chars, Title Case, zero emojis)."""
        clean_base = strip_banned_ai_hashtags(strip_emojis(title)).strip()
        if not is_subsequent_part:
            clean_base = re.sub(r"\s*[-:|]?\s*\b(?:part|pt|episode|ep)\.?\s*0?1\b", "", clean_base, flags=re.IGNORECASE).strip()

        if is_subsequent_part:
            raw_candidates = [
                f"{clean_base} (Part {part_num})",
                f"The Kindness Inside {clean_base} Part {part_num}",
                f"What Happened Next With {clean_base} Part {part_num}",
                f"The Quiet Gift Behind {clean_base} Part {part_num}",
                f"How {clean_base} Changed Everything Part {part_num}",
            ]
        else:
            raw_candidates = [
                f"The Quiet Kindness Behind {clean_base}",
                f"One Small Gesture Changed {clean_base}",
                f"What Nobody Saw About {clean_base}",
                f"The Unexpected Gift Inside {clean_base}",
                f"Why {clean_base} Meant Everything Today",
            ]

        fallbacks = [
            "A Small Kindness That Changed Everything",
            "The Quiet Moment Everyone Needed Today",
            "What One Simple Gesture Meant to Them",
            "The Unexpected Warmth Behind This Moment",
            "Why Showing Up Always Matters Most",
        ]

        out: List[str] = []
        for idx, cand in enumerate(raw_candidates):
            sanitized = sanitize_longform_title(cand, is_subsequent_part=is_subsequent_part, max_chars=54)
            if len(sanitized) < 12 or sanitized in out:
                sanitized = sanitize_longform_title(fallbacks[idx], is_subsequent_part=is_subsequent_part, max_chars=54)
            if sanitized and sanitized not in out:
                out.append(sanitized)

        for fb in fallbacks:
            if len(out) >= 5:
                break
            sanitized = sanitize_longform_title(fb, is_subsequent_part=is_subsequent_part, max_chars=54)
            if sanitized not in out:
                out.append(sanitized)

        return out[:5]

    def _build_feelgood_shorts_description(
        self,
        clean_title: str,
        hook: str,
        twist: str,
        story_data: Dict[str, Any],
        hashtags: List[str],
    ) -> Tuple[str, str]:
        """Build 1-2 plain-English emotional sentences + 1 warm question + 3-5 clean hashtags."""
        summary = strip_banned_ai_hashtags(strip_emojis(story_data.get("summary") or "")).strip()
        hook_clean = strip_banned_ai_hashtags(strip_emojis(hook or "")).strip()
        twist_clean = strip_banned_ai_hashtags(strip_emojis(twist or "")).strip()

        # Remove any "Subscribe for more" filler if present in input text
        filler_re = re.compile(r"\bsubscribe\s+for\s+more[^.!?]*[.!?]?", re.IGNORECASE)
        summary = filler_re.sub("", summary).strip()
        hook_clean = filler_re.sub("", hook_clean).strip()
        twist_clean = filler_re.sub("", twist_clean).strip()

        line1 = hook_clean or summary or f"An ordinary moment around {clean_title} turned into something unforgettable."
        line1 = line1.rstrip(".!?") + "."
        if len(line1) > 130:
            line1 = line1[:127].rsplit(" ", 1)[0].rstrip(" ,;:-") + "."

        if twist_clean and twist_clean.lower() != hook_clean.lower():
            line2 = twist_clean.rstrip(".!?") + "."
            if len(line2) > 130:
                line2 = line2[:127].rsplit(" ", 1)[0].rstrip(" ,;:-") + "."
        else:
            line2 = "Sometimes a single quiet act of kindness stays with someone for life."

        custom_q = strip_banned_ai_hashtags(strip_emojis(story_data.get("engagement_question") or "")).strip()
        if custom_q:
            question = custom_q if custom_q.endswith("?") else f"{custom_q}?"
        else:
            question = "Who is someone who showed up for you when you needed it most?"

        tags_str = " ".join(hashtags[:5])
        desc = f"{line1}\n{line2}\n{question}\n{tags_str}".strip()
        return desc, question

    def _build_feelgood_titles(
        self,
        title: str,
        story_data: Dict[str, Any],
        is_subsequent_part: bool = False,
        part_num: int = 1,
    ) -> List[str]:
        """Generate 5 warm, emotionally resonant, curiosity-driven titles (<65 chars, zero emojis)."""
        clean_base = strip_emojis(title)
        if not is_subsequent_part:
            clean_base = re.sub(r"\s*[-:|]?\s*\b(?:part|pt|episode|ep)\.?\s*0?1\b", "", clean_base, flags=re.IGNORECASE).strip()

        if is_subsequent_part:
            raw_candidates = [
                f"{clean_base} (Part {part_num})",
                f"The Promise Behind {clean_base} — Part {part_num}",
                f"What Happened Next in {clean_base} (Part {part_num})",
                f"How {clean_base} Changed Their Lives (Part {part_num})",
                f"The Quiet Truth About {clean_base} (Part {part_num})",
            ]
        else:
            raw_candidates = [
                f"The Quiet Kindness in {clean_base} Nobody Expected",
                f"One Small Choice in {clean_base} Changed Everything",
                f"Why a Stranger Never Forgot {clean_base}",
                f"What Happened After {clean_base} Left Everyone Speechless",
                f"The Hidden Gift Behind {clean_base}",
            ]

        final_titles: List[str] = []
        for cand in raw_candidates:
            sanitized = sanitize_longform_title(cand, is_subsequent_part=is_subsequent_part, max_chars=64)
            if sanitized and sanitized not in final_titles:
                final_titles.append(sanitized)

        fallback_pool = [
            "A Quiet Choice on a Rainy Train Changed Two Lives",
            "The Extra Coffee That Saved a Stranger's Week",
            "What One Honest Note in a Lunchbox Meant Years Later",
            "Why the Night Shift Janitor Never Missed a Friday",
            "The Unopened Letter That Brought Everyone Home",
        ]
        for fb in fallback_pool:
            if len(final_titles) >= 5:
                break
            sanitized = sanitize_longform_title(fb, is_subsequent_part=is_subsequent_part, max_chars=64)
            if sanitized and sanitized not in final_titles:
                final_titles.append(sanitized)
        return final_titles[:5]

    def _extract_feelgood_payoff(self, story_data: Dict[str, Any]) -> str:
        """Build clean human description focused on emotional payoff and story hooks."""
        explicit = story_data.get("emotional_payoff") or story_data.get("story_value")
        if isinstance(explicit, str) and explicit.strip():
            return strip_emojis(explicit)
        summary = strip_emojis(str(story_data.get("summary") or story_data.get("story_summary") or "")).strip()
        if summary:
            return (
                f"{summary.rstrip('.!?')}. "
                "Follow every clue to the final emotional payoff that ties the whole story together."
            )
        return (
            "A quiet discovery sets off a chain of choices with an unforgettable emotional payoff. "
            "Every small detail early in the story matters by the final scene."
        )

    def _build_longform_titles(
        self,
        title: str,
        story_data: Dict[str, Any],
        is_subsequent_part: bool = False,
        part_num: int = 1,
    ) -> List[str]:
        """Generate 5 high-CTR long-form titles (<65 chars, Title Case, zero emojis, no Part 1/Ep 1)."""
        clean_base = strip_emojis(title)
        if not is_subsequent_part:
            clean_base = re.sub(r"\s*[-:|]?\s*\b(?:part|pt|episode|ep)\.?\s*0?1\b", "", clean_base, flags=re.IGNORECASE).strip()
        summary = strip_emojis(str(story_data.get("summary") or story_data.get("story_summary") or ""))
        corpus = f"{clean_base} {summary}".strip()

        time_match = re.search(r"\b(\d+\s+(?:days?|hours?|nights?|weeks?|minutes?))\b", corpus, re.IGNORECASE)
        time_span = time_match.group(1).title() if time_match else "7 Days"

        place = "an Abandoned Bunker"
        place_short = "the Bunker"
        lower_c = corpus.lower()
        if "oil rig" in lower_c:
            place = "an Abandoned Oil Rig"
            place_short = "the Oil Rig"
        elif "train" in lower_c or "cargo car" in lower_c:
            place = "a Runaway Train"
            place_short = "the Train"
        elif "supermarket" in lower_c or "grocery" in lower_c:
            place = "a Locked Supermarket"
            place_short = "the Supermarket"
        elif "bunker" in lower_c:
            place = "an Underground Bunker"
            place_short = "the Bunker"
        elif "floor" in lower_c:
            place = "the 30th Floor"
            place_short = "the Tower"
        elif "submarine" in lower_c:
            place = "a Sunken Submarine"
            place_short = "the Submarine"
        elif "island" in lower_c:
            place = "a Deserted Island"
            place_short = "the Island"
        elif "cabin" in lower_c:
            place = "a Snowbound Cabin"
            place_short = "the Cabin"

        threat = "Total Blackout"
        if "zombie" in lower_c or "outbreak" in lower_c or "infected" in lower_c:
            threat = "Zombie Outbreak"
        elif "train" in lower_c and ("never stops" in lower_c or "stop" in lower_c):
            threat = "The Train Never Stops"
        elif "oxygen" in lower_c:
            threat = "Oxygen Failure"
        elif "storm" in lower_c or "hurricane" in lower_c:
            threat = "Category 5 Storm"
        elif "flood" in lower_c:
            threat = "Rising Flood"
        elif "winter" in lower_c or "freeze" in lower_c:
            threat = "Endless Freeze"

        if is_subsequent_part:
            raw_candidates = [
                f"{clean_base} (Part {part_num})",
                f"{time_span} Trapped in {place_short} — Part {part_num}",
                f"{threat} Hits {place_short} and YOU Are Next (Part {part_num})",
                f"What Happens Inside {place_short} in Part {part_num}",
                f"Only YOU Can Survive {place_short} (Part {part_num})",
            ]
        else:
            raw_candidates = [
                f"{threat} Starts in {time_span} and Only YOU Know (Animated)",
                f"{time_span} Trapped on {place}" if "oil rig" in lower_c or "island" in lower_c else f"{time_span} Trapped Inside {place}",
                f"You Have {time_span} Before {threat} Hits {place_short}",
                f"How to Survive {time_span} When {threat} Hits (Animated)",
                f"{clean_base} and Nobody Believes YOU",
            ]

        final_titles: List[str] = []
        for cand in raw_candidates:
            sanitized = sanitize_longform_title(cand, is_subsequent_part=is_subsequent_part, max_chars=64)
            if sanitized and sanitized not in final_titles:
                final_titles.append(sanitized)

        fallback_pool = [
            f"You Have {time_span} to Escape {place_short}",
            f"Why Nobody Survived {time_span} Inside {place_short}",
            f"{threat} Locked {place_short} From the Outside",
            f"{time_span} Alone When the Grid Dies (Animated)",
            f"One Mistake Ends {time_span} Inside {place_short}",
        ]
        for fb in fallback_pool:
            if len(final_titles) >= 5:
                break
            sanitized = sanitize_longform_title(fb, is_subsequent_part=is_subsequent_part, max_chars=64)
            if sanitized and sanitized not in final_titles:
                final_titles.append(sanitized)

        return final_titles[:5]

    def _try_gemini_longform_publish_pack(
        self,
        title: str,
        genre: str,
        hook: str,
        twist: str,
        story_data: Dict[str, Any],
        chapters: List[Dict[str, Any]],
        api_key: str,
        channel: str = "main",
        tone: str = "standard",
    ) -> Optional[Dict[str, Any]]:
        """Call Gemini REST API for Main long-form CTR titles & clean human copy, then validate strictly."""
        is_subsequent = int(story_data.get("part") or story_data.get("part_number") or 1) >= 2
        is_feelgood = (tone or "standard").strip().lower() == "feelgood" or (channel or "").strip().lower() == "feelgood_15m"
        if is_feelgood:
            prompt = f"""You are a YouTube packaging strategist for the animated feel-good story channel 'main'.
Create high-CTR long-form Feel-Good YouTube packaging for:
Title: {title}
Genre: {genre}
Opening Hook: {hook}
Climax/Twist Context: {twist}

Strict Rules:
- 5 High-CTR Feel-Good titles using '[Unexpected Kindness or Quiet Choice] + [Relatable Everyday Setting] + [Emotional Twist]' (warm, uplifting, curiosity-driven; avoid horror/survival clickbait framing).
- Every title MUST be strictly under 65 characters, clean Title Case, ZERO emojis, NO 'Part 1' / 'Ep 1' / '01' if standalone.
- hook_lines: 2 plain-English sentences capturing the heart and curiosity of the story. ZERO emojis. NO 'Welcome to my channel' or 'In this video'.
- survival_value: 1-2 plain-English sentences summarizing the relatable theme, setting, and human takeaway using natural search keywords.
- comment_question: 1 thoughtful, relatable question encouraging personal stories in the comments. ZERO emojis.
- hashtags: 3 to 5 clean hashtags (#mainchannel #feelgoodstory #wholesomestory #stickmananimation #storytime). NEVER use #aivideo, #ai, #aistory, #aiart, #fyp, or #viral.

Return STRICTLY JSON:
{{
  "titles": ["5 titles"],
  "hook_lines": "2-sentence plain-English emotional hook",
  "survival_value": "1-2 sentences of relatable SEO context and human takeaway",
  "comment_question": "1 thoughtful comment question",
  "hashtags": ["#mainchannel", "#feelgoodstory", "#wholesomestory", "#stickmananimation", "#storytime"]
}}
"""
        else:
            prompt = f"""You are a YouTube packaging strategist for the animated survival channel 'Main'.
Create high-CTR long-form YouTube packaging for:
Title: {title}
Genre: {genre}
Opening Hook: {hook}
Climax/Twist Context: {twist}

Strict Rules:
- 5 High-CTR titles using '[High-Stakes Threat] + [Specific Time/Place] + [Unexpected Twist or "YOU"]'
- Every title MUST be strictly under 65 characters, clean Title Case, ZERO emojis, NO 'Part 1' / 'Ep 1' / '01' if standalone.
- hook_lines: 2 plain-English sentences dropping straight into the stakes. ZERO emojis. NO 'Welcome to my channel'.
- survival_value: 1-2 plain-English sentences summarizing real survival tactics/facts in the story.
- comment_question: 1 specific story question for viewers. ZERO emojis.
- hashtags: 3 to 5 clean hashtags including #mainchannel (e.g. #survival #animation #survivalstory #mainchannel). NEVER use #aivideo, #ai, or #aistory.

Return STRICTLY JSON:
{{
  "titles": ["5 titles"],
  "hook_lines": "2-sentence plain-English hook",
  "survival_value": "1-2 sentences of survival tactics",
  "comment_question": "1 story-specific question",
  "hashtags": ["#survival", "#animation", "#survivalstory", "#mainchannel"]
}}
"""
        models = ["gemini-2.0-flash", "gemini-1.5-flash"]
        for model in models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            payload = json.dumps({
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.7, "responseMimeType": "application/json"},
            }).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=6) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                    parsed = json.loads(text)
                    raw_titles = parsed.get("titles", [])
                    clean_titles = [
                        sanitize_longform_title(str(t), is_subsequent_part=is_subsequent, max_chars=64)
                        for t in raw_titles
                    ]
                    clean_titles = [t for t in clean_titles if t][:5]
                    if len(clean_titles) < 5:
                        continue
                    hook_lines = strip_banned_ai_hashtags(strip_emojis(str(parsed.get("hook_lines") or hook))).strip()
                    hook_lines = re.sub(r"welcome to my channel[^.!?]*[.!?]?", "", hook_lines, flags=re.IGNORECASE).strip()
                    survival_val = strip_banned_ai_hashtags(
                        strip_emojis(str(parsed.get("survival_value") or (
                            self._extract_feelgood_payoff(story_data) if is_feelgood else self._extract_survival_value(story_data)
                        )))
                    ).strip()
                    question = strip_banned_ai_hashtags(
                        strip_emojis(str(parsed.get("comment_question") or "What would you have done differently? Tell me in the comments."))
                    ).strip()
                    hashtags = self._select_longform_hashtags(
                        {**story_data, "hashtags": parsed.get("hashtags", [])},
                        channel=channel,
                        tone=tone,
                    )
                    return self._assemble_longform_pack_dict(
                        title=title,
                        genre=genre,
                        titles=clean_titles,
                        hook_lines=hook_lines,
                        survival_value=survival_val,
                        chapters=chapters,
                        comment_question=question,
                        hashtags=hashtags,
                        channel=channel,
                        tone=tone,
                    )
            except Exception:
                continue
        return None

    def _assemble_longform_pack_dict(
        self,
        title: str,
        genre: str,
        titles: List[str],
        hook_lines: str,
        survival_value: str,
        chapters: List[Dict[str, Any]],
        comment_question: str,
        hashtags: List[str],
        channel: str = "main",
        tone: str = "standard",
    ) -> Dict[str, Any]:
        chapters_block = "\n".join(f"{c['timestamp']} {c['title']}" for c in chapters)
        hashtags_str = " ".join(hashtags)
        description = strip_banned_ai_hashtags(
            f"{hook_lines}\n\n"
            f"{survival_value}\n\n"
            f"Chapters:\n"
            f"{chapters_block}\n\n"
            f"{comment_question}\n\n"
            f"{hashtags_str}"
        ).strip()

        ch_norm = (channel or "main").strip().lower()
        tone_norm = (tone or "standard").strip().lower()
        if ch_norm == "feelgood_15m" or (tone_norm == "feelgood" and ch_norm in ("main",)):
            channel_brand = ch_norm if ch_norm in ("main",) else "feelgood_15m"
            packaging_mode = "feelgood_15m"
            seo_words = [
                "feel good story",
                "wholesome story",
                "heartwarming story",
                "uplifting story",
                "emotional story",
                "animated story",
                strip_emojis(title).lower(),
                "storytime",
                "stickman animation",
            ]
        elif ch_norm == "longform_30m":
            channel_brand = "longform_30m"
            packaging_mode = "longform_30m"
            seo_words = [
                "survival story",
                "animated survival",
                "survival animation",
                "longform story",
                strip_emojis(title).lower(),
                "emergency preparedness",
                "survival thriller",
                "stickman animation",
            ]
        else:
            channel_brand = "main" if ch_norm == "main" else "no escape"
            packaging_mode = "longform_ctr"
            seo_words = [
                "survival story",
                "animated survival",
                "survival animation",
                channel_brand,
                strip_emojis(title).lower(),
                "emergency preparedness",
                "survival thriller",
                "stickman animation",
            ]
        seo_tags = sanitize_seo_tags_csv(", ".join(dict.fromkeys(w for w in seo_words if w)), max_chars=390)

        return {
            "title": strip_emojis(title),
            "genre": strip_emojis(genre),
            "channel": channel,
            "tone": tone_norm,
            "packaging_mode": packaging_mode,
            "youtube_longform": {
                "titles": titles,
                "hook_lines": hook_lines,
                "survival_value": survival_value,
                "chapters": chapters,
                "chapters_text": chapters_block,
                "comment_question": comment_question,
                "hashtags": hashtags,
                "description": description,
                "tags": seo_tags,
            },
        }

    def _build_deterministic_longform_publish_pack(
        self,
        title: str,
        genre: str,
        hook: str,
        twist: str,
        story_data: Dict[str, Any],
        chapters: List[Dict[str, Any]],
        channel: str = "main",
        tone: str = "standard",
    ) -> Dict[str, Any]:
        """Build deterministic high-CTR Main long-form YouTube packaging from story_script.json."""
        part_num = int(story_data.get("part") or story_data.get("part_number") or 1)
        is_subsequent = part_num >= 2

        tone_norm = (tone or story_data.get("tone") or "standard").strip().lower()
        is_feelgood = (tone_norm == "feelgood") or ((channel or "").strip().lower() == "feelgood_15m")
        if is_feelgood:
            titles = self._build_feelgood_titles(
                title=title,
                story_data=story_data,
                is_subsequent_part=is_subsequent,
                part_num=part_num,
            )
        else:
            titles = self._build_longform_titles(
                title=title,
                story_data=story_data,
                is_subsequent_part=is_subsequent,
                part_num=part_num,
            )

        # Lines 1-2: Plain-English story hook dropping viewer straight into stakes (NO emojis, NO welcome)
        clean_hook = strip_emojis(hook or story_data.get("opening_hook") or "").strip()
        clean_summary = strip_emojis(story_data.get("summary") or story_data.get("story_summary") or "").strip()
        scenes = story_data.get("scenes") or story_data.get("beats") or []
        second_line = ""
        if len(scenes) > 1:
            second_line = strip_emojis(str(scenes[1].get("narration") or scenes[1].get("spoken_text") or "")).strip()

        if clean_hook and second_line and clean_hook != second_line:
            hook_lines = f"{clean_hook.rstrip('.!?')}. {second_line.rstrip('.!?')}."
        elif clean_hook and clean_summary and clean_hook.lower() not in clean_summary.lower():
            hook_lines = f"{clean_hook.rstrip('.!?')}. {clean_summary.rstrip('.!?')}."
        elif clean_summary:
            hook_lines = clean_summary.rstrip(".!?") + (
                ". Everything changed with one quiet discovery." if is_feelgood
                else ". One wrong supply choice means no escape."
            )
        else:
            hook_lines = (
                f"What begins as an ordinary moment in {strip_emojis(title)} uncovers a promise nobody expected."
                if is_feelgood
                else (
                    f"Everything looks normal until the emergency warning hits {strip_emojis(title)}. "
                    f"With supplies shrinking every hour, one mistake leaves no escape."
                )
            )
        hook_lines = re.sub(r"welcome to my channel[^.!?]*[.!?]?", "", hook_lines, flags=re.IGNORECASE)
        hook_lines = re.sub(r"\bin this video\b[,:\s]*", "", hook_lines, flags=re.IGNORECASE)
        hook_lines = strip_banned_ai_hashtags(strip_emojis(hook_lines)).strip()

        survival_value = self._extract_feelgood_payoff(story_data) if is_feelgood else self._extract_survival_value(story_data)

        # 1 story-specific comment question (zero emojis)
        custom_q = strip_emojis(str(story_data.get("engagement_question") or story_data.get("comment_question") or "")).strip()
        if custom_q:
            comment_question = custom_q if "?" in custom_q else f"{custom_q.rstrip('.!')}?"
        elif is_feelgood:
            comment_question = "Has a small act of kindness ever changed your day? Share your story in the comments."
        else:
            day_match = re.search(r"\b(Day\s+\d+)\b", f"{clean_hook} {clean_summary}", re.IGNORECASE)
            if day_match:
                comment_question = f"What would you have done on {day_match.group(1).title()}? Tell me in the comments."
            else:
                comment_question = "What supply would you prioritize first in this situation? Tell me in the comments."

        hashtags = self._select_longform_hashtags(story_data, channel=channel, tone=tone_norm)

        return self._assemble_longform_pack_dict(
            title=title,
            genre=genre,
            titles=titles,
            hook_lines=hook_lines,
            survival_value=survival_value,
            chapters=chapters,
            comment_question=comment_question,
            hashtags=hashtags,
            channel=channel,
            tone=tone_norm,
        )

    def _extract_reels_clips_pack(
        self,
        story_data: Dict[str, Any],
        master_mp4_name: str = "master.mp4",
        min_clips: int = 6,
        max_clips: int = 10,
        tone: str = "standard",
    ) -> List[Dict[str, Any]]:
        """Slice 45-90s Reels/Shorts segments with exact HH:MM:SS timestamps and ffmpeg commands."""
        is_feelgood = (tone or "standard").strip().lower() == "feelgood"
        items = story_data.get("scenes") or story_data.get("beats") or []
        if not items:
            return []

        timeline: List[Dict[str, Any]] = []
        elapsed = 0.0
        for idx, item in enumerate(items):
            start_s = float(item["start_time"]) if item.get("start_time") is not None else elapsed
            dur = item.get("duration") or item.get("duration_s")
            if dur is not None and float(dur) > 0:
                dur_s = float(dur)
            elif item.get("end_time") is not None and float(item["end_time"]) > start_s:
                dur_s = float(item["end_time"]) - start_s
            else:
                text = (item.get("narration") or item.get("spoken_text") or "").strip()
                words = len(text.split())
                dur_s = max(4.0, (words / 2.35) if words > 0 else 5.0)
            end_s = start_s + dur_s
            timeline.append({
                "idx": idx,
                "start_s": start_s,
                "end_s": end_s,
                "title": strip_emojis(str(item.get("title") or "")).strip(),
                "narration": strip_emojis(str(item.get("narration") or item.get("spoken_text") or "")).strip(),
            })
            elapsed = max(elapsed, end_s)

        total_dur = timeline[-1]["end_s"]
        min_required_dur = 135.0 if is_feelgood else 270.0
        if total_dur < min_required_dur:
            return []

        target_clips = min(max_clips, max(min_clips, int(round(total_dur / 180.0))))
        if is_feelgood:
            cliff_words = (
                "kindness", "smile", "thank", "promise", "remember", "note", "gift",
                "home", "warm", "tears", "hug", "friend", "together", "quietly",
                "heart", "helped", "wait", "never", "secret", "door", "lunchbox",
            )
        else:
            cliff_words = (
                "suddenly", "stopped", "alarm", "locked", "scream", "blood", "door",
                "warning", "nothing", "vanished", "never", "trapped", "dark", "trap",
                "secret", "gun", "dead", "fire", "crash", "watch", "wait", "look",
                "until", "behind", "voice", "breath", "silence", "cold",
            )

        def _cliff_score(seg: Dict[str, Any]) -> int:
            txt = seg["narration"].lower()
            score = 0
            if "?" in seg["narration"]:
                score += 4
            if "!" in seg["narration"]:
                score += 2
            for kw in cliff_words:
                if kw in txt:
                    score += 2
            return score

        clips: List[Dict[str, Any]] = []
        used_end_s = 0.0
        window_span = total_dur / target_clips

        for part_idx in range(target_clips):
            win_start = max(used_end_s, part_idx * window_span)
            # Find start scene near win_start
            start_i = 0
            for i, seg in enumerate(timeline):
                if seg["start_s"] >= win_start:
                    start_i = i
                    break
            clip_start_s = timeline[start_i]["start_s"]

            # Collect candidate end scenes between 45s and 90s from clip_start_s
            best_end_i = None
            best_score = -1
            fallback_end_i = None
            for j in range(start_i, len(timeline)):
                dur_from_start = timeline[j]["end_s"] - clip_start_s
                if dur_from_start >= 45.0:
                    if fallback_end_i is None:
                        fallback_end_i = j
                    if dur_from_start <= 90.0:
                        sc = _cliff_score(timeline[j])
                        # Slight preference for 55-80s sweet spot
                        if 55.0 <= dur_from_start <= 80.0:
                            sc += 1
                        if sc > best_score:
                            best_score = sc
                            best_end_i = j
                    else:
                        break

            end_i = best_end_i if best_end_i is not None else fallback_end_i
            if end_i is None:
                continue

            clip_end_s = timeline[end_i]["end_s"]
            dur_s = int(round(clip_end_s - clip_start_s))
            if dur_s < 40:
                continue
            used_end_s = clip_end_s

            part_num = len(clips) + 1
            start_hms = format_hms(clip_start_s)
            end_hms = format_hms(clip_end_s)

            # Build 3-6 word cliffhanger hook from ending scene or opening scene
            end_narr = timeline[end_i]["narration"]
            start_narr = timeline[start_i]["narration"]
            hook_source = end_narr or timeline[end_i]["title"] or start_narr
            last_sentence = re.split(r"(?<=[.!?])\s+", hook_source.strip())[-1]
            hook_words = re.sub(r"[^A-Za-z0-9' ]+", "", last_sentence).split()
            if len(hook_words) < 3:
                hook_words = re.sub(r"[^A-Za-z0-9' ]+", "", timeline[end_i]["title"] or start_narr).split()
            reel_title = sanitize_reel_title(part_num, " ".join(hook_words[:6]), max_chars=54)

            # Line 1: 1 punchy hook sentence matching the clip's cliffhanger
            first_sentence = re.split(r"(?<=[.!?])\s+", (start_narr or end_narr).strip())[0]
            line1 = strip_banned_ai_hashtags(strip_emojis(last_sentence if len(last_sentence.split()) >= 5 else first_sentence)).strip()
            if not line1.endswith((".", "!", "?")):
                line1 += "."

            is_last_part = (part_idx == target_clips - 1)
            if is_feelgood:
                line2 = "Full story is live now on YouTube: main"
                reel_tags = strip_banned_ai_hashtags("#mainchannel #feelgoodstory #wholesomestory #stickmananimation #reels")
                pinned_comment = "Watch the full story right now on YouTube: main"
            else:
                if is_last_part:
                    line2 = "Full 30-minute movie and ending are live now on YouTube: main"
                else:
                    line2 = f"Follow for Part {part_num + 1} — full 30-minute movie is live on YouTube: main"
                reel_tags = strip_banned_ai_hashtags("#mainchannel #survivalstory #stickmananimation #storytime #reels")
                pinned_comment = "Watch the full 30-minute movie right now on YouTube: main"
            caption = f"{line1}\n{line2}\n{reel_tags}"

            clips.append({
                "part": part_num,
                "start_hms": start_hms,
                "end_hms": end_hms,
                "duration_sec": dur_s,
                "ffmpeg_cmd": f"ffmpeg -ss {start_hms} -to {end_hms} -i {master_mp4_name} -c copy part_{part_num:02d}_16x9.mp4",
                "shorts_crop_note": (
                    f'Optional 9:16 crop for shorts: ffmpeg -ss {start_hms} -to {end_hms} '
                    f'-i {master_mp4_name} -vf "crop=ih*9/16:ih:(iw-ih*9/16)/2:0,scale=1080:1920" '
                    f'-c:a copy part_{part_num:02d}_9x16_shorts.mp4'
                ),
                "reel_title": reel_title,
                "caption": caption,
                "pinned_comment": pinned_comment,
            })

        return clips

    def _render_longform_publish_pack_md(self, title: str, genre: str, pack: Dict[str, Any]) -> str:
        """Render clean copy-pasteable Main/Main long-form YouTube publish pack Markdown."""
        yt = pack["youtube_longform"]
        ch_id = pack.get("channel", "main")
        tone_norm = (pack.get("tone") or "standard").strip().lower()
        ch_label_map = {
            "main": "Main",
            "longform_30m": "main (30-Minute Movie — 16:9)",
            "feelgood_15m": "Feel-Good 15m (16:9)",
        }
        if tone_norm == "feelgood" and ch_id in ("main",):
            ch_label = "main (Feel-Good 16:9 Long-Form)"
        else:
            ch_label = ch_label_map.get(ch_id, "main")
        titles_md = "\n".join(
            f"{idx}. `{t}` ({len(t)} chars)" for idx, t in enumerate(yt["titles"], 1)
        )
        base_md = (
            f"# StoryForge Long-Form Publish Pack: {strip_emojis(title)}\n"
            f"**Channel**: {ch_label} (`16:9` Long-Form)  \n"
            f"**Genre**: {strip_emojis(genre)}  \n"
            f"**Status**: Ready to Publish\n\n"
            f"---\n\n"
            f"## 1. High-CTR Title Options (Under 65 Characters, Zero Emojis)\n"
            f"{titles_md}\n\n"
            f"## 2. Search-Optimized YouTube Description\n"
            f"```text\n"
            f"{yt['description']}\n"
            f"```\n\n"
            f"## 3. Auto-Generated YouTube Chapters\n"
            f"```text\n"
            f"{yt['chapters_text']}\n"
            f"```\n\n"
            f"## 4. YouTube SEO Tags (Clean, No AI Tags)\n"
            f"```text\n"
            f"{yt['tags']}\n"
            f"```\n"
        )

        reels_pack = pack.get("reels_shorts_pack") or []
        if not reels_pack:
            return base_md

        section5_title = (
            "## 5. Optional 16:9 Feel-Good Clips Pack (Instagram & Facebook Reels)\n"
            if tone_norm == "feelgood"
            else "## 5. Multi-Part Reels & Shorts Pack (Sliced From 30-Minute Movie)\n"
        )
        parts_blocks: List[str] = [
            "\n---\n",
            section5_title,
            "| Part | Start | End | Duration | Reel Title / Cover Hook |",
            "| --- | --- | --- | --- | --- |",
        ]
        for clip in reels_pack:
            parts_blocks.append(
                f"| Part {clip['part']} | `{clip['start_hms']}` | `{clip['end_hms']}` | {clip['duration_sec']}s | {clip['reel_title']} |"
            )

        for clip in reels_pack:
            parts_blocks.append(
                f"\n### Part {clip['part']} — `{clip['start_hms']}` to `{clip['end_hms']}` ({clip['duration_sec']}s)\n"
                f"**Reel Title / Cover Hook** ({len(clip['reel_title'])} chars):\n"
                f"```text\n{clip['reel_title']}\n```\n"
                f"**16:9 FFmpeg Slice Command (Instagram & Facebook Reels)**:\n"
                f"```bash\n{clip['ffmpeg_cmd']}\n```\n"
                f"**Optional 9:16 `shorts` Shorts Crop**:\n"
                f"```bash\n{clip['shorts_crop_note']}\n```\n"
                f"**Instagram & Facebook Caption**:\n"
                f"```text\n{clip['caption']}\n```\n"
                f"**Pinned Comment**:\n"
                f"```text\n{clip['pinned_comment']}\n```\n"
            )

        return base_md + "\n".join(parts_blocks)

    def _try_gemini_publish_pack(
        self,
        title: str,
        genre: str,
        hook: str,
        twist: str,
        api_key: str,
        channel: str = "shorts",
    ) -> Optional[Dict[str, Any]]:
        """Call Gemini REST API to craft Feel-Good 9:16 Shorts/Reels titles and clean captions."""
        prompt = f"""You are a master copywriter for Feel-Good 9:16 YouTube Shorts and Instagram Reels (channel: Shorts).
Create publishing metadata for this heartwarming short-form story:
Title: {title}
Genre: {genre}
Opening Hook: {hook}
Payoff/Ending: {twist}

Strict Rules:
- 5 uplifting, curiosity-driven, emotionally warm titles using formula: [Heartwarming Twist or Unexpected Kindness] + [Relatable Everyday Moment].
- Strictly under 55 characters each, clean Title Case, ZERO emojis, NO Part 1 unless explicitly a series.
- Description (Lines 1-2): 1-2 plain-English sentences capturing the emotional heart of the story (zero emojis, NO "Subscribe for more" filler).
- Description (Line 3): 1 warm, relatable comment question to spark genuine viewer stories.
- Description (Line 4): 3 to 5 clean hashtags (#shortschannel #feelgoodstory #wholesome #stickmananimation #kindness).
- HARD-BAN: NEVER output #aivideo, #ai, #aistory, #aiart, #fyp, #viral, or emoji walls anywhere.
- cover_text: 0 to 2 bold words max (e.g., "QUIET KINDNESS" or "PURE HEART").

Return STRICTLY a JSON object with this exact schema:
{{
  "titles": ["5 Feel-Good titles strictly under 55 characters each"],
  "shorts_description": "1-2 plain-English emotional sentences\\nWarm comment question\\n#shortschannel #feelgoodstory #wholesome #stickmananimation #kindness",
  "seo_tags": "comma-separated clean tags under 400 characters (NO banned AI/spam tags)",
  "pinned_comments": ["warm comment question 1", "warm comment question 2"],
  "cover_text": "0-2 bold words max",
  "reels_caption": "1-2 plain-English emotional sentences\\nWarm comment question\\n3-5 clean hashtags"
}}
"""
        models = ["gemini-1.5-flash", "gemini-2.0-flash", "gemini-1.5-pro"]
        for model in models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            payload = json.dumps({
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.7, "responseMimeType": "application/json"}
            }).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=6) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                    parsed = json.loads(text)
                    titles = [
                        sanitize_longform_title(strip_banned_ai_hashtags(t), max_chars=54)
                        for t in parsed.get("titles", [])
                    ]
                    titles = [t for t in titles if t and len(t) < 55][:5]
                    if len(titles) < 5:
                        continue
                    cover = " ".join(strip_emojis(parsed.get("cover_text", "QUIET KINDNESS")).split()[:2])
                    hashtags = self._select_shorts_hashtags({"story_title": title, "genre": genre}, channel=channel)
                    reels_hashtags = [t.replace("#shorts", "#reels") for t in hashtags][:5]
                    shorts_desc = strip_banned_ai_hashtags(strip_emojis(parsed.get("shorts_description", "")))
                    reels_cap = strip_banned_ai_hashtags(strip_emojis(parsed.get("reels_caption", ""))) or shorts_desc
                    return {
                        "title": strip_emojis(title),
                        "genre": genre,
                        "youtube_shorts": {
                            "titles": titles,
                            "description": shorts_desc,
                            "tags": sanitize_seo_tags_csv(parsed.get("seo_tags", ""), max_chars=390),
                            "hashtags": hashtags,
                            "pinned_comments": [strip_emojis(c) for c in parsed.get("pinned_comments", [])[:2]],
                        },
                        "instagram_reels": {
                            "cover_text": cover,
                            "caption": reels_cap,
                            "hashtags": reels_hashtags,
                        },
                    }
            except Exception:
                continue
        return None

    def _build_deterministic_publish_pack(
        self,
        title: str,
        genre: str,
        hook: str,
        twist: str,
        story_data: Dict[str, Any],
        channel: str = "shorts",
    ) -> Dict[str, Any]:
        """Deterministically generate Feel-Good 9:16 Shorts & standalone Reels metadata."""
        clean_title = strip_banned_ai_hashtags(strip_emojis(title)).strip()
        series_info = story_data.get("series_info")
        part_num = int((series_info or {}).get("part_num") or (series_info or {}).get("episode_num") or 1)
        is_subsequent_part = bool(series_info and part_num > 1)

        validated_titles = self._build_feelgood_shorts_titles(
            clean_title,
            story_data,
            is_subsequent_part=is_subsequent_part,
            part_num=part_num,
        )

        # Clean 3-5 hashtags including #shortschannel, zero AI/spam tags
        shorts_hashtags = self._select_shorts_hashtags(story_data, channel=channel)

        # YouTube Shorts Description (Also Ready for Standalone Reels):
        # Lines 1-2: 1-2 plain-English sentences capturing emotional heart
        # Line 3: 1 warm relatable comment question
        # Line 4: 3-5 clean hashtags
        yt_desc, warm_question = self._build_feelgood_shorts_description(
            clean_title,
            hook,
            twist,
            story_data,
            shorts_hashtags,
        )

        # SEO Tags: comma-separated list under 400 characters (zero AI/spam tags)
        tags_list = [
            "shorts",
            "no escape",
            "shorts",
            "feel good story",
            "wholesome",
            "kindness",
            "stickman animation",
            "heartwarming story",
            "uplifting",
            clean_title.lower(),
        ]
        seo_tags = sanitize_seo_tags_csv(", ".join(tags_list), max_chars=390)

        # 2 Warm Pinned Comment Ideas
        comment_1 = warm_question
        comment_2 = "What small act of kindness do you still remember years later?"

        # Shorts Cover Frame / Reels Cover Text: 0-2 bold words max (top-center safe zone)
        if "gift" in clean_title.lower() or "envelope" in clean_title.lower():
            reels_cover = "QUIET GIFT"
        elif "desk" in clean_title.lower() or "jacket" in clean_title.lower():
            reels_cover = "PURE KINDNESS"
        else:
            reels_cover = "QUIET HERO"
        reels_cover = " ".join(reels_cover.split()[:2])

        reels_hashtags = [t.replace("#shorts", "#reels") for t in shorts_hashtags][:5]
        reels_caption = yt_desc

        return {
            "title": clean_title,
            "genre": genre,
            "youtube_shorts": {
                "titles": validated_titles,
                "description": yt_desc,
                "tags": seo_tags,
                "hashtags": shorts_hashtags,
                "pinned_comments": [comment_1, comment_2],
            },
            "instagram_reels": {
                "cover_text": reels_cover,
                "caption": reels_caption,
                "hashtags": reels_hashtags,
            },
        }

    def _render_publish_pack_md(self, title: str, genre: str, pack: Dict[str, Any]) -> str:
        """Render publication pack markdown formatted for instant copy-pasting."""
        yt = pack["youtube_shorts"]
        ig = pack["instagram_reels"]

        titles_md = "\n".join(
            f"{idx}. `{t}` ({len(t)} chars)" for idx, t in enumerate(yt["titles"], 1)
        )
        comments_md = "\n".join(
            f"- **Option {idx}**: {c}" for idx, c in enumerate(yt["pinned_comments"], 1)
        )

        return f"""# StoryForge Publish Pack: {title}
**Genre**: {genre}  
**Status**: Ready to Publish  

---

## 🔴 YouTube Shorts Suite (Feel-Good 9:16)

### 1. High-CTR Mobile Title Options (Strictly Under 55 Characters)
{titles_md}

### 2. Shorts Description (Emotional Heart + Warm Question + 3–5 Clean Hashtags)
```text
{yt["description"]}
```

### 3. YouTube SEO Tags (Under 400 Characters)
```text
{yt["tags"]}
```

### 4. Pinned Comment Ideas
{comments_md}

---

## 🟣 Instagram Reels Suite (Standalone Ready)

### 1. Cover Text Suggestion (0–2 Bold Words Max, Top-Center Safe Zone)
`{ig["cover_text"]}`

### 2. Reels Caption (Plain-English Hook + Warm Question + 3–5 Clean Hashtags)
```text
{ig["caption"]}
```
"""

    def generate_publish_pack(
        self,
        bundle_dir: Path,
        story_data: Dict[str, Any],
        channel: Optional[str] = None,
        tone: Optional[str] = None,
    ) -> Path:
        """Generate publish_pack.md and publish_pack.json tailored to channel format (main vs shorts)."""
        from storyforge.settings import get_channel_profile

        bundle_dir = Path(bundle_dir)
        bundle_dir.mkdir(parents=True, exist_ok=True)
        pack_md = bundle_dir / "publish_pack.md"
        pack_json = bundle_dir / "publish_pack.json"

        raw_title = story_data.get("story_title") or story_data.get("project_title") or story_data.get("title") or bundle_dir.name.replace("_", " ").title()
        title = raw_title.strip()
        genre = story_data.get("genre", "Emotional Mystery / Suspense")

        scenes = story_data.get("scenes") or story_data.get("beats") or []
        hook_text = ""
        twist_text = ""
        if scenes:
            hook_text = (scenes[0].get("narration") or scenes[0].get("spoken_text") or "").strip()
            if len(scenes) > 1:
                twist_idx = max(0, int(len(scenes) * 0.8))
                twist_text = (scenes[twist_idx].get("narration") or scenes[twist_idx].get("spoken_text") or "").strip()

        # Check for Gemini API key
        api_key = os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            env_path = Path(".env")
            if env_path.is_file():
                for line in env_path.read_text(encoding="utf-8").splitlines():
                    if line.strip().startswith("GEMINI_API_KEY="):
                        api_key = line.strip().split("=", 1)[1].strip()
                        break

        raw_channel = channel or story_data.get("channel")
        resolved_channel = ""
        if raw_channel:
            try:
                profile = get_channel_profile(raw_channel)
                resolved_channel = profile["id"] if profile else ""
            except ValueError:
                resolved_channel = str(raw_channel).strip().lower()

        effective_tone = (tone or story_data.get("tone") or "standard").strip().lower()
        if effective_tone not in ("standard", "feelgood"):
            effective_tone = "standard"

        is_longform = (
            resolved_channel in ("main", "longform_30m", "feelgood_15m")
            or story_data.get("packaging_mode") in ("longform_ctr", "longform_30m", "feelgood_15m")
            or (story_data.get("aspect_ratio") == "16:9" and resolved_channel not in ("shorts", "shorts_9_16"))
        )

        if is_longform:
            target_channel = resolved_channel or "main"
            raw_ch_lower = str(raw_channel or "").strip().lower()
            is_feelgood_main = effective_tone == "feelgood" and target_channel in ("main", "feelgood_15m")
            total_dur_s = 0.0
            for s in scenes:
                if s.get("end_time") is not None:
                    total_dur_s = max(total_dur_s, float(s["end_time"]))
                else:
                    total_dur_s += float(s.get("duration") or s.get("duration_s") or 0.0)
            is_30m_main = (
                not is_feelgood_main
                and (
                    raw_ch_lower == "main"
                    or target_channel == "longform_30m"
                    or total_dur_s >= 600.0
                    or len(scenes) >= 60
                )
            )
            hashtag_channel = "main" if (raw_ch_lower == "main" or (is_30m_main and target_channel != "feelgood_15m")) else target_channel

            chapters = compute_youtube_chapters(story_data, tone=effective_tone)
            gemini_result = None
            if api_key:
                gemini_result = self._try_gemini_longform_publish_pack(
                    title=title,
                    genre=genre,
                    hook=hook_text,
                    twist=twist_text,
                    story_data=story_data,
                    chapters=chapters,
                    api_key=api_key,
                    channel=target_channel,
                    tone=effective_tone,
                )
            pack_data = gemini_result or self._build_deterministic_longform_publish_pack(
                title=title,
                genre=genre,
                hook=hook_text,
                twist=twist_text,
                story_data=story_data,
                chapters=chapters,
                channel=target_channel,
                tone=effective_tone,
            )
            if is_30m_main and hashtag_channel != target_channel:
                main_tags = self._select_longform_hashtags(story_data, channel=hashtag_channel, tone=effective_tone)
                yt_block = pack_data["youtube_longform"]
                old_tags_str = " ".join(yt_block.get("hashtags", []))
                new_tags_str = " ".join(main_tags)
                yt_block["hashtags"] = main_tags
                if old_tags_str and old_tags_str in yt_block.get("description", ""):
                    yt_block["description"] = yt_block["description"].replace(old_tags_str, new_tags_str)
            if is_30m_main:
                mp4_candidates = sorted(
                    p.name for p in bundle_dir.glob("*.mp4") if not p.name.startswith("part_")
                )
                master_mp4_name = mp4_candidates[0] if mp4_candidates else "master.mp4"
                pack_data["reels_shorts_pack"] = self._extract_reels_clips_pack(
                    story_data,
                    master_mp4_name=master_mp4_name,
                    tone="standard",
                )
            elif is_feelgood_main:
                mp4_candidates = sorted(
                    p.name for p in bundle_dir.glob("*.mp4") if not p.name.startswith("part_")
                )
                master_mp4_name = mp4_candidates[0] if mp4_candidates else "master.mp4"
                fg_clips = self._extract_reels_clips_pack(
                    story_data,
                    master_mp4_name=master_mp4_name,
                    min_clips=3,
                    max_clips=5,
                    tone="feelgood",
                )
                if fg_clips:
                    pack_data["reels_shorts_pack"] = fg_clips
            md_content = self._render_longform_publish_pack_md(title, genre, pack_data)
        else:
            target_channel = resolved_channel or "shorts"
            gemini_result = None
            if api_key:
                gemini_result = self._try_gemini_publish_pack(
                    title, genre, hook_text, twist_text, api_key, channel=target_channel
                )

            if gemini_result:
                pack_data = gemini_result
            else:
                pack_data = self._build_deterministic_publish_pack(
                    title, genre, hook_text, twist_text, story_data, channel=target_channel
                )
            pack_data.setdefault("channel", target_channel)
            pack_data.setdefault("packaging_mode", "shorts_reels")
            md_content = self._render_publish_pack_md(title, genre, pack_data)

        # Final Upgrade #10 leak/banned-tag auto-strip & validator gate
        script_context = " ".join(
            [title, str(story_data.get("summary") or "")]
            + [str(s.get("subtitle_text") or s.get("narration") or "") for s in scenes]
        )
        block_key = "youtube_longform" if is_longform else "youtube_shorts"
        if block_key in pack_data and isinstance(pack_data[block_key], dict):
            blk = pack_data[block_key]
            raw_tags = blk.get("hashtags") or []
            clean_tags = sanitize_hashtags_for_channel(
                raw_tags,
                channel=target_channel,
                aspect_ratio=story_data.get("aspect_ratio") or ("16:9" if is_longform else "9:16"),
                script_text=script_context,
            )
            old_str = " ".join(raw_tags)
            new_str = " ".join(clean_tags)
            blk["hashtags"] = clean_tags
            if isinstance(blk.get("description"), str):
                desc_clean = strip_banned_ai_hashtags(blk["description"])
                if old_str and old_str in desc_clean:
                    desc_clean = desc_clean.replace(old_str, new_str)
                blk["description"] = desc_clean
            if isinstance(blk.get("tags"), str):
                blk["tags"] = sanitize_seo_tags_csv(blk["tags"])
            if is_longform:
                md_content = self._render_longform_publish_pack_md(title, genre, pack_data)
            else:
                md_content = self._render_publish_pack_md(title, genre, pack_data)

        validation = validate_publish_pack(pack_data, story_data=story_data, channel=target_channel)
        pack_data["validation"] = validation
        if not validation["valid"]:
            print(f"  [!] publish_pack validation note: {'; '.join(validation['issues'][:4])}")

        pack_md.write_text(md_content, encoding="utf-8")
        pack_json.write_text(json.dumps(pack_data, indent=2), encoding="utf-8")

        return pack_md
