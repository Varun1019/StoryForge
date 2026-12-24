"""Pre-TTS script & pronunciation linter (Upgrade #5).

Catches and optionally fixes before VoiceStudio synthesis:
1. Accidental consecutive duplicate words ("across across", "the the").
2. Echoed short phrase glitches ("flipped and flipped").
3. Raw unexpanded numeric codes, acronyms, or alphanumeric IDs ("09", "4912", "CAM01", "Sector 1-90").
4. Known mispronounced terms from ``storyforge/pronunciation_map.json``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

_DIGIT_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
}

_DUP_WORD_RE = re.compile(r"\b([A-Za-z]+)\s+\1\b", re.IGNORECASE)
_ECHO_PHRASE_RE = re.compile(r"\b([A-Za-z]{3,})\s+(and|or|to|the|a|in|on)\s+\1\b", re.IGNORECASE)
_ALPHANUM_ID_RE = re.compile(r"\b([A-Za-z]{2,})[-_]?(\d{2,})\b")
_LEADING_ZERO_RE = re.compile(r"\b(0\d+)\b")
_HYPHEN_NUM_RE = re.compile(r"\b(\d+)-(\d+)\b")
_LONG_CODE_RE = re.compile(r"\b(\d{4})\b")
_ACRONYM_RE = re.compile(r"\b([A-Z]{2,5})\b")

# Common words allowed in ALL-CAPS without expanding as acronyms
_SAFE_CAPS_WORDS = {
    "THE", "AND", "FOR", "NOT", "BUT", "YOU", "ALL", "CAN", "HER", "WAS", "ONE",
    "OUR", "OUT", "DAY", "GET", "HAS", "HIM", "HIS", "HOW", "ITS", "MAY", "NEW",
    "NOW", "OLD", "SEE", "TWO", "WAY", "WHO", "BOY", "DID", "LET", "PUT", "SAY",
    "SHE", "TOO", "USE", "RUN", "YES", "STOP", "WAIT", "LOOK", "DOOR", "OPEN",
    "DEAD", "LIVE", "HELP", "EXIT", "LOCK", "DARK", "COLD", "ZERO", "NONE",
    "OKAY", "AM", "PM",
}


@dataclass
class LintIssue:
    beat_index: int
    kind: str
    message: str
    original: str
    fixed: Optional[str] = None


@dataclass
class LintReport:
    issues: List[LintIssue] = field(default_factory=list)
    fixed_count: int = 0
    total_beats: int = 0

    @property
    def passed(self) -> bool:
        return not any(i.fixed is None for i in self.issues)

    def format_summary(self) -> str:
        if not self.issues:
            return f"Script lint passed ({self.total_beats} beats, 0 issues)."
        lines = [
            f"Script lint: {len(self.issues)} issue(s) across {self.total_beats} beats "
            f"({self.fixed_count} auto-fixed):"
        ]
        for i in self.issues[:25]:
            status = f"FIXED -> '{i.fixed}'" if i.fixed is not None else "FLAGGED"
            lines.append(f"  - Beat {i.beat_index} [{i.kind}] '{i.original}' ({status}): {i.message}")
        if len(self.issues) > 25:
            lines.append(f"  ... and {len(self.issues) - 25} more.")
        return "\n".join(lines)


def _spell_digits(s: str) -> str:
    return " ".join(_DIGIT_WORDS[ch] for ch in s if ch in _DIGIT_WORDS)


def _apply_code_expansions(text: str) -> Tuple[str, List[Tuple[str, str, str]]]:
    """Expand alphanumeric IDs, leading-zero codes, hyphenated numbers, and 4-digit codes."""
    changes: List[Tuple[str, str, str]] = []

    def _repl_alphanum(m: re.Match) -> str:
        orig = m.group(0)
        prefix, digits = m.group(1), m.group(2)
        spoken = f"{prefix} {_spell_digits(digits)}" if digits.startswith("0") or len(digits) >= 3 else f"{prefix} {digits}"
        changes.append(("alphanum_id", orig, spoken))
        return spoken

    text = _ALPHANUM_ID_RE.sub(_repl_alphanum, text)

    def _repl_hyphen(m: re.Match) -> str:
        orig = m.group(0)
        a, b = m.group(1), m.group(2)
        spoken = f"{a} dash {b}"
        changes.append(("numeric_code", orig, spoken))
        return spoken

    text = _HYPHEN_NUM_RE.sub(_repl_hyphen, text)

    def _repl_lzero(m: re.Match) -> str:
        orig = m.group(1)
        spoken = _spell_digits(orig)
        changes.append(("leading_zero_code", orig, spoken))
        return spoken

    text = _LEADING_ZERO_RE.sub(_repl_lzero, text)

    def _repl_code4(m: re.Match) -> str:
        orig = m.group(1)
        val = int(orig)
        # Preserve likely years (1900-2099) for standard number-to-words conversion
        if 1900 <= val <= 2099:
            return orig
        spoken = _spell_digits(orig)
        changes.append(("numeric_code", orig, spoken))
        return spoken

    text = _LONG_CODE_RE.sub(_repl_code4, text)
    return text, changes


def lint_script_beats(
    beats: List[Dict[str, Any]],
    pronunciation_map: Optional[Dict[str, str]] = None,
    auto_fix: bool = True,
) -> LintReport:
    """Validate and optionally auto-fix dual text fields across all story beats."""
    from storyforge.narration import load_pronunciation_map, normalize_text_for_tts

    pmap = pronunciation_map if pronunciation_map is not None else load_pronunciation_map()
    report = LintReport(total_beats=len(beats))

    for idx, beat in enumerate(beats, start=1):
        sub_raw = str(
            beat.get("subtitle_text")
            or beat.get("narration")
            or beat.get("narration_line")
            or ""
        ).strip()
        tts_raw = str(beat.get("tts_text") or "").strip()

        if not sub_raw and tts_raw:
            sub_raw = tts_raw
        if sub_raw and not beat.get("subtitle_text"):
            beat["subtitle_text"] = sub_raw

        working_tts = tts_raw if tts_raw else sub_raw
        if not working_tts:
            continue

        # 1. Consecutive duplicate words ("across across", "the the")
        for m in list(_DUP_WORD_RE.finditer(working_tts)):
            orig = m.group(0)
            rep = m.group(1)
            report.issues.append(LintIssue(
                beat_index=idx,
                kind="duplicate_word",
                message="Consecutive duplicate word detected.",
                original=orig,
                fixed=rep if auto_fix else None,
            ))
            if auto_fix:
                report.fixed_count += 1
        if auto_fix:
            working_tts = _DUP_WORD_RE.sub(r"\1", working_tts)

        # 2. Echoed short phrase ("flipped and flipped")
        for m in list(_ECHO_PHRASE_RE.finditer(working_tts)):
            orig = m.group(0)
            report.issues.append(LintIssue(
                beat_index=idx,
                kind="echo_phrase",
                message="Potential accidental repeated word/phrase.",
                original=orig,
                fixed=None,  # Flag for human review since "step by step" can be intentional
            ))

        # 3. Raw unexpanded alphanumeric IDs, leading-zero codes, hyphenated codes, 4-digit pins
        expanded, changes = _apply_code_expansions(working_tts)
        for kind, orig, spoken in changes:
            report.issues.append(LintIssue(
                beat_index=idx,
                kind=kind,
                message="Raw numeric/alphanumeric code should be spelled out for TTS.",
                original=orig,
                fixed=spoken if auto_fix else None,
            ))
            if auto_fix:
                report.fixed_count += 1
        if auto_fix:
            working_tts = expanded

        # 4. Known pronunciation_map terms left unexpanded in explicit tts_text
        for src_tok in sorted(pmap.keys(), key=len, reverse=True):
            dst_tok = pmap[src_tok]
            if not src_tok or not dst_tok or src_tok == dst_tok:
                continue
            pat = (
                re.compile(r"(?<!\w)" + re.escape(src_tok) + r"(?!\w)")
                if src_tok.endswith(".")
                else re.compile(r"\b" + re.escape(src_tok) + r"\b")
            )
            if pat.search(working_tts):
                report.issues.append(LintIssue(
                    beat_index=idx,
                    kind="pronunciation_override",
                    message=f"Apply pronunciation override '{src_tok}' -> '{dst_tok}'.",
                    original=src_tok,
                    fixed=dst_tok if auto_fix else None,
                ))
                if auto_fix:
                    working_tts = pat.sub(dst_tok, working_tts)
                    report.fixed_count += 1

        # 5. Unexpanded raw ALL-CAPS acronyms not in pronunciation_map or safe list
        for m in _ACRONYM_RE.finditer(working_tts):
            tok = m.group(1)
            if tok in _SAFE_CAPS_WORDS or tok in pmap:
                continue
            # Ignore dotted abbreviations already expanded (e.g. A.M., C.E.O.)
            end_pos = m.end()
            if end_pos < len(working_tts) and working_tts[end_pos] == ".":
                continue
            # Flag unknown acronyms (auto-fix spells them letter-by-letter only if not already a common shout)
            if len(tok) <= 4 and not re.search(r"[AEIOU]", tok):
                spoken = ".".join(tok) + "."
                report.issues.append(LintIssue(
                    beat_index=idx,
                    kind="acronym",
                    message="Acronym with no vowels may be mispronounced by TTS.",
                    original=tok,
                    fixed=spoken if auto_fix else None,
                ))
                if auto_fix:
                    working_tts = re.sub(rf"\b{re.escape(tok)}\b", spoken, working_tts)
                    report.fixed_count += 1

        # 6. Normalize remaining digits/currency/times for TTS when auto_fix=True
        if auto_fix:
            normalized = normalize_text_for_tts(working_tts, pronunciation_map=pmap)
            beat["tts_text"] = normalized
        elif not beat.get("tts_text"):
            beat["tts_text"] = working_tts

        # Clean duplicate words in subtitle_text only if explicitly adjacent duplicate
        if auto_fix and _DUP_WORD_RE.search(beat["subtitle_text"]):
            beat["subtitle_text"] = _DUP_WORD_RE.sub(r"\1", beat["subtitle_text"])

    return report
