"""CLI interface for StoryForge with Story Engine, Planning, and Production modes."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from storyforge.audio_manager import AudioManager
from storyforge.flow_client import FlowClient
from storyforge.pipeline import StoryForgePipeline, sanitize_filename
from storyforge.prompt_builder import build_prompts_from_scenes
from storyforge.story_gen import generate_story
from storyforge.story_engine import StoryEngine, StoryPlan, SeriesBible, slugify
from storyforge.caption_generator import CaptionGenerator, SocialCaption, copy_to_clipboard
from storyforge.pipeline_longform import LongformPipeline
from storyforge.settings import resolve_channel_defaults, get_channel_profile


def cmd_script(args):
    """Manage, validate, and inspect pre-authored story scripts."""
    from storyforge.script_handoff import validate_script, load_script, save_script, slugify
    action = getattr(args, "script_action", "list")
    workspace = Path(args.workspace or Path.cwd()).resolve()

    if action == "validate":
        target = Path(args.path)
        if not target.is_file():
            print(f"Error: Script file not found: {target}")
            sys.exit(1)
        res = validate_script(target)
        print("\n" + res.format_report() + "\n")
        if not res.valid:
            sys.exit(1)

    elif action == "list":
        scripts_dir = workspace / "scripts"
        if not scripts_dir.is_dir():
            print("\n[*] No 'scripts/' directory found in workspace.\n")
            return
        story_folders = [p for p in sorted(scripts_dir.iterdir()) if p.is_dir()]
        print("\n" + "=" * 70)
        print("📁 STORYFORGE REGISTERED SCRIPTS & REVISIONS")
        print("=" * 70)
        total_found = 0
        for sf in story_folders:
            versions = sorted(sf.glob("v*.*"), key=lambda p: p.name)
            if not versions:
                continue
            print(f"• Story: {sf.name}")
            for v in versions:
                total_found += 1
                try:
                    res = validate_script(v)
                    status_str = "VALID" if res.valid else "INVALID"
                    print(f"    - {v.name:<10} | {res.total_scenes} scenes | {res.total_word_count:>3} words (~{res.estimated_duration_sec:>4.1f}s) | [{status_str}] | {v.resolve()}")
                except Exception as e:
                    print(f"    - {v.name:<10} | (Error: {e}) | {v.resolve()}")
        print("-" * 70)
        print(f"Total script files: {total_found}")
        print("======================================================================\n")

    elif action == "new":
        title = args.title.strip()
        slug = slugify(title)
        channel = getattr(args, "channel", None)
        tone = getattr(args, "tone", None)
        ch_defaults = resolve_channel_defaults(
            channel=channel,
            aspect_ratio=getattr(args, "aspect_ratio", None),
            fallback_aspect_ratio="9:16",
            tone=tone,
        )
        template_data = {
            "version": 1,
            "story_title": title,
            "genre": args.genre or "Survival Suspense",
            "channel": ch_defaults["channel"],
            "tone": ch_defaults["tone"],
            "aspect_ratio": ch_defaults["aspect_ratio"],
            "style": getattr(args, "style", "earthy_explainer"),
            "narrator_profile_id": ch_defaults["voice"],
            "summary": f"Premise for {title}",
            "opening_hook": f"When the alarm sounded, {title} began.",
            "scenes": [
                {
                    "scene_index": 1,
                    "title": "The Boundary",
                    "narration": f"When the alarm sounded, {title} began.",
                    "visual_description": "The Wanderer standing in the center of the frame under dim amber lighting.",
                    "camera_movement": "zoom_in",
                    "sfx_cue": "sfx_alarm"
                },
                {
                    "scene_index": 2,
                    "title": "The Escalation",
                    "narration": "You check the emergency broadcast as the corridor descends into total darkness.",
                    "visual_description": "The Wanderer checking glowing emergency radio in shadowy concrete corridor.",
                    "camera_movement": "pan_left",
                    "sfx_cue": "sfx_radio_static"
                },
                {
                    "scene_index": 3,
                    "title": "The Final Revelation",
                    "narration": "You lock the hatch behind you, realizing you were never alone on this floor.",
                    "visual_description": "Close up of The Wanderer's face as shadows move along the iron doorway.",
                    "camera_movement": "zoom_in",
                    "sfx_cue": "sfx_knock"
                }
            ],
            "ending": "You lock the hatch behind you, realizing you were never alone on this floor.",
            "engagement_question": "Would you open the door or climb to the roof?"
        }
        fmt = getattr(args, "format", "json")
        out_p, ver = save_script(template_data, title=title, base_dir=workspace, format=fmt)
        print(f"\n[✔] Created starter script ({fmt.upper()} v{ver}):")
        print(f"    {out_p.resolve()}")
        print("To produce this video after authoring, run:")
        print(f"    storyforge run --script \"{out_p.resolve()}\"\n")


def cmd_produce(args):
    """Produce long-form cinematic video production with resume capability."""
    workspace = Path(args.workspace or Path.cwd()).resolve()
    pipeline = LongformPipeline(workspace_dir=workspace, video_model=getattr(args, "model", "omni-flash"))
    pipeline.produce(
        theme=args.theme or "You are trapped inside a supermarket during a zombie apocalypse",
        genre=args.genre or "zombie_apocalypse",
        duration_minutes=args.duration or 15,
        project_name=args.name,
        use_mock_video_if_flow_offline=getattr(args, "mock", False),
    )


def cmd_status(args):
    """Inspect environment, Flow Connector status, and audio licensing."""
    print("\n--- StoryForge Environment & Status ---")
    client = FlowClient()
    print(f"Flow Connector CLI installed: {'YES' if client.cli_available else 'NO'}")
    
    conn = client.check_connection()
    if conn.get("connected"):
        print("Google Flow (flow.google.com): CONNECTED via Flow Connector")
    else:
        print(f"Google Flow: NOT CONNECTED ({conn.get('reason', 'Check extension and Chrome')})")

    remaining = client.get_remaining_quota()
    print(f"Flow Daily Quota Remaining: {remaining} / {client.daily_limit} images")

    audio = AudioManager()
    print("\nVerified Audio Assets (YouTube Monetization Safe):")
    for name, item in audio.licenses.items():
        print(f"  - [{item.get('category').upper()}] {name}: {item.get('license')} ({item.get('status')})")
    print("---------------------------------------\n")


def cmd_plan(args):
    """Generate and display a high-retention Story Plan before spending any image credits."""
    workspace = Path(args.workspace or Path.cwd()).resolve()
    engine = StoryEngine(workspace)
    title = args.title or "The 30th Floor Lockdown"
    plan = engine.plan_standalone_story(concept=title, genre=args.genre)

    print("\n" + plan.format_approval_outline() + "\n")
    
    out_dir = workspace / "output" / "plans"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = Path(args.out) if args.out else (out_dir / f"{slugify(plan.title)}_plan.json")
    plan.to_json(out_file)
    print(f"[✔] Story Plan saved for approval at:\n{out_file.resolve()}")
    print("To produce this video after approval, run:")
    print(f"  storyforge run --plan \"{out_file.resolve()}\"\n")


def cmd_adapt(args):
    """Adapt a pasted script or .txt file into a cinematic Story Plan."""
    workspace = Path(args.workspace or Path.cwd()).resolve()
    engine = StoryEngine(workspace)
    
    input_str = args.script.strip()
    plan = engine.adapt_script(
        script_input=input_str,
        mode=args.mode,
        title=args.title,
        genre=args.genre,
    )

    print("\n" + plan.format_approval_outline() + "\n")

    out_dir = workspace / "output" / "plans"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = Path(args.out) if args.out else (out_dir / f"{slugify(plan.title)}_adapted_{args.mode}.json")
    plan.to_json(out_file)
    print(f"[✔] Adapted Story Plan ({args.mode} mode) saved at:\n{out_file.resolve()}")
    print("To produce this video after approval, run:")
    print(f"  storyforge run --plan \"{out_file.resolve()}\"\n")


def cmd_series(args):
    """Manage episodic series and persistent story bibles."""
    workspace = Path(args.workspace or Path.cwd()).resolve()
    engine = StoryEngine(workspace)
    series_sub = args.series_sub

    if series_sub == "create":
        title = args.title.strip()
        premise = args.premise.strip()
        bible = engine.create_series(title, premise=premise, genre=args.genre)
        print(f"\n[✔] Created Episodic Series Bible: '{bible.series_name}'")
        print(f"Bible Path: {bible.bible_path.resolve()}")
        print(f"Genre:      {bible.data.get('genre')}")
        print(f"Logline:    {bible.data.get('logline')}\n")

    elif series_sub == "plan":
        title = args.title.strip()
        episodes_count = args.episodes
        plans = engine.plan_series_arc(title, num_episodes=episodes_count)
        print(f"\n==================================================================")
        print(f"EPISODIC SERIES ARC: {title.upper()} ({len(plans)} Episodes)")
        print(f"==================================================================")
        out_dir = workspace / "output" / "plans"
        out_dir.mkdir(parents=True, exist_ok=True)

        for p in plans:
            print("\n" + p.format_approval_outline())
            out_file = out_dir / f"{slugify(p.title)}_plan.json"
            p.to_json(out_file)
            print(f"Saved Episode Plan: {out_file.resolve()}")
        print("\n[✔] Series Arc planned without spending image credits. Review above.\n")

    elif series_sub == "list":
        series_dir = workspace / "series"
        if not series_dir.exists():
            print("No series found.")
            return
        slugs = [p.name for p in series_dir.iterdir() if p.is_dir() and (p / "bible.json").exists()]
        print(f"\n--- Registered Episodic Series ({len(slugs)}) ---")
        for s in slugs:
            b = SeriesBible(s, base_dir=series_dir)
            ep_count = len(b.data.get("episodes", []))
            print(f"  - {b.series_name} ({b.data.get('genre')}): {ep_count} episodes recorded")
        print("--------------------------------------------------\n")

    elif series_sub == "show":
        title = args.title.strip()
        b = SeriesBible(title, base_dir=workspace / "series")
        if not b.bible_path.is_file():
            print(f"Error: Series '{title}' not found at {b.bible_path}")
            return
        print(f"\n--- Series Bible: {b.series_name} ---")
        print(json.dumps(b.data, indent=2))
        print("------------------------------------\n")


def cmd_audit(args):
    """Audit a StoryPlan or script file across all 6 quality vectors."""
    workspace = Path(args.workspace or Path.cwd()).resolve()
    engine = StoryEngine(workspace)
    target = Path(args.target)
    if target.is_file():
        content = target.read_text(encoding="utf-8")
        if target.suffix.lower() == ".json":
            try:
                data = json.loads(content)
                plan = StoryPlan.from_dict(data)
            except Exception:
                plan = engine.adapt_script(content, title=target.stem)
        else:
            plan = engine.adapt_script(content, title=target.stem)
    else:
        plan = engine.plan_standalone_story(concept=args.target)

    audit = engine.audit_story_plan(plan)
    print("\n==================================================================")
    print(f"STORY QUALITY AUDIT: {plan.title.upper()}")
    print("==================================================================")
    status_str = "PASSED" if audit.passed else "NEEDS REVIEW"
    print(f"Total Score:         {audit.total_score}/100 [{status_str}]")
    print(f"  - Hook Score:      {audit.hook_score}/20 (Speed to curiosity: {round(len(plan.opening_hook.split())/2.3, 1)}s)")
    print(f"  - Pacing Score:    {audit.pacing_score}/20 ({audit.total_word_count} words, ~{audit.estimated_duration_sec}s spoken)")
    print(f"  - Twist Score:     {audit.twist_score}/20")
    print(f"  - Emotion Score:   {audit.emotion_score}/20")
    print(f"  - Originality:     {audit.originality_score}/20")
    print("------------------------------------------------------------------")
    if audit.warnings:
        print("Warnings:")
        for w in audit.warnings:
            print(f"  ! {w}")
    if audit.suggestions:
        print("Suggestions:")
        for s in audit.suggestions:
            print(f"  * {s}")
    if not audit.warnings and not audit.suggestions:
        print("No issues detected! Story is ready for high-retention production.")
    print("==================================================================\n")


def cmd_doctor(args):
    """Run comprehensive system diagnostics and pre-flight checks."""
    from storyforge.doctor import SystemDoctor
    doc = SystemDoctor()
    print("\n" + doc.format_report() + "\n")


def cmd_storage(args):
    """Manage workspace storage, perform audits, and move unused assets to trash upon confirmation."""
    from storyforge.storage_manager import StorageManager
    sm = StorageManager()
    action = getattr(args, "storage_action", "audit")
    days = getattr(args, "days", None)

    if action == "audit":
        rep = sm.audit_storage(older_than_days=days)
        print("\n" + rep.format_table() + "\n")
    elif action == "clean":
        rep = sm.audit_storage(older_than_days=days)
        if not rep.candidates:
            print("\n[*] No unused or orphaned candidates found. Storage is clean!\n")
            return
        print("\n" + rep.format_table() + "\n")
        if getattr(args, "yes", False):
            confirm = "yes"
        else:
            try:
                confirm = input("Move these approved files to recoverable .trash/? (yes/no): ").strip().lower()
            except EOFError:
                confirm = "no"
        if confirm in ["yes", "y"]:
            manifest = sm.move_to_trash(rep.candidates)
            print(f"[✔] Safely moved {len(rep.candidates)} files to .trash/. Manifest: {manifest.name}\n")
        else:
            print("[*] Storage clean cancelled. No files were modified.\n")
    elif action == "restore":
        manifest_path = getattr(args, "manifest", None)
        if not manifest_path:
            trash_batches = sorted(sm.trash_dir.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not trash_batches:
                print("[!] No trash manifests found to restore.")
                return
            manifest_path = trash_batches[0]
        sm.restore_from_trash(Path(manifest_path))


def cmd_auto(args):
    """Auto-Story mode: generates original story and produces finished video."""
    workspace = Path(args.workspace or Path.cwd()).resolve()
    pipeline = StoryForgePipeline(
        workspace_dir=workspace,
        voice=args.voice,
        rate=args.rate,
        pitch=args.pitch,
        style=getattr(args, "style", "dark_cinematic"),
        voice_option=getattr(args, "voice_option", None),
        auto_approve=getattr(args, "auto_approve", False),
        story_fallback=getattr(args, "story_fallback", "local"),
        allow_local_on_gemini_fail=getattr(args, "allow_local_fallback", False),
    )
    try:
        result = pipeline.run_auto(genre=args.genre)
        print(f"\n[AUTO-STORY FINISHED]")
        print(f"Title: {result['title']}")
        print(f"Genre: {result['genre']}")
        print(f"Summary: {result['summary']}")
        print(f"Video Path: {result['mp4_path'].resolve()}")
        print(f"Bundle Directory: {result['bundle_dir'].resolve()}")
    except Exception as e:
        print(f"\nAuto-Story Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def cmd_run(args):
    """Generate finished short or horizontal film from story script, plan, or title."""
    workspace = Path(args.workspace or Path.cwd()).resolve()
    channel = getattr(args, "channel", None)
    ch_defaults = resolve_channel_defaults(
        channel=channel,
        aspect_ratio=getattr(args, "aspect_ratio", None),
        voice=getattr(args, "voice", None),
        fallback_aspect_ratio="9:16",
        fallback_voice="en-US-AndrewMultilingualNeural",
        tone=getattr(args, "tone", None),
    )
    voice_opt = getattr(args, "voice_option", None) or ch_defaults["voice_option"]
    pipeline = StoryForgePipeline(
        workspace_dir=workspace,
        voice=ch_defaults["voice"],
        rate=args.rate,
        pitch=args.pitch,
        style=getattr(args, "style", "dark_cinematic"),
        voice_option=voice_opt,
        auto_approve=getattr(args, "auto_approve", False),
        story_fallback=getattr(args, "story_fallback", "local"),
        allow_local_on_gemini_fail=getattr(args, "allow_local_fallback", False),
        flow_video=getattr(args, "flow_video", False),
        flow_video_model=getattr(args, "model", "omni-flash"),
        dry_run=getattr(args, "dry_run", False),
    )
    aspect_ratio = ch_defaults["aspect_ratio"]
    try:
        if getattr(args, "script", None):
            result = pipeline.run_script(args.script, aspect_ratio=aspect_ratio)
        elif args.plan:
            result = pipeline.run_plan(args.plan, aspect_ratio=aspect_ratio)
        else:
            title = (args.title or "").strip()
            if not title:
                print("Error: Please provide a story title, use --script <script.json/.md>, or use --plan <plan.json>")
                sys.exit(1)
            result = pipeline.run(title, aspect_ratio=aspect_ratio)

        print(f"\nSuccess! Output ready at:\n{result['mp4_path'].resolve()}")
        print(f"Bundle Directory: {result['bundle_dir'].resolve()}")
    except Exception as e:
        print(f"\nPipeline Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def cmd_flow_video(args):
    """Orchestrate Google Flow scene video generation with character continuity."""
    from storyforge.flow_agent import FlowAgentDirector
    from storyforge.script_handoff import load_script, validate_script

    workspace = Path(args.workspace or Path.cwd()).resolve()
    script_p = Path(args.script).resolve()
    if not script_p.is_file():
        print(f"Error: Script file not found: {script_p}")
        sys.exit(1)

    val = validate_script(script_p)
    if not val.valid:
        print("\n" + val.format_report() + "\n")
        print("Error: Script validation failed. Video generation halted.")
        sys.exit(1)

    story_data = load_script(script_p)
    story_title = story_data.get("story_title", script_p.stem)
    aspect_ratio = getattr(args, "aspect_ratio", story_data.get("aspect_ratio", "16:9"))
    model = getattr(args, "model", "omni-flash")
    dry_run = getattr(args, "dry_run", False)
    auto_approve = getattr(args, "auto_approve", False)

    chars = story_data.get("characters", [])
    char_name = getattr(args, "character", None) or (chars[0].get("name", "The Wanderer") if chars else "The Wanderer")
    ref_img = Path(args.reference_image).resolve() if getattr(args, "reference_image", None) else None

    safe_title = sanitize_filename(story_title)
    bundle_dir = workspace / "output" / f"flow_video_{safe_title}"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    director = FlowAgentDirector(workspace_dir=workspace)
    scenes = story_data.get("scenes", [])

    print(f"\n============================================================")
    print(f"🎬 STORYFORGE FLOW VIDEO PRODUCTION: '{story_title}'")
    print(f"============================================================")

    updated_scenes = director.generate_scenes(
        scenes=scenes,
        output_dir=bundle_dir,
        story_title=story_title,
        character_name=char_name,
        reference_image=ref_img,
        aspect_ratio=aspect_ratio,
        model=model,
        auto_approve=auto_approve,
        dry_run=dry_run,
    )

    if getattr(args, "assemble", False):
        print("\n[*] Assembling final MP4 from Flow video clips via StoryForge Pipeline...")
        pipeline = StoryForgePipeline(
            workspace_dir=workspace,
            auto_approve=True,
            flow_video=True,
            flow_video_model=model,
            dry_run=dry_run,
        )
        res = pipeline.run_script(script_p, aspect_ratio=aspect_ratio)
        print(f"\n[✔] Assembly complete! Final video: {res['mp4_path'].resolve()}")


def cmd_thumbnail(args):
    """Generate or regenerate a dedicated AI thumbnail via Google Flow."""
    from storyforge.thumbnail_generator import ThumbnailGenerator
    from storyforge.script_handoff import load_script

    workspace = Path(args.workspace or Path.cwd()).resolve()
    thumb_gen = ThumbnailGenerator(workspace_dir=workspace)

    dry_run = getattr(args, "dry_run", False)
    channel = getattr(args, "channel", None)
    ch_defaults = resolve_channel_defaults(
        channel=channel,
        aspect_ratio=getattr(args, "aspect_ratio", None),
        fallback_aspect_ratio="16:9",
        tone=getattr(args, "tone", None),
    )
    aspect_ratio = ch_defaults["aspect_ratio"]
    style = getattr(args, "style", "earthy_explainer")
    custom_prompt = getattr(args, "prompt", None)

    target_dir = None
    story_data = None

    if getattr(args, "bundle", None):
        target_dir = Path(args.bundle).resolve()
        script_file = target_dir / "story_script.json"
        if script_file.is_file():
            with open(script_file, "r", encoding="utf-8") as f:
                story_data = json.load(f)
    elif getattr(args, "script", None):
        script_p = Path(args.script).resolve()
        if not script_p.is_file():
            print(f"Error: Script not found: {script_p}")
            sys.exit(1)
        story_data = load_script(script_p)
        safe_title = sanitize_filename(story_data.get("story_title", script_p.stem))
        target_dir = workspace / "output" / f"thumbnail_{safe_title}"
        target_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_root = workspace / "output"
        if out_root.is_dir():
            runs = sorted([p for p in out_root.iterdir() if p.is_dir() and not p.name.startswith(".")], key=lambda p: p.stat().st_mtime)
            if runs:
                target_dir = runs[-1]
                script_file = target_dir / "story_script.json"
                if script_file.is_file():
                    with open(script_file, "r", encoding="utf-8") as f:
                        story_data = json.load(f)
        if not target_dir or not story_data:
            print("Error: Please provide --script <path> or --bundle <dir>.")
            sys.exit(1)

    print(f"\n============================================================")
    print(f"🎨 STORYFORGE GOOGLE FLOW AI THUMBNAIL GENERATOR")
    print(f"============================================================")
    print(f"Target Directory: {target_dir.resolve()}")
    print(f"Aspect Ratio:     {aspect_ratio}")
    print(f"Art Style Preset: {style}")
    if custom_prompt:
        print(f"Custom/Revised:   {custom_prompt}")

    if custom_prompt:
        res = thumb_gen.regenerate_thumbnail(
            output_dir=target_dir,
            revised_prompt=custom_prompt,
            story_data=story_data,
            aspect_ratio=aspect_ratio,
            style_preset=style,
            dry_run=dry_run,
        )
    else:
        res = thumb_gen.generate_flow_ai_thumbnail(
            story_data=story_data,
            output_dir=target_dir,
            aspect_ratio=aspect_ratio,
            style_preset=style,
            dry_run=dry_run,
            channel=channel or (story_data.get("channel") if isinstance(story_data, dict) else None),
        )

    print(f"\n[✔] Flow AI Thumbnail Ready:")
    print(f"    PNG (Master): {res['png'].resolve()}")
    print(f"    JPG:          {res['jpg'].resolve()}\n")


def cmd_test_flow(args):
    """Generate exactly 3 test images from Google Flow for a story title, without video render."""
    title = (args.title or "The 30th Floor").strip()
    print(f"\n==========================================")
    print(f"[*] Testing Google Flow Image Generation: '{title}'")
    print(f"==========================================")

    client = FlowClient()
    status = client.check_connection()
    if not status.get("connected"):
        print("\n[!] Google Flow is NOT connected!")
        print(status.get("raw") or status.get("reason"))
        sys.exit(1)

    print(f"[✔] Flow Connector is CONNECTED!")
    print(f"[*] Remaining daily quota: {client.get_remaining_quota()} images")

    story_data = generate_story(title)
    raw_scenes = story_data.get("scenes", [])[:3]
    scene_prompts = build_prompts_from_scenes(raw_scenes)

    out_dir = Path(__file__).resolve().parent.parent / "generated_images"
    out_dir.mkdir(parents=True, exist_ok=True)

    generated_files = []
    reference_char_img = None

    for sp in scene_prompts:
        print(f"\n--- Scene {sp.scene_index}: {sp.title} ---")
        prompt_text = sp.full_prompt()
        print(f"Prompt:\n{prompt_text}\n")

        target_file = out_dir / f"test_scene_{sp.scene_index:02d}.jpg"
        img = client.generate_image(
            prompt=prompt_text,
            output_path=target_file,
            scene_idx=sp.scene_index,
            reference_image=reference_char_img,
            folder_name="storyforge_test",
        )
        generated_files.append(img)
        if sp.scene_index == 1:
            reference_char_img = img

    print("\n==========================================")
    print("[✔] 3 Flow Test Images Successfully Generated!")
    print(f"Saved in directory: {out_dir.resolve()}")
    for f in generated_files:
        print(f"  - {f.resolve()}")
    print("==========================================\n")


def cmd_flow_agent(args):
    """Generate comprehensive Flow Agent Master Prompt and 25-45 visual image beats for 1-3 min Reels."""
    from storyforge.flow_agent import FlowAgentDirector, UNIVERSE_WANDERER, UNIVERSE_EXPERIMENTAL
    from storyforge.script_handoff import load_script, validate_script
    from storyforge.story_gen import generate_story, generate_auto_story
    from storyforge.thumbnail_generator import ThumbnailGenerator

    workspace = Path(args.workspace or Path.cwd()).resolve()
    director = FlowAgentDirector(workspace_dir=workspace)
    thumb_gen = ThumbnailGenerator(workspace_dir=workspace)

    # 1. Resolve Story Input
    story_data = None
    if getattr(args, "script", None):
        script_p = Path(args.script).resolve()
        if not script_p.is_file():
            print(f"Error: Script file not found: {script_p}")
            sys.exit(1)
        val = validate_script(script_p)
        if not val.valid:
            print("\n" + val.format_report() + "\n")
            print("Error: Script validation failed.")
            sys.exit(1)
        story_data = load_script(script_p)
    elif getattr(args, "title", None):
        story_data = generate_story(args.title, fallback_mode="local")
    elif getattr(args, "auto", False):
        story_data = generate_auto_story(fallback_mode="local")
    else:
        print("Error: Please provide --script <path>, --title <string>, or --auto.")
        sys.exit(1)

    story_title = story_data.get("story_title") or story_data.get("title", "Story Project")
    safe_title = sanitize_filename(story_title)
    channel = getattr(args, "channel", None) or story_data.get("channel")
    tone = getattr(args, "tone", None)
    if not tone or tone == "standard":
        tone = story_data.get("tone") or tone
    ch_defaults = resolve_channel_defaults(
        channel=channel,
        aspect_ratio=getattr(args, "aspect_ratio", None),
        fallback_aspect_ratio=story_data.get("aspect_ratio", "9:16"),
        tone=tone,
    )
    aspect_ratio = ch_defaults["aspect_ratio"]
    if ch_defaults["channel"]:
        story_data["channel"] = ch_defaults["channel"]
        story_data["packaging_mode"] = ch_defaults["packaging_mode"]
    story_data["tone"] = ch_defaults["tone"]
    story_data["aspect_ratio"] = aspect_ratio
    universe = getattr(args, "universe", UNIVERSE_WANDERER)
    style = getattr(args, "style", "dark_cinematic")
    exact_beats = getattr(args, "beats", None)
    if exact_beats:
        beats_min = beats_max = exact_beats
    else:
        default_beats = ch_defaults.get("target_beats") or (25, 45)
        arg_bmin = getattr(args, "beats_min", None)
        arg_bmax = getattr(args, "beats_max", None)
        beats_min = arg_bmin if arg_bmin is not None else default_beats[0]
        beats_max = arg_bmax if arg_bmax is not None else default_beats[1]
    arg_batch = getattr(args, "batch_size", None)
    batch_size = arg_batch if arg_batch is not None else ch_defaults.get("batch_size", 10)

    char_spec = None
    if getattr(args, "character", None) or getattr(args, "character_desc", None) or getattr(args, "reference_image", None):
        char_spec = {
            "name": getattr(args, "character", "The Wanderer"),
            "description": getattr(args, "character_desc", None),
            "reference_image": Path(args.reference_image).resolve() if getattr(args, "reference_image", None) else None,
        }

    bundle_dir = Path(args.bundle).resolve() if getattr(args, "bundle", None) else workspace / "output" / f"flow_agent_{safe_title}"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 78)
    print(f"🎬 STORYFORGE FLOW AGENT STORYBOARD DIRECTOR: '{story_title}'")
    print("=" * 78)
    print(f"Aspect Ratio:        {aspect_ratio} ({'1080x1920 Vertical Mobile Safe-Zone' if aspect_ratio == '9:16' else '1920x1080 Landscape'})")
    print(f"Creative Universe:   {universe.upper()}")
    print(f"Visual Beat Target:  {beats_min} to {beats_max} image beats (1-3 min Reel pacing)")
    print(f"Style Preset:        {style}")
    print(f"Output Directory:    {bundle_dir.resolve()}")
    print("-" * 78)

    # 2. Decompose into 25-45 visual image beats
    visual_beats = director.decompose_script_to_visual_beats(
        script_data=story_data,
        target_beats_range=(beats_min, beats_max),
        aspect_ratio=aspect_ratio,
        universe=universe,
        character_spec=char_spec,
    )
    print(f"[✔] Successfully broken down script into {len(visual_beats)} narrative visual beats.")

    # 3. Generate Flow Agent Master Prompt
    master_prompt, visual_beats = director.generate_master_agent_prompt(
        story_data=story_data,
        visual_beats=visual_beats,
        universe=universe,
        style_preset=style,
        aspect_ratio=aspect_ratio,
        character_spec=char_spec,
        target_beats_range=(beats_min, beats_max),
    )

    # 4. Generate Thumbnail Prompt
    thumb_analysis = thumb_gen.analyze_story_for_thumbnail(story_data)
    thumb_prompt = thumb_gen.build_thumbnail_prompt(thumb_analysis, aspect_ratio=aspect_ratio, style_preset=style)
    thumb_prompt_file = bundle_dir / "thumbnail_prompt.txt"
    thumb_prompt_file.write_text(
        f"=== STORYFORGE FLOW AI THUMBNAIL PROMPT ===\n"
        f"Title:        {thumb_analysis['title']}\n"
        f"Visual Hook:  {thumb_analysis['visual_hook']}\n"
        f"Aspect Ratio: {aspect_ratio}\n"
        f"Prompt:\n{thumb_prompt}\n",
        encoding="utf-8"
    )

    # 5. Save all bundle files
    saved = director.save_master_prompt_bundle(
        output_dir=bundle_dir,
        story_data=story_data,
        visual_beats=visual_beats,
        master_prompt=master_prompt,
        aspect_ratio=aspect_ratio,
        style_preset=style,
        batch_size=batch_size,
        thumb_prompt=thumb_prompt,
    )

    from storyforge.narration import build_beat_text_fields, load_pronunciation_map
    pmap = load_pronunciation_map()
    for sc in story_data.get("scenes") or []:
        sub_txt, tts_txt = build_beat_text_fields(sc, pronunciation_map=pmap)
        sc["subtitle_text"] = sub_txt
        sc["tts_text"] = tts_txt
    for bt in story_data.get("beats") or []:
        sub_txt, tts_txt = build_beat_text_fields(bt, pronunciation_map=pmap)
        bt["subtitle_text"] = sub_txt
        bt["tts_text"] = tts_txt

    with open(bundle_dir / "story_script.json", "w", encoding="utf-8") as f:
        json.dump(story_data, f, indent=2, default=str)

    print("\n" + "=" * 78)
    print("📋 FLOW AGENT MASTER PROMPT PREVIEW (COPY & PASTE INTO GOOGLE FLOW AGENT):")
    print("=" * 78)
    print(master_prompt)
    print("=" * 78)
    print("\n[✔] Master Prompt and Production Plan saved to:")
    print(f"    - Plain Text: {saved['prompt_txt'].resolve()}")
    print(f"    - Markdown:   {saved['prompt_md'].resolve()}")
    print(f"    - Storyboard: {saved['beats_json'].resolve()}")
    print(f"    - Thumbnail:  {thumb_prompt_file.resolve()}")
    print(f"    - Guide:      {saved['guide_txt'].resolve()}")
    print("\n[*] NEXT STEPS (Honest User Action Required):")
    print("    1. Paste the master prompt above into Google Flow Agent to generate the visual beats.")
    print(f"    2. Once generated, place images in '{bundle_dir / 'images'}' or run:")
    print(f"       python3 -m storyforge.cli ingest-assets --bundle '{bundle_dir}' --source <download_folder>")
    print(f"    3. Render final Reel & auto thumbnail:")
    print(f"       python3 -m storyforge.cli assemble --bundle '{bundle_dir}'\n")


def cmd_ingest_assets(args):
    """Retrieve and organize Flow Agent generated images into the project bundle."""
    from storyforge.flow_agent import FlowAgentDirector

    workspace = Path(args.workspace or Path.cwd()).resolve()
    bundle_dir = Path(args.bundle).resolve()
    source_dir = Path(args.source).resolve()
    ch_defaults = resolve_channel_defaults(
        channel=getattr(args, "channel", None),
        aspect_ratio=getattr(args, "aspect_ratio", None),
        fallback_aspect_ratio="9:16",
        tone=getattr(args, "tone", None),
    )
    aspect_ratio = ch_defaults["aspect_ratio"]

    if not bundle_dir.is_dir():
        print(f"Error: Bundle directory not found: {bundle_dir}")
        sys.exit(1)
    if not source_dir.exists():
        print(f"Error: Source image directory or zip not found: {source_dir}")
        sys.exit(1)

    director = FlowAgentDirector(workspace_dir=workspace)
    ingested = director.ingest_agent_assets(
        source_path=source_dir,
        output_dir=bundle_dir,
        aspect_ratio=aspect_ratio,
    )
    print(f"[✔] Successfully ingested {len(ingested)} images into {bundle_dir / 'images'}")


def cmd_assemble(args):
    """Assemble final Reel or long-form video from ingested Flow Agent assets."""
    workspace = Path(args.workspace or Path.cwd()).resolve()
    bundle_dir = Path(args.bundle).resolve()

    if not bundle_dir.is_dir():
        print(f"Error: Bundle directory not found: {bundle_dir}")
        sys.exit(1)

    script_file = bundle_dir / "story_script.json"
    beats_file = bundle_dir / "storyboard_beats.json"

    if not script_file.is_file() and not beats_file.is_file():
        print(f"Error: No story_script.json or storyboard_beats.json found in {bundle_dir}")
        sys.exit(1)

    story_data = {}
    if script_file.is_file():
        with open(script_file, "r", encoding="utf-8") as f:
            story_data = json.load(f)
    elif beats_file.is_file():
        with open(beats_file, "r", encoding="utf-8") as f:
            b_data = json.load(f)
            story_data = {
                "story_title": b_data.get("title", bundle_dir.name),
                "aspect_ratio": b_data.get("aspect_ratio", "9:16"),
                "scenes": [],
            }

    channel = getattr(args, "channel", None) or story_data.get("channel")
    tone = getattr(args, "tone", None)
    if not tone or tone == "standard":
        tone = story_data.get("tone") or tone
    ch_defaults = resolve_channel_defaults(
        channel=channel,
        aspect_ratio=getattr(args, "aspect_ratio", None),
        voice=getattr(args, "voice", None),
        fallback_aspect_ratio=story_data.get("aspect_ratio", "9:16"),
        fallback_voice=story_data.get("narrator_profile_id", "6f7af622"),
        tone=tone,
        tts_engine=getattr(args, "tts_engine", None),
    )
    aspect_ratio = ch_defaults["aspect_ratio"]
    story_data["aspect_ratio"] = aspect_ratio
    if ch_defaults["channel"]:
        story_data["channel"] = ch_defaults["channel"]
        story_data["packaging_mode"] = ch_defaults["packaging_mode"]
    story_data["tone"] = ch_defaults["tone"]

    dry_run = getattr(args, "dry_run", False)
    auto_approve = getattr(args, "auto_approve", True)
    allow_cpu = bool(getattr(args, "allow_cpu", False))
    low_cpu = bool(getattr(args, "low_cpu", False))
    quality = str(getattr(args, "quality", "high") or "high")
    parallax_mode = str(getattr(args, "parallax", "off") or "off")

    if not dry_run:
        from storyforge.vram_guard import GpuGuardError, require_gpu

        try:
            require_gpu("render", allow_cpu=allow_cpu)
        except GpuGuardError as gpu_err:
            print(f"\n{gpu_err}\n")
            sys.exit(1)

    # Hard pre-render watermark gate: abort if uncleaned raw images are present without .cleaned_ok
    if not dry_run:
        from storyforge.flow_clean import CLEANED_STAMP_FILENAME, verify_cleaned_stamp, list_image_files
        scenes_dir = bundle_dir / "scenes"
        images_dir = bundle_dir / "images"
        images_raw_dir = bundle_dir / "images_raw"
        has_stamp = (scenes_dir / CLEANED_STAMP_FILENAME).is_file() or (images_dir / CLEANED_STAMP_FILENAME).is_file()
        has_still_images = bool(list_image_files(scenes_dir) or list_image_files(images_dir))
        if images_raw_dir.is_dir() and list_image_files(images_raw_dir) and not has_stamp:
            print(
                f"\n[!] PRE-RENDER GATE ABORTED: Uncleaned raw images detected in {images_raw_dir} "
                f"and no {CLEANED_STAMP_FILENAME} stamp found in scenes/ or images/."
            )
            sys.exit(1)
        if has_still_images and not has_stamp:
            stamp_dir = scenes_dir if (scenes_dir / CLEANED_STAMP_FILENAME).is_file() else (
                images_dir if images_dir.is_dir() else scenes_dir
            )
            try:
                verify_cleaned_stamp(stamp_dir)
            except RuntimeError as gate_err:
                print(f"\n[!] {gate_err}\n")
                sys.exit(1)

    pipeline = StoryForgePipeline(
        workspace_dir=workspace,
        voice=ch_defaults["voice"],
        auto_approve=auto_approve,
        dry_run=dry_run,
        quality=quality,
        allow_cpu=allow_cpu,
        low_cpu=low_cpu,
        parallax_mode=parallax_mode,
    )
    result = pipeline._execute_pipeline(
        story_title=story_data.get("story_title", bundle_dir.name),
        story_data=story_data,
        bundle_dir=bundle_dir,
    )
    print(f"\n[✔] Assembly complete! Output video: {result['mp4_path'].resolve()}")

    keep_intermediates = bool(getattr(args, "keep_intermediates", False))
    if not dry_run:
        from storyforge.output_cleaner import OutputCleanupError, clean_project_output
        try:
            clean_res = clean_project_output(
                bundle_dir,
                slug=bundle_dir.name,
                export_clips=bool(getattr(args, "export_clips", False)),
                keep_intermediates=keep_intermediates,
            )
            if not clean_res["skipped"]:
                print(
                    f"  [✔] Output cleaned: {clean_res['before_mb']:.2f} MB -> {clean_res['after_mb']:.2f} MB "
                    f"(freed {clean_res['freed_mb']:.2f} MB, {len(clean_res['removed'])} item(s) removed)"
                )
        except OutputCleanupError as clean_err:
            print(f"  [!] {clean_err}")
            sys.exit(1)


def cmd_ingest(args):
    """One-command ingest Flow zip(s), flat folder, or flow_connect_3 manifest folder; clean watermarks; pre-flight; render."""
    from storyforge.compiler import slice_cliffhanger_clips
    from storyforge.custom_watermark_cleaner import clean_images as clean_images_v2
    from storyforge.flow_agent import ingest_sources_to_raw
    from storyforge.flow_clean import (
        CLEANED_STAMP_FILENAME,
        resolve_rust_cleaner_bin,
        clean_images as clean_images_legacy,
        verify_cleaned_stamp,
        write_cleaned_stamp,
    )
    from storyforge.metadata_generator import MetadataGenerator
    from storyforge.narration import generate_full_narration
    from storyforge.preflight import PreflightError, run_preflight_checks
    from storyforge.project_layout import find_project_layout
    from storyforge.script_linter import lint_script_beats
    from storyforge.video_engine import VideoEngine
    from storyforge.pipeline import verify_video

    workspace = Path(args.workspace or Path.cwd()).resolve()
    layout = find_project_layout(args.project_slug, workspace_dir=workspace)
    debug_flag = bool(getattr(args, "debug", False))
    keep_temp = bool(getattr(args, "keep_temp", False))
    export_srt = bool(getattr(args, "export_srt", False))
    export_clips = bool(getattr(args, "export_clips", False))
    parallax_mode = str(getattr(args, "parallax", "hero") or "hero").lower()
    dry_run = bool(getattr(args, "dry_run", False))
    allow_cpu = bool(getattr(args, "allow_cpu", False))
    quality = str(getattr(args, "quality", "high") or "high")
    codec = str(getattr(args, "codec", "hevc") or "hevc")

    from storyforge.vram_guard import GpuGuardError, require_gpu

    if not dry_run:
        try:
            require_gpu("ingest", allow_cpu=allow_cpu)
        except GpuGuardError as gpu_err:
            print(f"\n{gpu_err}\n")
            sys.exit(1)

    raw_sources = getattr(args, "zip_paths", None) or (
        [args.zip_path] if getattr(args, "zip_path", None) else []
    )
    source_paths = [Path(s).expanduser().resolve() for s in raw_sources]
    if not source_paths:
        print("Error: At least one source (.zip, folder, or flow_connect_3 manifest folder) is required.")
        sys.exit(1)
    for sp in source_paths:
        if not sp.exists():
            print(f"Error: Ingest source not found: {sp}")
            sys.exit(1)

    layout.ensure_dirs(include_clips=export_clips, include_debug=debug_flag)

    # Pre-load story metadata from clean script/story_script.json (or legacy root fallback)
    story_data: dict = {}
    script_file = layout.resolve_script_json()
    if script_file is not None:
        with open(script_file, "r", encoding="utf-8") as f:
            raw_loaded = json.load(f)
            if script_file.name == "storyboard_beats.json":
                story_data = {
                    "story_title": raw_loaded.get("title", layout.slug),
                    "aspect_ratio": raw_loaded.get("aspect_ratio", "16:9"),
                    "channel": raw_loaded.get("channel"),
                    "scenes": raw_loaded.get("beats", []),
                }
            else:
                story_data = raw_loaded
    else:
        potential_script = workspace / "scripts" / layout.slug / "v1.json"
        if potential_script.is_file():
            story_data = json.loads(potential_script.read_text(encoding="utf-8"))
        else:
            story_data = {
                "story_title": layout.slug.replace("_", " ").title(),
                "aspect_ratio": "16:9",
                "scenes": [],
            }

    channel = getattr(args, "channel", None) or story_data.get("channel")
    tone = getattr(args, "tone", None)
    if not tone or tone == "standard":
        tone = story_data.get("tone") or tone
    ch_defaults = resolve_channel_defaults(
        channel=channel,
        aspect_ratio=getattr(args, "aspect_ratio", None),
        voice=getattr(args, "voice", None),
        fallback_aspect_ratio=story_data.get("aspect_ratio", "16:9"),
        fallback_voice=story_data.get("narrator_profile_id", "6f7af622"),
        tone=tone,
        tts_engine=getattr(args, "tts_engine", None),
    )
    aspect_ratio = ch_defaults["aspect_ratio"]
    width, height, fps = int(ch_defaults["width"]), int(ch_defaults["height"]), int(ch_defaults["fps"])
    story_data["aspect_ratio"] = aspect_ratio
    if ch_defaults["channel"]:
        story_data["channel"] = ch_defaults["channel"]
        story_data["packaging_mode"] = ch_defaults["packaging_mode"]
    story_data["tone"] = ch_defaults["tone"]

    print(f"\n[*] INGEST: Project '{layout.slug}'")
    print(f"    Sources ({len(source_paths)}): {', '.join(s.name for s in source_paths)}")
    print(f"    Channel: {ch_defaults['channel'] or 'default'} ({aspect_ratio}, {width}x{height}@{fps}fps)")
    print(f"    Output:  {layout.root}")
    print(f"    Scratch: {layout.work_dir} (auto-delete={'OFF' if keep_temp else 'ON'})")

    try:
        # 1. Ingest into 01_raw_watermarked/ cleanly renamed 001.<ext>..N.<ext>
        ingested = ingest_sources_to_raw(source_paths, raw_dir=layout.raw_dir, work_dir=layout.work_dir)
        print(f"  [✔] Ingested {ingested['count']} file(s) ({', '.join(ingested['source_modes'])}) -> 01_raw_watermarked/")

        # 2. Watermark Cleaner v2 + Selective Python LaMa Fallback -> 02_clean/
        rust_cli = resolve_rust_cleaner_bin(cli_path=getattr(args, "rust_cleaner", None), workspace_dir=workspace)
        if rust_cli is not None:
            clean_res = clean_images_legacy(
                input_dir=layout.raw_dir,
                output_dir=layout.clean_dir,
                aspect_ratio=aspect_ratio,
                rust_cleaner_bin=rust_cli,
                workspace_dir=workspace,
            )
            write_cleaned_stamp(layout.clean_dir, backend=clean_res["backend"], file_count=len(clean_res["files"]))
        else:
            clean_res = clean_images_v2(
                raw_dir=str(layout.raw_dir),
                out_dir=str(layout.clean_dir),
                debug=debug_flag,
                aspect_ratio=aspect_ratio,
                work_dir=str(layout.work_dir),
            )
        verify_cleaned_stamp(layout.clean_dir, raw_dir=layout.raw_dir)
        print(
            f"  [✔] Watermark clean complete ({clean_res.get('backend')}): "
            f"stage1={clean_res.get('stage1_count', '?')}, lama={clean_res.get('lama_fallback_count', 0)}, "
            f"flagged={len(clean_res.get('flagged_frames', []))}, .cleaned_ok verified."
        )

        # 3. Pre-Flight Sync, Corruption & 30fps Normalization Gate
        script_beats = story_data.get("scenes") or story_data.get("beats") or []
        norm_dir = layout.work_frames_dir / "normalized_videos"
        try:
            pf = run_preflight_checks(
                raw_dir=layout.raw_dir,
                clean_dir=layout.clean_dir,
                script_beats=script_beats,
                expected_width=width,
                expected_height=height,
                expected_fps=fps,
                normalize_videos_in_dir=norm_dir,
            )
        except PreflightError as pf_err:
            print(f"\n[!] PRE-FLIGHT GATE ABORTED:\n{pf_err}\n")
            sys.exit(1)
        print(f"  [✔] Pre-flight OK: {pf['counts']['clean_count']} media verified (1:1 match, zero blank/corrupt).")

        # Attach strictly 02_clean/ (or 30fps normalized copy in work_dir) onto beats
        clean_media = sorted(
            [p for p in layout.clean_dir.iterdir() if p.is_file() and not p.name.startswith(".")],
            key=lambda p: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)],
        )
        vid_exts = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
        if not script_beats:
            script_beats = [{"scene_index": i + 1, "narration": ""} for i in range(len(clean_media))]
            story_data["scenes"] = script_beats
        for i, beat in enumerate(script_beats):
            if i < len(clean_media):
                asset = clean_media[i]
                if asset.suffix.lower() in vid_exts:
                    norm_cand = norm_dir / asset.name
                    beat["video_path"] = str(norm_cand if norm_cand.is_file() else asset)
                else:
                    beat["image_path"] = str(asset)

        # 4. Pre-TTS Script & Pronunciation Linter
        lint_rep = lint_script_beats(script_beats, auto_fix=True)
        print(f"  [✔] {lint_rep.format_summary().splitlines()[0]}")

        if dry_run:
            print("  [*] Dry run complete — skipped TTS & FFmpeg render.")
            return

        # 5. Voiceover Synthesis + Mastering + Whisper Alignment (scratch inside <tempdir>/sf_work_<slug>/)
        aligned_scenes, vo_path, ass_path = generate_full_narration(
            scenes=script_beats,
            output_dir=layout.final_dir if export_srt else layout.work_whisper_dir,
            voice=ch_defaults["voice"],
            aspect_ratio=aspect_ratio,
            work_dir=layout.work_tts_dir,
            export_srt=export_srt,
            voiceover_out_path=layout.voiceover_wav,
            master_audio=True,
            allow_cpu=allow_cpu,
            tts_engine=ch_defaults.get("tts_engine"),
            auto_free_voicestudio=bool(getattr(args, "auto_free_voicestudio", False)),
        )
        if export_srt:
            produced_srt = layout.final_dir / "subtitles.srt"
            if produced_srt.is_file() and produced_srt != layout.final_srt:
                shutil.move(str(produced_srt), str(layout.final_srt))

        # 6. Strict Voiceover vs Whisper-Aligned Timeline Drift Gate (<= 0.15s)
        from storyforge.preflight import check_audio_timeline_sync
        sync_res = check_audio_timeline_sync(vo_path, aligned_scenes, tolerance_s=0.15)
        print(f"  [✔] Audio/timeline sync OK: drift={sync_res['drift_s']:.3f}s (<= 0.15s).")

        # Save updated script into script/story_script.json
        story_data["scenes"] = aligned_scenes
        layout.script_json.write_text(json.dumps(story_data, indent=2, default=str), encoding="utf-8")

        # 7. Render final 30fps MP4 strictly from 02_clean/
        engine = VideoEngine()
        genre_val = story_data.get("genre") or "Survival Suspense"
        bgm_path = engine.audio_manager.select_bgm_for_genre(genre_val)
        engine.build_full_video(
            scenes=aligned_scenes,
            narration_audio=vo_path,
            subtitles_ass=ass_path,
            output_mp4=layout.final_mp4,
            temp_dir=layout.work_render_dir,
            fps=fps,
            width=width,
            height=height,
            bgm_path=bgm_path,
            ambience_bed=story_data.get("ambience_bed"),
            parallax_mode=parallax_mode,
            depth_dir=layout.work_depth_dir,
            use_nvenc=not allow_cpu,
            quality_preset=quality,
            codec=codec,
            allow_cpu=allow_cpu,
        )
        verif = verify_video(layout.final_mp4)
        print(f"  [✔] Render verified: {layout.final_mp4.name} ({verif['duration']:.2f}s, {verif['width']}x{verif['height']}@{verif['fps']})")

        # 8. Optional 16:9 FB/IG cliffhanger clips + publish_pack.md
        clips = slice_cliffhanger_clips(
            master_mp4=layout.final_mp4,
            story_data=story_data,
            clips_dir=layout.clips_dir,
            channel_label=str(ch_defaults["channel"] or "main"),
            export_files=export_clips,
        )
        story_data["reels_shorts_pack"] = clips
        meta_gen = MetadataGenerator()
        pack_md = meta_gen.generate_publish_pack(
            bundle_dir=layout.root,
            story_data=story_data,
            channel=ch_defaults["channel"],
            tone=ch_defaults["tone"],
        )

        print(f"\n[✔] COMPLETE: {layout.final_mp4}")
        print(f"    Publish Pack: {pack_md}")
        if export_clips:
            print(f"    Clips ({len(clips)}): {layout.clips_dir}")
        if export_srt and layout.final_srt.is_file():
            print(f"    SRT: {layout.final_srt}")

        keep_intermediates = bool(getattr(args, "keep_intermediates", False))
        if not dry_run:
            from storyforge.output_cleaner import OutputCleanupError, clean_project_output
            try:
                clean_res = clean_project_output(
                    layout.root,
                    slug=layout.slug,
                    export_clips=export_clips,
                    keep_intermediates=keep_intermediates or keep_temp,
                    work_root=layout.work_root,
                )
                if not clean_res["skipped"]:
                    print(
                        f"  [✔] Output cleaned: {clean_res['before_mb']:.2f} MB -> {clean_res['after_mb']:.2f} MB "
                        f"(freed {clean_res['freed_mb']:.2f} MB, {len(clean_res['removed'])} item(s) removed)"
                    )
            except OutputCleanupError as clean_err:
                print(f"  [!] {clean_err}")
                sys.exit(1)
    finally:
        if not dry_run:
            removed = layout.cleanup_work_dir(keep_temp=keep_temp)
            if removed:
                print(f"  [✔] Auto-deleted scratch dir: {layout.work_dir}")
            elif keep_temp:
                print(f"  [*] Retained scratch dir (--keep-temp): {layout.work_dir}")


def cmd_compile(args):
    """Compile multiple part bundles seamlessly into a recap-free Full Movie with chapter cards."""
    from storyforge.compiler import compile_movie
    from storyforge.vram_guard import GpuGuardError, require_gpu

    allow_cpu = bool(getattr(args, "allow_cpu", False))
    quality = str(getattr(args, "quality", "high") or "high")
    codec = str(getattr(args, "codec", "hevc") or "hevc")
    try:
        require_gpu("compile", allow_cpu=allow_cpu)
    except GpuGuardError as gpu_err:
        print(f"\n{gpu_err}\n")
        sys.exit(1)

    workspace = Path(args.workspace or Path.cwd()).resolve()
    res = compile_movie(
        movie_slug=args.movie_slug,
        part_slugs=args.parts,
        channel=args.channel or "main",
        keep_recaps=bool(getattr(args, "keep_recaps", False)),
        keep_temp=bool(getattr(args, "keep_temp", False)),
        export_clips=bool(getattr(args, "export_clips", False)),
        stinger_duration_s=float(getattr(args, "stinger_duration", 2.0)),
        workspace_dir=workspace,
        quality=quality,
        codec=codec,
        allow_cpu=allow_cpu,
    )
    print(f"\n[✔] COMPILATION COMPLETE: {res['mp4_path']}")
    print(f"    Duration: {res['total_duration_s']:.2f}s | Stripped recap beats: {res['stripped_recap_beats']}")
    print(f"    Publish Pack: {res['publish_pack_path']}")
    for ch in res["chapters"]:
        print(f"      {ch['timestamp']} {ch['title']}")
    if getattr(args, "export_clips", False):
        print(f"    Exported {len(res['clips'])} clip(s) into final/clips/")


def cmd_compress(args):
    """GPU-compress an MP4 via tuned RTX 3050 NVENC while copying audio untouched."""
    from storyforge.compiler import compress_video
    from storyforge.vram_guard import GpuGuardError

    codec = str(getattr(args, "codec", "hevc") or "hevc")
    cq = getattr(args, "cq", None)
    quality = str(getattr(args, "quality", "high") or "high")
    in_place = bool(getattr(args, "in_place", False))
    input_path = Path(args.input_mp4).expanduser().resolve()
    out_path = Path(args.output).expanduser().resolve() if getattr(args, "output", None) else None

    try:
        res = compress_video(
            input_mp4=input_path,
            output_mp4=out_path,
            codec=codec,
            cq=cq,
            quality=quality,
            in_place=in_place,
        )
    except (GpuGuardError, ValueError, FileNotFoundError, RuntimeError) as err:
        print(f"\n[ERROR] {err}\n")
        sys.exit(1)

    print(
        f"[✔] {res['encoder']} -> {res['output_mp4']}\n"
        f"    {res['before_mb']:.2f} MB -> {res['after_mb']:.2f} MB ({res['saved_pct']:.1f}% saved) | "
        f"{res['duration_s']:.2f}s | {res['frames']} frames | audio=copy"
    )


def cmd_clean_output(args):
    """Run strict post-render output whitelist cleanup on an existing project folder."""
    from storyforge.output_cleaner import OutputCleanupError, clean_project_output

    workspace = Path(args.workspace or Path.cwd()).resolve()
    raw_slug = str(args.slug).strip()
    candidate = Path(raw_slug)
    project_dir = candidate.resolve() if candidate.is_dir() else (workspace / "output" / raw_slug).resolve()
    export_clips = True if getattr(args, "export_clips", False) else None
    dry_run = bool(getattr(args, "dry_run", False))

    try:
        res = clean_project_output(
            project_dir=project_dir,
            slug=project_dir.name,
            export_clips=export_clips,
            dry_run=dry_run,
        )
    except OutputCleanupError as err:
        print(f"\n[ERROR] {err}\n")
        sys.exit(1)

    mode = "DRY-RUN" if dry_run else "CLEANED"
    print(
        f"[✔] {mode}: {res['project_dir']}\n"
        f"    {res['before_mb']:.2f} MB -> {res['after_mb']:.2f} MB (freed {res['freed_mb']:.2f} MB)\n"
        f"    Kept ({len(res['kept'])}): {', '.join(res['kept'])}\n"
        f"    Removed ({len(res['removed'])}): {', '.join(res['removed']) if res['removed'] else 'none'}"
    )


def cmd_patch(args):
    """Hot-swap a single scene image, clean watermark, re-render clip, and remux final video."""
    import time
    start_t = time.time()
    workspace = Path(args.workspace or Path.cwd()).resolve()
    slug_str = args.project_slug.strip()

    # 1. Resolve project bundle dir
    p_path = Path(slug_str)
    if p_path.is_dir():
        bundle_dir = p_path.resolve()
    else:
        bundle_dir = (workspace / "output" / slug_str).resolve()
        if not bundle_dir.is_dir():
            candidates = [p for p in (workspace / "output").glob("*") if p.is_dir() and slug_str.lower() in p.name.lower()]
            if candidates:
                bundle_dir = candidates[0]
            else:
                print(f"[!] Error: Project bundle directory not found for '{slug_str}' in {workspace / 'output'}")
                sys.exit(1)

    print(f"\n[*] PATCH IN PLACE: Project '{bundle_dir.name}'")
    print(f"    Bundle directory: {bundle_dir}")

    # 2. Validate replacement image
    new_image_src = Path(args.image).resolve()
    if not new_image_src.is_file():
        print(f"[!] Error: Replacement image not found: {new_image_src}")
        sys.exit(1)

    # 3. Load story script
    script_file = bundle_dir / "story_script.json"
    beats_file = bundle_dir / "storyboard_beats.json"
    story_data = {}
    if script_file.is_file():
        with open(script_file, "r", encoding="utf-8") as f:
            story_data = json.load(f)
    elif beats_file.is_file():
        with open(beats_file, "r", encoding="utf-8") as f:
            story_data = json.load(f)

    scenes = story_data.get("scenes") or story_data.get("beats") or []
    beat_num = args.beat
    if scenes and (beat_num < 1 or beat_num > len(scenes)):
        print(f"[!] Error: Beat {beat_num} out of range (1..{len(scenes)})")
        sys.exit(1)

    scene_data = scenes[beat_num - 1] if scenes else {}
    print(f"    Target beat: #{beat_num} (Narration: \"{scene_data.get('narration', '')[:50]}...\")")

    # 4. Copy new image into images/
    images_dir = bundle_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    images_clean_dir = bundle_dir / "images_clean"
    images_clean_dir.mkdir(parents=True, exist_ok=True)

    dest_img_name = f"scene_{beat_num:02d}{new_image_src.suffix}"
    dest_raw = images_dir / dest_img_name
    shutil.copy2(new_image_src, dest_raw)
    print(f"  [✔] Copied replacement image to {dest_raw.name}")

    # 5. Clean watermark using pluggable Rust hook or parallel Python fallback
    from storyforge.flow_clean import clean_images
    clean_img_path = images_clean_dir / f"scene_{beat_num:02d}{new_image_src.suffix}"
    if not clean_img_path.parent.is_dir():
        clean_img_path = images_dir / dest_img_name

    patch_stage_in = bundle_dir / "temp_patch_in"
    patch_stage_out = bundle_dir / "temp_patch_out"
    shutil.rmtree(patch_stage_in, ignore_errors=True)
    shutil.rmtree(patch_stage_out, ignore_errors=True)
    patch_stage_in.mkdir(parents=True, exist_ok=True)
    patch_stage_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dest_raw, patch_stage_in / dest_raw.name)
    patch_ar = "9:16" if ("9x16" in bundle_dir.name.lower() or story_data.get("aspect_ratio") == "9:16") else "16:9"
    try:
        clean_res = clean_images(
            input_dir=patch_stage_in,
            output_dir=patch_stage_out,
            aspect_ratio=patch_ar,
            rust_cleaner_bin=getattr(args, "rust_cleaner", None),
            workspace_dir=workspace,
            max_workers=1,
        )
        if clean_res["files"]:
            shutil.copy2(clean_res["files"][0], clean_img_path)
            print(f"  [✔] Watermark cleaning complete ({clean_res['backend']}).")
        else:
            shutil.copy2(dest_raw, clean_img_path)
    except Exception as err:
        print(f"  [!] Watermark cleaning fallback (copy raw): {err}")
        shutil.copy2(dest_raw, clean_img_path)
    finally:
        shutil.rmtree(patch_stage_in, ignore_errors=True)
        shutil.rmtree(patch_stage_out, ignore_errors=True)

    if scenes:
        scene_data["image_path"] = str(clean_img_path)

    # 6. Re-render ONLY clip N
    from storyforge.audio_manager import AudioManager
    from storyforge.video_engine import VideoEngine

    clips_dir = bundle_dir / "video" / "beat_clips"
    if not clips_dir.is_dir():
        clips_dir = bundle_dir / "temp" / "render"
    if not clips_dir.is_dir():
        clips_dir.mkdir(parents=True, exist_ok=True)

    clip_file = clips_dir / f"clip_{beat_num:02d}.mp4"

    duration = scene_data.get("duration")
    if duration is None or duration <= 0:
        audio_beat = bundle_dir / "audio" / f"padded_beat_{beat_num:02d}.wav"
        if audio_beat.is_file():
            try:
                res = subprocess.run([
                    "ffprobe", "-v", "error", "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1", str(audio_beat)
                ], capture_output=True, text=True, check=True)
                duration = float(res.stdout.strip())
            except Exception:
                duration = 2.0
        elif clip_file.is_file():
            try:
                res = subprocess.run([
                    "ffprobe", "-v", "error", "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1", str(clip_file)
                ], capture_output=True, text=True, check=True)
                duration = float(res.stdout.strip())
            except Exception:
                duration = 2.0
        else:
            duration = 2.0

    print(f"  [*] Re-rendering clip #{beat_num} (duration: {duration:.2f}s)...")
    video_engine = VideoEngine(AudioManager())
    video_engine.render_scene_clip(
        image_path=clean_img_path,
        duration=duration,
        out_clip=clip_file,
        movement=scene_data.get("camera_movement", "zoom_in"),
        fps=30,
        width=1080 if "9x16" in bundle_dir.name.lower() or story_data.get("aspect_ratio") == "9:16" else 1920,
        height=1920 if "9x16" in bundle_dir.name.lower() or story_data.get("aspect_ratio") == "9:16" else 1080,
        emotion=scene_data.get("emotion"),
        shot_type=scene_data.get("shot_type"),
        subject_position=scene_data.get("subject_position"),
        transition_in=scene_data.get("transition_in"),
        transition_out=scene_data.get("transition_out"),
        style_preset=scene_data.get("style_preset", "dark_cinematic"),
    )
    print(f"  [✔] Re-rendered clip {clip_file.name}")

    # 7. Remux final video
    all_clips = sorted(clips_dir.glob("clip_*.mp4"), key=lambda p: int(re.search(r'\d+', p.name).group()) if re.search(r'\d+', p.name) else 0)
    if not all_clips:
        print("[!] Error: No clips found to concatenate.")
        sys.exit(1)

    concat_txt = bundle_dir / "video" / "concat_clips.txt"
    if not concat_txt.parent.is_dir():
        concat_txt = clips_dir.parent / "concat_clips.txt"
    with open(concat_txt, "w", encoding="utf-8") as f:
        for c in all_clips:
            f.write(f"file '{c.resolve()}'\n")

    master_audio = bundle_dir / "audio" / "master_audio_track.wav"
    if not master_audio.is_file():
        master_audio = bundle_dir / "audio" / "full_narration_timed.wav"

    subs_ass = bundle_dir / "subtitles" / "subtitles.ass"
    if not subs_ass.is_file():
        subs_ass = bundle_dir / "subtitles.ass"

    mp4_candidates = [p for p in bundle_dir.glob("*.mp4") if not p.name.startswith("temp_") and not p.name.startswith("concatenated_")]
    final_mp4 = mp4_candidates[0] if mp4_candidates else bundle_dir / f"{bundle_dir.name}.mp4"

    print("  [*] Remuxing master video with stream-copied concat & audio track...")
    temp_concat_video = bundle_dir / "video" / "video_track_no_audio.mp4"
    if not temp_concat_video.parent.is_dir():
        temp_concat_video = clips_dir.parent / "video_track_no_audio.mp4"

    subprocess.run([
        "ffmpeg", "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", str(concat_txt),
        "-c", "copy",
        str(temp_concat_video)
    ], check=True, capture_output=True)

    remux_cmd = [
        "ffmpeg", "-y",
        "-i", str(temp_concat_video),
    ]
    if master_audio.is_file():
        remux_cmd.extend(["-i", str(master_audio)])
    else:
        remux_cmd.extend(["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"])

    from storyforge.vram_guard import build_audio_encode_args, build_video_encode_args

    patch_allow_cpu = bool(getattr(args, "allow_cpu", False))
    patch_quality = str(getattr(args, "quality", "high") or "high")

    if subs_ass.is_file():
        remux_cmd.extend([
            "-vf", f"ass={subs_ass.resolve()}",
            *build_video_encode_args(quality=patch_quality, fps=30, allow_cpu=patch_allow_cpu),
            *build_audio_encode_args(bitrate="128k", sample_rate=48000, channels=2),
            "-shortest",
            str(final_mp4)
        ])
    else:
        remux_cmd.extend([
            "-c:v", "copy",
            *build_audio_encode_args(bitrate="128k", sample_rate=48000, channels=2),
            "-shortest",
            str(final_mp4)
        ])

    subprocess.run(remux_cmd, check=True, capture_output=True)

    # 8. Update publish_pack.md
    from storyforge.metadata_generator import MetadataGenerator
    pack_path = MetadataGenerator().generate_publish_pack(bundle_dir, story_data)

    elapsed = time.time() - start_t
    print("\n" + "=" * 60)
    print(f"🎉 PATCH COMPLETE in {elapsed:.2f}s!")
    print(f"📁 Master Video: {final_mp4.resolve()}")
    print(f"📄 Publish Pack: {pack_path.resolve()}")
    print("=" * 60 + "\n")


def cmd_settings(args):
    """Inspect or update StoryForge configuration settings."""
    from storyforge.settings import load_settings, set_setting, set_auto_thumbnail_enabled

    workspace = Path(args.workspace or Path.cwd()).resolve()
    if getattr(args, "enable_auto_thumbnail", False):
        set_auto_thumbnail_enabled(True, workspace_dir=workspace)
        print("[✔] Automatic Flow AI thumbnail generation ENABLED.")
    elif getattr(args, "disable_auto_thumbnail", False):
        set_auto_thumbnail_enabled(False, workspace_dir=workspace)
        print("[✔] Automatic Flow AI thumbnail generation DISABLED.")

    if getattr(args, "set", None):
        for item in args.set:
            if "=" in item:
                k, v = item.split("=", 1)
                if v.lower() == "true":
                    val = True
                elif v.lower() == "false":
                    val = False
                elif v.isdigit():
                    val = int(v)
                else:
                    val = v
                set_setting(k.strip(), val, workspace_dir=workspace)
                print(f"[✔] Setting updated: {k.strip()} = {val}")

    cur = load_settings(workspace_dir=workspace)
    print("\n=== STORYFORGE SETTINGS ===")
    for k, v in cur.items():
        print(f"  {k}: {v}")
    print("===========================\n")


def cmd_caption(args):
    """Preview, edit, or copy ready-to-post social media captions for YouTube Shorts and Instagram Reels."""
    base_dir = Path(__file__).resolve().parent.parent
    workspace = Path(args.workspace).resolve() if args.workspace else base_dir
    output_dir = workspace / "output"

    target_bundle = None
    if args.target:
        p = Path(args.target)
        if p.is_dir() and (p / "story_script.json").exists():
            target_bundle = p
        elif (output_dir / args.target).is_dir():
            target_bundle = output_dir / args.target
        else:
            # Match by glob pattern
            matches = list(output_dir.glob(f"*{args.target}*"))
            bundle_matches = [m for m in matches if m.is_dir() and ((m / "story_script.json").exists() or (m / "social_caption.json").exists())]
            if bundle_matches:
                target_bundle = sorted(bundle_matches, key=lambda x: x.stat().st_mtime, reverse=True)[0]

    if not target_bundle:
        # Find latest completed bundle
        candidates = [p for p in output_dir.iterdir() if p.is_dir() and ((p / "story_script.json").exists() or (p / "social_caption.json").exists())]
        if candidates:
            target_bundle = sorted(candidates, key=lambda x: x.stat().st_mtime, reverse=True)[0]

    if not target_bundle or not target_bundle.exists():
        print("Error: No story video bundle found. Generate a video first or specify bundle path.")
        sys.exit(1)

    caption_json_path = target_bundle / "social_caption.json"
    caption_txt_path = target_bundle / "social_caption.txt"
    caption_html_path = target_bundle / "caption_card.html"

    caption_gen = CaptionGenerator(workspace)

    # Load or generate caption
    caption_obj = None
    if caption_json_path.exists() and not args.regenerate:
        try:
            with open(caption_json_path, "r", encoding="utf-8") as f:
                cdata = json.load(f)
            caption_obj = SocialCaption(
                title=cdata.get("title", target_bundle.name),
                header=cdata.get("header", ""),
                description=cdata.get("description", ""),
                episode_info=cdata.get("episode_info"),
                engagement_question=cdata.get("engagement_question", ""),
                hashtags=cdata.get("hashtags", []),
                platform=args.platform,
                genre=cdata.get("genre", "Suspense"),
            )
        except Exception:
            pass

    if not caption_obj:
        # Generate from story_script.json or story_summary.txt
        script_file = target_bundle / "story_script.json"
        if script_file.exists():
            with open(script_file, "r", encoding="utf-8") as f:
                sdata = json.load(f)
        else:
            sdata = {"title": target_bundle.name, "genre": "Suspense", "summary": ""}
        caption_obj = caption_gen.generate_caption(
            sdata,
            platform=args.platform,
            channel=getattr(args, "channel", None),
            tone=getattr(args, "tone", None),
        )
        caption_gen.save_caption_bundle(caption_obj, target_bundle)

    current_platform = args.platform

    # If --browser requested, open HTML widget immediately
    if args.browser:
        if shutil.which("xdg-open"):
            subprocess.run(["xdg-open", str(caption_html_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"[✔] Opened Interactive Caption Card in browser: {caption_html_path}")
            return
        else:
            print(f"HTML Widget: file://{caption_html_path.resolve()}")

    # If --edit requested
    if args.edit:
        editor = os.environ.get("EDITOR", "nano" if shutil.which("nano") else None)
        if editor:
            subprocess.run([editor, str(caption_txt_path)])
            print(f"[✔] Saved edits to {caption_txt_path}")
            return
        else:
            print("\nEnter new suspenseful description (leave empty to keep current):")
            new_desc = input("> ").strip()
            if new_desc:
                caption_obj.description = new_desc
                caption_gen.save_caption_bundle(caption_obj, target_bundle)
                print("[✔] Caption updated and saved.")

    # If --copy requested, copy to clipboard and exit
    if args.copy:
        text_to_copy = caption_obj.format_text(current_platform)
        ok = copy_to_clipboard(text_to_copy)
        if ok:
            print(f"[✔] Copied {current_platform.replace('_', ' ').title()} caption to clipboard!")
        else:
            print("Note: Could not access clipboard directly. Copied text is below:\n")
            print(text_to_copy)
        return

    # Interactive display & menu
    def display_preview(plat: str):
        text = caption_obj.format_text(plat)
        plat_label = "YouTube Shorts" if "youtube" in plat else "Instagram Reels"
        words = len(text.split())
        chars = len(text)
        print("\n" + "=" * 65)
        print(f"  READY-TO-POST SOCIAL MEDIA CAPTION [{plat_label.upper()}]")
        print("=" * 65)
        print(text)
        print("-" * 65)
        print(f"Stats: {chars} chars | {words} words | Target: {target_bundle.name}")
        print(f"Files: {caption_txt_path.name} & {caption_html_path.name}")
        print("=" * 65)

    display_preview(current_platform)

    # Interactive prompt if running in interactive terminal
    if sys.stdin.isatty():
        while True:
            prompt = "\n[c] Copy to Clipboard | [e] Edit | [t] Toggle Platform | [o] Open Web UI | [q] Done: "
            try:
                choice = input(prompt).strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if choice == "c":
                text = caption_obj.format_text(current_platform)
                ok = copy_to_clipboard(text)
                if ok:
                    print(f"  [✔] Copied {current_platform.replace('_', ' ').title()} caption to clipboard!")
                else:
                    print("  [!] Clipboard command failed. Please copy text from above.")
            elif choice == "t":
                current_platform = "instagram_reels" if "youtube" in current_platform else "youtube_shorts"
                caption_obj.platform = current_platform
                display_preview(current_platform)
            elif choice == "e":
                print("Enter new description (2-3 short, engaging sentences):")
                try:
                    new_desc = input("> ").strip()
                    if new_desc:
                        caption_obj.description = new_desc
                        caption_gen.save_caption_bundle(caption_obj, target_bundle)
                        print("  [✔] Saved updated caption!")
                        display_preview(current_platform)
                except (EOFError, KeyboardInterrupt):
                    pass
            elif choice == "o":
                if shutil.which("xdg-open"):
                    subprocess.run(["xdg-open", str(caption_html_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    print(f"  [✔] Opened in browser: {caption_html_path.name}")
                else:
                    print(f"  Card URL: file://{caption_html_path.resolve()}")
            elif choice in ("q", ""):
                break


def cmd_voice_setup(args):
    """Prepare GPT-SoVITS reference clips, generate missing transcripts, and update profiles.json."""
    from storyforge.voice_prep import prepare_voice

    entries = getattr(args, "add", None) or []
    if not entries:
        print("Error: Provide at least one --add <name>=<path> entry.")
        sys.exit(1)

    default_name = getattr(args, "default", None)
    allow_cpu = bool(getattr(args, "allow_cpu", False))
    register = not bool(getattr(args, "no_register", False))
    language = str(getattr(args, "language", "en") or "en")

    results = []
    for idx, raw in enumerate(entries):
        if "=" not in raw:
            print(f"Error: Invalid --add format '{raw}'. Expected <name>=<path>.")
            sys.exit(1)
        name, path_str = raw.split("=", 1)
        name = name.strip()
        path_str = path_str.strip()
        make_def = (idx == 0 and not default_name) or (
            default_name is not None and name.lower().replace(" ", "_") == default_name.lower().replace(" ", "_")
        )
        res = prepare_voice(
            name=name,
            source_path=path_str,
            make_default=make_def,
            register=register,
            allow_cpu=allow_cpu,
            language=language,
        )
        results.append(res)
        win = res["window"]
        print(
            f"[✔] Prepared '{res['name']}': {res['duration_s']:.2f}s "
            f"(sliced={win['sliced']}, {win['start_s']:.2f}s->{win['end_s']:.2f}s) | "
            f"transcript={res['transcript_source']}"
        )
        print(f"    WAV:  {res['profile']['ref_audio']}")
        print(f"    TEXT: {res['profile']['ref_text']}")

    if results:
        print(f"\n[✔] Registry updated: {results[-1]['profiles_path']}")


def cmd_voice_list(args):
    """Print configured voice profiles, reference durations, and transcripts."""
    from storyforge.voice_prep import get_audio_duration, load_voice_profiles

    reg = load_voice_profiles()
    default_voice = reg.get("default_voice")
    profiles = reg.get("profiles") or {}
    if not profiles:
        print("\n[*] No voice profiles configured in assets/voices/profiles.json.\n")
        return

    print("\n=== STORYFORGE VOICE PROFILES ===")
    print(f"Default Voice: {default_voice}")
    for name, prof in profiles.items():
        if not isinstance(prof, dict):
            continue
        marker = " [DEFAULT]" if name == default_voice else ""
        ref_audio = str(prof.get("ref_audio") or "")
        dur_str = "n/a"
        if ref_audio and Path(ref_audio).is_file():
            try:
                dur_str = f"{get_audio_duration(ref_audio):.2f}s"
            except Exception:
                dur_str = "err"
        print(f"  - {name}{marker} | engine={prof.get('engine')} | model={prof.get('model')} | dur={dur_str}")
        if ref_audio:
            print(f"      ref_audio: {ref_audio}")
        if prof.get("ref_text"):
            print(f"      ref_text:  {prof['ref_text']}")
    print("=================================\n")


def cmd_voice_test(args):
    """Synthesize realistic 10–15s narration test WAV(s) to <tempdir>/sf_voice_test_<name>.wav."""
    from storyforge.voice_prep import GPTSoVITSClient, load_voice_profiles, synthesize_voice_test
    from storyforge.vram_guard import unload_tts_and_guard_vram

    target = str(getattr(args, "voice", "all") or "all").strip()
    allow_cpu = bool(getattr(args, "allow_cpu", False))
    auto_free = bool(getattr(args, "auto_free_voicestudio", False))
    reg = load_voice_profiles()
    profiles = reg.get("profiles") or {}

    if target.lower() == "all":
        names = [
            k for k, v in profiles.items()
            if isinstance(v, dict) and str(v.get("engine") or "").lower() == "gpt-sovits"
        ]
    else:
        names = [target]

    if not names:
        print("Error: No matching GPT-SoVITS voice profiles found in assets/voices/profiles.json.")
        sys.exit(1)

    client = GPTSoVITSClient()
    started_by_us = False
    if not client.is_available(timeout=1.5):
        if not client.ensure_running():
            print(
                f"Error: GPT-SoVITS server not reachable at {client.base_url}. "
                "Start it with: .venv/bin/python -m storyforge.cli voice-server start"
            )
            sys.exit(1)
        started_by_us = True

    try:
        for name in names:
            res = synthesize_voice_test(name, client=client)
            print(f"[✔] Voice test '{res['name']}': {res['output_wav']} ({res['duration_s']:.2f}s)")
    finally:
        unload_tts_and_guard_vram(
            stage_name="gptsovits",
            unload_fn=client.unload_model if (started_by_us or auto_free) else None,
            stop_workers_fn=client.force_stop_workers,
            auto_free_voicestudio=True if started_by_us else auto_free,
            allow_cpu=allow_cpu,
        )


def cmd_voice_server(args):
    """Start, stop, or check status of the local GPT-SoVITS api_v2.py server (127.0.0.1:9880)."""
    from storyforge.voice_prep import GPTSoVITSClient
    from storyforge.vram_guard import query_free_vram_mb, unload_gpu_stage

    action = str(getattr(args, "server_action", "status") or "status").lower()
    client = GPTSoVITSClient()

    if action == "start":
        if client.is_available(timeout=1.5):
            print(f"[✔] GPT-SoVITS already running at {client.base_url}")
        elif client.ensure_running():
            print(f"[✔] GPT-SoVITS started at {client.base_url}")
        else:
            print(f"[!] Failed to start GPT-SoVITS at {client.base_url}")
            sys.exit(1)
        free_mb, total_mb = query_free_vram_mb()
        if free_mb is not None:
            print(f"    VRAM free: {free_mb} / {total_mb} MiB")
    elif action == "stop":
        stopped = client.unload_model(timeout=5.0)
        if not stopped:
            stopped = client.force_stop_workers(timeout=4.0)
        unload_gpu_stage("gptsovits")
        free_mb, total_mb = query_free_vram_mb()
        vram_str = f" | VRAM free: {free_mb} / {total_mb} MiB" if free_mb is not None else ""
        if stopped:
            print(f"[✔] GPT-SoVITS stopped{vram_str}")
        else:
            print(f"[!] GPT-SoVITS may still be running{vram_str}")
            sys.exit(1)
    else:
        alive = client.is_available(timeout=1.5)
        free_mb, total_mb = query_free_vram_mb()
        vram_str = f" | VRAM free: {free_mb} / {total_mb} MiB" if free_mb is not None else ""
        print(f"GPT-SoVITS ({client.base_url}): {'RUNNING' if alive else 'STOPPED'}{vram_str}")


def _add_gpu_flags(sub_parser: argparse.ArgumentParser) -> None:
    sub_parser.add_argument(
        "--quality",
        choices=["draft", "high", "max"],
        default="high",
        help="NVENC encode preset: draft (p3/cq30), high (p5/cq25 hevc or cq23 h264, default), max (p7)",
    )
    sub_parser.add_argument(
        "--codec",
        choices=["hevc", "h264"],
        default="hevc",
        help="NVENC video codec: hevc (default, 5G-friendly hvc1) or h264 (universal fallback)",
    )
    sub_parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Explicitly bypass strict GPU-only guard and allow CPU fallback (libx264/CPU Whisper)",
    )
    sub_parser.add_argument(
        "--low-cpu",
        action="store_true",
        help="Cap CPU threads to 2 (default: 4) for lower thermals and background load",
    )
    sub_parser.add_argument(
        "--render-batch",
        type=int,
        default=None,
        help="CUDA compositor mini-batch size (default: 8, auto-scaled to 4 if free VRAM < 3.0 GB)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="storyforge",
        description="StoryForge: Story Engine and automated video production for vertical YouTube Shorts.",
    )
    _add_gpu_flags(parser)
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # 'plan' subcommand (Feature 2 & 5)
    plan_parser = subparsers.add_parser("plan", help="Create a Story Plan for user approval without generating images")
    plan_parser.add_argument("title", type=str, nargs="?", default="The 30th Floor Lockdown", help="Story title or concept")
    plan_parser.add_argument("--genre", "-g", type=str, default="Psychological Suspense", help="Story genre")
    plan_parser.add_argument("--out", "-o", type=str, default=None, help="Save plan JSON path")
    plan_parser.add_argument("--workspace", "-w", type=str, default=None, help="Workspace directory")
    plan_parser.set_defaults(func=cmd_plan)

    # 'adapt' subcommand (Feature 1B)
    adapt_parser = subparsers.add_parser("adapt", help="Adapt a script text or .txt file into a Story Plan")
    adapt_parser.add_argument("script", type=str, help="Script text or path to .txt file")
    adapt_parser.add_argument("--mode", "-m", choices=["faithful", "creative"], default="faithful", help="faithful: preserve dialogue/plot; creative: tighten hook/twist")
    adapt_parser.add_argument("--title", "-t", type=str, default=None, help="Story title")
    adapt_parser.add_argument("--genre", "-g", type=str, default="Suspense", help="Story genre")
    adapt_parser.add_argument("--out", "-o", type=str, default=None, help="Save plan JSON path")
    adapt_parser.add_argument("--workspace", "-w", type=str, default=None, help="Workspace directory")
    adapt_parser.set_defaults(func=cmd_adapt)

    # 'series' subcommand (Feature 3)
    series_parser = subparsers.add_parser("series", help="Manage episodic series and persistent story bibles")
    series_sub = series_parser.add_subparsers(dest="series_sub", help="Series actions: create, plan, list, show")

    s_create = series_sub.add_parser("create", help="Create a new episodic series bible")
    s_create.add_argument("title", type=str, help="Series title")
    s_create.add_argument("--premise", "-p", type=str, required=True, help="Overarching premise / logline")
    s_create.add_argument("--genre", "-g", type=str, default="Psychological Suspense", help="Series genre")
    s_create.add_argument("--workspace", "-w", type=str, default=None)

    s_plan = series_sub.add_parser("plan", help="Plan a multi-episode series arc with Episode 3 turning point")
    s_plan.add_argument("title", type=str, help="Series title")
    s_plan.add_argument("--episodes", "-n", type=int, default=3, help="Number of episodes to plan (default: 3)")
    s_plan.add_argument("--workspace", "-w", type=str, default=None)

    s_list = series_sub.add_parser("list", help="List all registered episodic series")
    s_list.add_argument("--workspace", "-w", type=str, default=None)

    s_show = series_sub.add_parser("show", help="Show persistent story bible for a series")
    s_show.add_argument("title", type=str, help="Series title")
    s_show.add_argument("--workspace", "-w", type=str, default=None)

    series_parser.set_defaults(func=cmd_series)

    # 'script' subcommand (Story Authoring & Handoff)
    script_parser = subparsers.add_parser("script", help="Author, validate, and inspect pre-authored story scripts")
    script_sub = script_parser.add_subparsers(dest="script_action", help="Script action: validate, list, new")

    sc_val = script_sub.add_parser("validate", help="Validate a script file before production")
    sc_val.add_argument("path", type=str, help="Path to script file (.json, .md, or .txt)")
    sc_val.add_argument("--workspace", "-w", type=str, default=None)

    sc_list = script_sub.add_parser("list", help="List all registered script versions in workspace")
    sc_list.add_argument("--workspace", "-w", type=str, default=None)

    sc_new = script_sub.add_parser("new", help="Create a new starter script with revision tracking")
    sc_new.add_argument("title", type=str, help="Story title")
    sc_new.add_argument("--genre", "-g", type=str, default="Survival Suspense", help="Story genre")
    sc_new.add_argument("--style", "-s", type=str, default="earthy_explainer", help="Art style preset")
    sc_new.add_argument("--aspect-ratio", "-a", choices=["9:16", "16:9"], default=None, help="Aspect ratio (defaults to channel preset or 9:16)")
    sc_new.add_argument("--channel", choices=["shorts_9_16", "longform_30m", "feelgood_15m", "main", "shorts"], default=None, help="Channel profile preset (shorts_9_16/shorts, longform_30m, feelgood_15m/main)")
    sc_new.add_argument("--tone", choices=["standard", "feelgood"], default="standard", help="Story & packaging tone preset (default: standard; use feelgood for 10-15m uplifting 16:9 on main)")
    sc_new.add_argument("--format", "-f", choices=["json", "md"], default="json", help="File format")
    sc_new.add_argument("--workspace", "-w", type=str, default=None)

    script_parser.set_defaults(func=cmd_script)

    # 'auto' subcommand
    auto_parser = subparsers.add_parser("auto", help="Auto-Story mode: generates an original short story and finished MP4")
    auto_parser.add_argument("--genre", "-g", type=str, default=None, help="Story genre")
    auto_parser.add_argument("--workspace", "-w", type=str, default=None, help="Workspace directory")
    auto_parser.add_argument("--voice", "-v", type=str, default="en-US-AndrewMultilingualNeural", help="Narrator voice (Edge-TTS, Kokoro, ElevenLabs, or voicestudio:<profile>)")
    auto_parser.add_argument("--voice-option", choices=["A", "B", "C", "a", "b", "c"], default="A", help="Select auditioned voice option (A: Natural [Permanent Narrator — Recommended], B: Suspenseful, C: Serious)")
    auto_parser.add_argument("--style", "-s", type=str, choices=["dark_cinematic", "survival_explainer", "earthy_explainer"], default="dark_cinematic", help="Visual art style preset (dark_cinematic, earthy_explainer)")
    auto_parser.add_argument("--rate", type=str, default="+0%", help="TTS speaking rate")
    auto_parser.add_argument("--pitch", type=str, default="-2Hz", help="TTS pitch")
    auto_parser.add_argument("--story-fallback", choices=["local", "gemini", "none"], default="local", help="Fallback engine if no script provided (default: local, zero API cost)")
    auto_parser.add_argument("--allow-local-fallback", action="store_true", help="Permit falling back to local procedural engine if Gemini API fails")
    auto_parser.add_argument("--auto-approve", action="store_true", help="Automatically proceed through all 3 gates without interactive prompts")
    auto_parser.set_defaults(func=cmd_auto)

    # 'run' subcommand
    run_parser = subparsers.add_parser("run", help="Generate finished short from story script, title, or approved plan")
    run_parser.add_argument("title", type=str, nargs="?", default=None, help="Story title (e.g. 'The 30th Floor')")
    run_parser.add_argument("--script", "-sc", type=str, default=None, help="Path to pre-authored story script (.json or .md/.txt)")
    run_parser.add_argument("--plan", "-p", type=str, default=None, help="Path to pre-approved plan JSON")
    run_parser.add_argument("--workspace", "-w", type=str, default=None, help="Workspace directory")
    run_parser.add_argument("--voice", "-v", type=str, default=None, help="Narrator voice (Edge-TTS, Kokoro, ElevenLabs, or voicestudio:<profile>)")
    run_parser.add_argument("--voice-option", choices=["A", "B", "C", "a", "b", "c"], default=None, help="Select auditioned voice option (A: Natural [Permanent Narrator — Recommended], B: Suspenseful, C: Serious)")
    run_parser.add_argument("--style", "-s", type=str, choices=["dark_cinematic", "survival_explainer", "earthy_explainer"], default="dark_cinematic", help="Visual art style preset (dark_cinematic, earthy_explainer)")
    run_parser.add_argument("--rate", type=str, default="+0%", help="TTS speaking rate")
    run_parser.add_argument("--pitch", type=str, default="-2Hz", help="TTS pitch")
    run_parser.add_argument("--aspect-ratio", "-a", choices=["16:9", "9:16"], default=None, help="Video aspect ratio: 16:9 (horizontal master) or 9:16 (vertical short)")
    run_parser.add_argument("--channel", choices=["shorts_9_16", "longform_30m", "feelgood_15m", "main", "shorts"], default=None, help="Channel profile preset (shorts_9_16/shorts, longform_30m, feelgood_15m/main)")
    run_parser.add_argument("--tone", choices=["standard", "feelgood"], default="standard", help="Story & packaging tone preset (default: standard; use feelgood for 10-15m uplifting 16:9 on main)")
    run_parser.add_argument("--flow-video", action="store_true", help="Generate full scene video clips via Google Flow Video instead of still images")
    run_parser.add_argument("--model", "-m", type=str, default="omni-flash", choices=["omni-flash", "veo-3.1-lite", "veo-3.1-fast", "veo-3.1-quality"], help="Flow video generation model")
    run_parser.add_argument("--dry-run", action="store_true", help="Simulate Flow image/video generation without consuming credits")
    run_parser.add_argument("--story-fallback", choices=["local", "gemini", "none"], default="local", help="Fallback engine if no script provided (default: local, zero API cost)")
    run_parser.add_argument("--allow-local-fallback", action="store_true", help="Permit falling back to local procedural engine if Gemini API fails")
    run_parser.add_argument("--auto-approve", action="store_true", help="Automatically proceed through all 3 gates without interactive prompts")
    run_parser.set_defaults(func=cmd_run)

    # 'flow-video' subcommand
    flow_video_parser = subparsers.add_parser("flow-video", help="Generate scene video clips via Google Flow with character continuity")
    flow_video_parser.add_argument("--script", "-sc", type=str, required=True, help="Path to story script file (.json or .md)")
    flow_video_parser.add_argument("--aspect-ratio", "-a", choices=["16:9", "9:16"], default="16:9", help="Aspect ratio: 16:9 horizontal master or 9:16 vertical short")
    flow_video_parser.add_argument("--model", "-m", type=str, default="omni-flash", choices=["omni-flash", "veo-3.1-lite", "veo-3.1-fast", "veo-3.1-quality"], help="Flow video generation model")
    flow_video_parser.add_argument("--character", type=str, default=None, help="Main character name (defaults to script primary character or 'The Wanderer')")
    flow_video_parser.add_argument("--reference-image", "-ref", type=str, default=None, help="Path to custom character reference image")
    flow_video_parser.add_argument("--auto-approve", action="store_true", help="Approve scene plan and credit cost automatically")
    flow_video_parser.add_argument("--dry-run", action="store_true", help="Simulate generation without consuming Flow credits")
    flow_video_parser.add_argument("--assemble", action="store_true", help="Assemble final MP4 video after scene generation")
    flow_video_parser.add_argument("--workspace", "-w", type=str, default=None, help="Workspace directory")
    flow_video_parser.set_defaults(func=cmd_flow_video)

    # 'thumbnail' subcommand
    thumb_parser = subparsers.add_parser("thumbnail", help="Generate or regenerate dedicated AI thumbnail via Google Flow")
    thumb_parser.add_argument("--script", "-sc", type=str, default=None, help="Path to story script file (.json or .md)")
    thumb_parser.add_argument("--bundle", "-b", type=str, default=None, help="Path to existing video output bundle folder")
    thumb_parser.add_argument("--prompt", "-p", type=str, default=None, help="Revised custom prompt for thumbnail regeneration")
    thumb_parser.add_argument("--aspect-ratio", "-a", choices=["16:9", "9:16"], default=None, help="Thumbnail aspect ratio: 16:9 YouTube master or 9:16 vertical cover")
    thumb_parser.add_argument("--channel", choices=["shorts_9_16", "longform_30m", "feelgood_15m", "main", "shorts"], default=None, help="Channel profile preset")
    thumb_parser.add_argument("--tone", choices=["standard", "feelgood"], default="standard", help="Story & packaging tone preset (default: standard; use feelgood for 10-15m uplifting 16:9 on main)")
    thumb_parser.add_argument("--style", "-s", type=str, choices=["earthy_explainer", "dark_cinematic", "survival_explainer"], default="earthy_explainer", help="Art style preset")
    thumb_parser.add_argument("--dry-run", action="store_true", help="Simulate thumbnail generation without consuming Flow credits")
    thumb_parser.add_argument("--workspace", "-w", type=str, default=None, help="Workspace directory")
    thumb_parser.set_defaults(func=cmd_thumbnail)

    # 'doctor' subcommand
    doc_parser = subparsers.add_parser("doctor", help="Run comprehensive pre-flight self-tests across GPU, FFmpeg, Flow, and VoiceStudio")
    doc_parser.set_defaults(func=cmd_doctor)

    # 'storage' subcommand
    storage_parser = subparsers.add_parser("storage", help="Audit and clean unused intermediate assets, clips, and audio files")
    storage_sub = storage_parser.add_subparsers(dest="storage_action", help="Storage action: audit, clean, restore")

    st_audit = storage_sub.add_parser("audit", help="Audit unused files across workspace and print recovery report")
    st_audit.add_argument("--days", type=float, default=None, help="Filter files older than N days")

    st_clean = storage_sub.add_parser("clean", help="Move approved unused files to recoverable .trash/ folder")
    st_clean.add_argument("--days", type=float, default=None, help="Filter files older than N days")
    st_clean.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt")

    st_restore = storage_sub.add_parser("restore", help="Restore files from trash back to original paths")
    st_restore.add_argument("--manifest", type=str, default=None, help="Path to trash manifest.json (defaults to latest)")

    storage_parser.set_defaults(func=cmd_storage)

    # 'test-flow' subcommand
    test_parser = subparsers.add_parser("test-flow", help="Test generating 3 images via Google Flow")
    test_parser.add_argument("title", type=str, default="The 30th Floor", nargs="?", help="Story title")
    test_parser.set_defaults(func=cmd_test_flow)

    # 'caption' subcommand
    caption_parser = subparsers.add_parser("caption", help="Preview, edit, or copy social media captions for YouTube Shorts & Reels")
    caption_parser.add_argument("target", type=str, nargs="?", default=None, help="Bundle folder name, plan file, or story title (defaults to latest)")
    caption_parser.add_argument("--platform", "-p", choices=["youtube_shorts", "instagram_reels", "youtube_longform"], default="youtube_shorts", help="Target platform (default: youtube_shorts)")
    caption_parser.add_argument("--channel", choices=["shorts_9_16", "longform_30m", "feelgood_15m", "main", "shorts"], default=None, help="Channel profile preset")
    caption_parser.add_argument("--tone", choices=["standard", "feelgood"], default="standard", help="Story & packaging tone preset (default: standard; use feelgood for 10-15m uplifting 16:9 on main)")
    caption_parser.add_argument("--copy", "-c", action="store_true", help="Copy caption directly to clipboard and exit")
    caption_parser.add_argument("--edit", "-e", action="store_true", help="Edit the caption description")
    caption_parser.add_argument("--browser", "-b", action="store_true", help="Open interactive HTML card in browser")
    caption_parser.add_argument("--regenerate", "-r", action="store_true", help="Force regenerate from story metadata")
    caption_parser.add_argument("--workspace", "-w", type=str, default=None, help="Workspace directory")
    caption_parser.set_defaults(func=cmd_caption)

    # 'status' subcommand
    status_parser = subparsers.add_parser("status", help="Check Flow connection, quota, and audio assets")
    status_parser.set_defaults(func=cmd_status)

    # 'audit' subcommand
    audit_parser = subparsers.add_parser("audit", help="Audit a story plan or script across all 6 quality vectors")
    audit_parser.add_argument("target", type=str, nargs="?", default="The 30th Floor Lockdown", help="Story title, concept, or path to script/plan file")
    audit_parser.add_argument("--workspace", "-w", type=str, default=None, help="Workspace directory")
    audit_parser.set_defaults(func=cmd_audit)

    # 'produce' subcommand
    produce_parser = subparsers.add_parser("produce", help="Produce long-form 16:9 cinematic AI video (10-20 min)")
    produce_parser.add_argument("--longform", action="store_true", default=True, help="Enable long-form multi-act production")
    produce_parser.add_argument("--theme", "-t", type=str, default="You are trapped inside a supermarket during a zombie apocalypse", help="Story theme/concept")
    produce_parser.add_argument("--genre", "-g", type=str, default="zombie_apocalypse", help="Genre (zombie_apocalypse, survival_horror, etc.)")
    produce_parser.add_argument("--duration", "-d", type=int, default=15, help="Target duration in minutes (10-20)")
    produce_parser.add_argument("--model", "-m", type=str, default="omni-flash", choices=["omni-flash", "veo-3.1-lite", "veo-3.1-fast", "veo-3.1-quality"], help="Flow video generation model")
    produce_parser.add_argument("--name", "-n", type=str, default=None, help="Custom project output directory name")
    produce_parser.add_argument("--mock", action="store_true", help="Generate mock video clips for offline testing")
    produce_parser.add_argument("--workspace", "-w", type=str, default=None, help="Workspace directory")
    produce_parser.set_defaults(func=cmd_produce)

    # 'flow-agent' / 'agent-prompt' subcommand
    agent_parser = subparsers.add_parser("flow-agent", aliases=["agent-prompt"], help="Generate Flow Agent Master Prompt and 25-45 visual image beats for 1-3 min Reels")
    agent_parser.add_argument("--script", "-sc", type=str, default=None, help="Path to story script file (.json or .md)")
    agent_parser.add_argument("--title", "-t", type=str, default=None, help="Story title to generate script for")
    agent_parser.add_argument("--auto", action="store_true", help="Generate an original procedural story script")
    agent_parser.add_argument("--aspect-ratio", "-a", choices=["9:16", "16:9"], default=None, help="Aspect ratio (defaults to channel preset or 9:16 vertical Reel)")
    agent_parser.add_argument("--channel", choices=["shorts_9_16", "longform_30m", "feelgood_15m", "main", "shorts"], default=None, help="Channel profile preset (shorts_9_16/shorts, longform_30m, feelgood_15m/main)")
    agent_parser.add_argument("--tone", choices=["standard", "feelgood"], default="standard", help="Story & packaging tone preset (default: standard; use feelgood for 10-15m uplifting 16:9 on main)")
    agent_parser.add_argument("--universe", "-u", choices=["wanderer", "experimental"], default="wanderer", help="Creative direction: wanderer or experimental")
    agent_parser.add_argument("--character", type=str, default=None, help="Character name")
    agent_parser.add_argument("--character-desc", type=str, default=None, help="Custom character appearance and description")
    agent_parser.add_argument("--reference-image", "-ref", type=str, default=None, help="Path to character reference image")
    agent_parser.add_argument("--style", "-s", choices=["dark_cinematic", "earthy_explainer", "survival_explainer"], default="dark_cinematic", help="Art style preset")
    agent_parser.add_argument("--beats", type=int, default=None, help="Exact number of image beats (e.g. 24)")
    agent_parser.add_argument("--batch-size", type=int, default=None, help="Batch size for Flow Agent generation turns (defaults to channel preset: 40 for longform, 10 for shorts)")
    agent_parser.add_argument("--beats-min", type=int, default=None, help="Minimum visual beats (defaults to channel preset)")
    agent_parser.add_argument("--beats-max", type=int, default=None, help="Maximum visual beats (defaults to channel preset)")
    agent_parser.add_argument("--bundle", "-b", type=str, default=None, help="Output project bundle directory")
    agent_parser.add_argument("--workspace", "-w", type=str, default=None, help="Workspace directory")
    agent_parser.set_defaults(func=cmd_flow_agent)

    # 'ingest-assets' subcommand
    ingest_parser = subparsers.add_parser("ingest-assets", help="Organize and validate Flow Agent generated images into bundle")
    ingest_parser.add_argument("--bundle", "-b", type=str, required=True, help="Target project bundle directory")
    ingest_parser.add_argument("--source", "-s", type=str, required=True, help="Source folder or zip of downloaded Flow Agent images")
    ingest_parser.add_argument("--aspect-ratio", "-a", choices=["9:16", "16:9"], default=None, help="Target aspect ratio (defaults to channel preset or 9:16)")
    ingest_parser.add_argument("--channel", choices=["shorts_9_16", "longform_30m", "feelgood_15m", "main", "shorts"], default=None, help="Channel profile preset")
    ingest_parser.add_argument("--tone", choices=["standard", "feelgood"], default="standard", help="Story & packaging tone preset (default: standard; use feelgood for 10-15m uplifting 16:9 on main)")
    ingest_parser.add_argument("--workspace", "-w", type=str, default=None, help="Workspace directory")
    ingest_parser.set_defaults(func=cmd_ingest_assets)

    # 'ingest' subcommand
    ingest_cmd_parser = subparsers.add_parser("ingest", help="One-command ingest Flow zip(s), folder, or flow_connect_3 manifest folder; clean watermarks; render")
    ingest_cmd_parser.add_argument("project_slug", type=str, help="Project slug or directory in output/")
    ingest_cmd_parser.add_argument("zip_paths", type=str, nargs="+", help="Path(s) to Flow .zip archive(s), flat folder, or flow_connect_3 manifest.json folder")
    ingest_cmd_parser.add_argument("--channel", choices=["shorts_9_16", "longform_30m", "feelgood_15m", "main", "shorts"], default=None, help="Channel profile preset (shorts_9_16/shorts, longform_30m, feelgood_15m/main)")
    ingest_cmd_parser.add_argument("--tone", choices=["standard", "feelgood"], default="standard", help="Story & packaging tone preset")
    ingest_cmd_parser.add_argument("--aspect-ratio", "-a", choices=["9:16", "16:9"], default=None, help="Target aspect ratio (overrides channel preset)")
    ingest_cmd_parser.add_argument("--voice", "-v", type=str, default=None, help="Narrator voice profile name or ID (defaults to default_voice in profiles.json)")
    ingest_cmd_parser.add_argument("--tts-engine", choices=["gpt-sovits", "omnivoice"], default=None, help="TTS engine (defaults to gpt-sovits when assets/voices/profiles.json has an active profile)")
    ingest_cmd_parser.add_argument("--auto-free-voicestudio", action="store_true", help="Automatically stop local VoiceStudio/GPT-SoVITS worker after TTS if free VRAM < 3.5 GB")
    ingest_cmd_parser.add_argument("--rust-cleaner", type=str, default=None, help="Path to external Rust watermark cleaner binary (disabled by default)")
    ingest_cmd_parser.add_argument("--parallax", choices=["off", "hero", "all"], default="hero", help="2.5D depth parallax mode (gracefully falls back to Eased Ken Burns)")
    ingest_cmd_parser.add_argument("--debug", action="store_true", help="Write *_debug.png watermark inspection sheets")
    ingest_cmd_parser.add_argument("--keep-temp", action="store_true", help="Retain <tempdir>/sf_work_<slug>/ after render")
    ingest_cmd_parser.add_argument("--export-srt", action="store_true", help="Save .srt subtitle file into final/")
    ingest_cmd_parser.add_argument("--export-clips", action="store_true", help="Export 45-90s 16:9 FB/IG cliffhanger clips into final/clips/")
    ingest_cmd_parser.add_argument("--keep-intermediates", action="store_true", help="Debug: retain intermediate files/folders instead of strict post-render cleanup")
    ingest_cmd_parser.add_argument("--workspace", "-w", type=str, default=None, help="Workspace directory")
    ingest_cmd_parser.add_argument("--dry-run", action="store_true", help="Validate ingest, clean, and pre-flight without rendering")
    _add_gpu_flags(ingest_cmd_parser)
    ingest_cmd_parser.set_defaults(func=cmd_ingest)

    # 'compile' subcommand (Seamless Recap-Free Movie Compiler)
    compile_parser = subparsers.add_parser("compile", help="Compile multiple part bundles seamlessly into a recap-free Full Movie")
    compile_parser.add_argument("movie_slug", type=str, help="Output movie project slug under output/")
    compile_parser.add_argument("--parts", nargs="+", required=True, help="Ordered part slugs/directories to stitch")
    compile_parser.add_argument("--channel", choices=["shorts_9_16", "longform_30m", "feelgood_15m", "main", "shorts"], default="main", help="Target channel preset (default: main)")
    compile_parser.add_argument("--keep-recaps", action="store_true", help="Keep opening is_recap=true beats on Parts 2..N")
    compile_parser.add_argument("--keep-temp", action="store_true", help="Retain <tempdir>/sf_work_<movie_slug>/ after compile")
    compile_parser.add_argument("--export-clips", action="store_true", help="Export 45-90s 16:9 FB/IG cliffhanger clips into final/clips/")
    compile_parser.add_argument("--stinger-duration", type=float, default=2.0, help="Chapter title card duration in seconds (default: 2.0)")
    compile_parser.add_argument("--workspace", "-w", type=str, default=None, help="Workspace directory")
    _add_gpu_flags(compile_parser)
    compile_parser.set_defaults(func=cmd_compile)

    # 'compress' subcommand (Hotspot-friendly GPU re-encode, audio stream-copy)
    compress_parser = subparsers.add_parser("compress", help="Compress an MP4 via RTX 3050 NVENC (audio untouched, safe temp verify)")
    compress_parser.add_argument("input_mp4", type=str, help="Input MP4 file path")
    compress_parser.add_argument("--output", "-o", type=str, default=None, help="Output MP4 path (default: <stem>_compact.mp4)")
    compress_parser.add_argument("--codec", choices=["hevc", "h264"], default="hevc", help="NVENC codec: hevc (default) or h264")
    compress_parser.add_argument("--cq", type=int, default=None, help="Override NVENC constant quality value (e.g. 25)")
    compress_parser.add_argument("--quality", choices=["draft", "high", "max"], default="high", help="NVENC preset tier (default: high)")
    compress_parser.add_argument("--in-place", action="store_true", help="Replace input file only after ffprobe verification passes")
    compress_parser.set_defaults(func=cmd_compress)

    # 'clean-output' subcommand (Strict post-render whitelist cleanup)
    clean_out_parser = subparsers.add_parser("clean-output", help="Clean an output/<slug>/ folder down to the strict post-render whitelist")
    clean_out_parser.add_argument("slug", type=str, help="Project slug under output/ (or explicit directory path)")
    clean_out_parser.add_argument("--dry-run", action="store_true", help="Preview items to remove without deleting anything")
    clean_out_parser.add_argument("--export-clips", action="store_true", help="Explicitly preserve clips/ directory")
    clean_out_parser.add_argument("--workspace", "-w", type=str, default=None, help="Workspace directory")
    clean_out_parser.set_defaults(func=cmd_clean_output)

    # 'assemble' / 'render' subcommand
    assemble_parser = subparsers.add_parser("assemble", aliases=["render"], help="Assemble/render final video from ingested assets")
    assemble_parser.add_argument("--bundle", "-b", type=str, required=True, help="Project bundle directory with images and script")
    assemble_parser.add_argument("--keep-intermediates", action="store_true", help="Debug: retain intermediate files/folders instead of strict post-render cleanup")
    assemble_parser.add_argument("--channel", choices=["shorts_9_16", "longform_30m", "feelgood_15m", "main", "shorts"], default=None, help="Channel profile preset")
    assemble_parser.add_argument("--tone", choices=["standard", "feelgood"], default="standard", help="Story & packaging tone preset (default: standard; use feelgood for 10-15m uplifting 16:9 on main)")
    assemble_parser.add_argument("--aspect-ratio", "-a", choices=["9:16", "16:9"], default=None, help="Target aspect ratio (defaults to channel preset or 9:16)")
    assemble_parser.add_argument("--voice", "-v", type=str, default=None, help="Narrator voice profile name or ID (defaults to default_voice in profiles.json)")
    assemble_parser.add_argument("--tts-engine", choices=["gpt-sovits", "omnivoice"], default=None, help="TTS engine (defaults to gpt-sovits when assets/voices/profiles.json has an active profile)")
    assemble_parser.add_argument("--auto-free-voicestudio", action="store_true", help="Automatically stop local VoiceStudio/GPT-SoVITS worker after TTS if free VRAM < 3.5 GB")
    assemble_parser.add_argument("--parallax", choices=["off", "hero", "all"], default="off", help="2.5D depth parallax mode (Depth-Anything-V2-Small on CUDA FP16)")
    assemble_parser.add_argument("--dry-run", action="store_true", help="Simulate video assembly without real rendering")
    assemble_parser.add_argument("--workspace", "-w", type=str, default=None, help="Workspace directory")
    _add_gpu_flags(assemble_parser)
    assemble_parser.set_defaults(func=cmd_assemble)

    # 'patch' subcommand (Single-Beat Hot-Swap)
    patch_parser = subparsers.add_parser("patch", help="Hot-swap a single scene image, clean watermark, re-render clip, and remux final video")
    patch_parser.add_argument("project_slug", type=str, help="Project slug or directory in output/")
    patch_parser.add_argument("--beat", "-b", type=int, required=True, help="1-indexed beat / scene number to replace")
    patch_parser.add_argument("--image", "-i", type=str, required=True, help="Path to replacement image file")
    patch_parser.add_argument("--rust-cleaner", type=str, default=None, help="Path to external Rust watermark cleaner binary")
    patch_parser.add_argument("--workspace", "-w", type=str, default=None, help="Workspace directory")
    _add_gpu_flags(patch_parser)
    patch_parser.set_defaults(func=cmd_patch)

    # 'settings' / 'config' subcommand
    settings_parser = subparsers.add_parser("settings", aliases=["config"], help="Inspect or update StoryForge configuration settings")
    settings_parser.add_argument("--enable-auto-thumbnail", action="store_true", help="Enable automatic Flow AI thumbnail generation")
    settings_parser.add_argument("--disable-auto-thumbnail", action="store_true", help="Disable automatic Flow AI thumbnail generation")
    settings_parser.add_argument("--set", nargs="+", help="Update settings in KEY=VALUE format (e.g. auto_thumbnail=true)")
    settings_parser.add_argument("--workspace", "-w", type=str, default=None, help="Workspace directory")
    settings_parser.set_defaults(func=cmd_settings)

    # 'voice-setup' subcommand
    vs_setup_parser = subparsers.add_parser("voice-setup", help="Prep reference clips, auto-transcribe, and update assets/voices/profiles.json")
    vs_setup_parser.add_argument("--add", action="append", required=True, metavar="NAME=PATH", help="Add/update a reference voice profile (repeatable)")
    vs_setup_parser.add_argument("--default", type=str, default=None, help="Profile name to mark as default_voice")
    vs_setup_parser.add_argument("--language", type=str, default="en", help="Reference audio language (default: en)")
    vs_setup_parser.add_argument("--no-register", action="store_true", help="Skip VoiceStudio voice_id lookup")
    _add_gpu_flags(vs_setup_parser)
    vs_setup_parser.set_defaults(func=cmd_voice_setup)

    # 'voice-list' subcommand
    vs_list_parser = subparsers.add_parser("voice-list", help="List configured voice profiles, durations, and transcripts")
    vs_list_parser.set_defaults(func=cmd_voice_list)

    # 'voice-test' subcommand
    vs_test_parser = subparsers.add_parser("voice-test", help="Synthesize realistic narration test WAV(s) to <tempdir>/sf_voice_test_<name>.wav")
    vs_test_parser.add_argument("--voice", "-v", type=str, default="all", help="Profile name or 'all' (default: all)")
    vs_test_parser.add_argument("--auto-free-voicestudio", action="store_true", help="Stop local TTS worker if free VRAM < 3.5 GB after test")
    _add_gpu_flags(vs_test_parser)
    vs_test_parser.set_defaults(func=cmd_voice_test)

    # 'voice-server' subcommand
    vs_srv_parser = subparsers.add_parser("voice-server", help="Manage local GPT-SoVITS api_v2.py server (start|stop|status)")
    vs_srv_parser.add_argument("server_action", choices=["start", "stop", "status"], default="status", nargs="?", help="Server action")
    vs_srv_parser.set_defaults(func=cmd_voice_server)

    return parser


def main():
    from storyforge.vram_guard import apply_cpu_thread_caps, set_runtime_flags

    parser = build_parser()
    args = parser.parse_args()
    allow_cpu = bool(getattr(args, "allow_cpu", False))
    low_cpu = bool(getattr(args, "low_cpu", False))
    quality = str(getattr(args, "quality", "high") or "high")
    codec = str(getattr(args, "codec", "hevc") or "hevc")
    render_batch = getattr(args, "render_batch", None)
    apply_cpu_thread_caps(low_cpu=low_cpu)
    set_runtime_flags(
        allow_cpu=allow_cpu,
        low_cpu=low_cpu,
        quality=quality,
        codec=codec,
        render_batch=render_batch,
        tts_engine=getattr(args, "tts_engine", None),
        auto_free_voicestudio=bool(getattr(args, "auto_free_voicestudio", False)),
    )

    if not args.command:
        if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
            args.title = sys.argv[1]
            args.plan = None
            args.workspace = None
            args.voice = "en-US-AndrewMultilingualNeural"
            args.rate = "+0%"
            args.pitch = "-2Hz"
            cmd_run(args)
            return
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == "__main__":
    main()
