"""Zero-touch YouTube Shorts automation runner."""

from __future__ import annotations

import argparse
import hashlib
import logging
import shutil
import signal
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from src.clip_selector import select_viral_clips
from src.config import Config, check_ffmpeg, load_config, setup_logging
from src.db import StateDB
from src.downloader import download_urls, process_links_file, read_links_file
from src.pexels_fetcher import fetch_pexels_portrait_clip
from src.scheduler import UploadScheduler, calculate_next_available_slot
from src.script_generator import generate_viral_script, save_processed_topic
from src.thumbnail_generator import generate_thumbnail
from src.transcriber import transcribe_video
from src.video_editor import render_faceless_short, render_short_clip
from src.video_finder import (
    extract_youtube_id,
    load_processed_ids,
    save_processed_id,
)
from src.voiceover import VoiceoverTrack, generate_voiceover

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov"}
logger = logging.getLogger("yt_automation.main")


def _fast_file_fingerprint(file_path: Path) -> str:
    """Compute a fast fingerprint from file size + first/last 1 MB."""
    size = file_path.stat().st_size
    hasher = hashlib.sha256()
    hasher.update(str(size).encode("utf-8"))
    chunk_size = 1024 * 1024
    with file_path.open("rb") as fh:
        hasher.update(fh.read(chunk_size))
        if size > chunk_size:
            fh.seek(max(0, size - chunk_size))
            hasher.update(fh.read(chunk_size))
    return hasher.hexdigest()


def _is_file_stable(file_path: Path, wait_seconds: float = 2.0) -> bool:
    """Ensure a file is not still being copied/written into `input_videos/`."""
    try:
        size_before = file_path.stat().st_size
        time.sleep(wait_seconds)
        size_after = file_path.stat().st_size
        return size_before > 0 and size_before == size_after
    except OSError:
        return False


def _move_to_processed(source_path: Path, processed_dir: Path) -> Path:
    processed_dir.mkdir(parents=True, exist_ok=True)
    target = processed_dir / source_path.name
    if target.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target = processed_dir / f"{source_path.stem}_{stamp}{source_path.suffix}"
    shutil.move(str(source_path), str(target))
    return target


def process_input_videos(config: Config, db: StateDB) -> int:
    """Scan `input_videos/`, process any new videos into `queue_shorts/`, and return count."""
    candidates = sorted(
        p
        for p in config.input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not candidates:
        return 0

    processed_count = 0
    for video_path in candidates:
        if not _is_file_stable(video_path):
            logger.info("Skipping %s (file still being written)", video_path.name)
            continue

        file_hash = _fast_file_fingerprint(video_path)
        if db.is_video_processed(str(video_path.resolve()), file_hash):
            logger.info("Already processed %s; moving to processed_videos/", video_path.name)
            _move_to_processed(video_path, config.processed_dir)
            continue

        logger.info("=== Processing new source video: %s ===", video_path.name)
        video_id = db.register_source_video(
            file_path=str(video_path.resolve()),
            file_name=video_path.name,
            file_hash=file_hash,
        )

        try:
            transcript = transcribe_video(video_path, config.groq_api_key)
            clips = select_viral_clips(
                transcript=transcript,
                groq_api_key=config.groq_api_key,
                min_duration=config.min_clip_duration,
                max_duration=config.max_clip_duration,
                target_min=config.target_clips_min,
                target_max=config.target_clips_max,
                commentary_enabled=config.commentary_enabled,
                commentary_language=config.commentary_language,
            )

            for idx, clip in enumerate(clips, start=1):
                short_path = render_short_clip(
                    source_video=video_path,
                    clip=clip,
                    transcript=transcript,
                    output_dir=config.queue_dir,
                    clip_index=idx,
                    commentary_enabled=config.commentary_enabled,
                    tts_voice=config.tts_voice,
                )
                thumb_path = generate_thumbnail(short_path, clip.hook_text)
                db.add_queued_short(
                    source_video_id=video_id,
                    file_path=str(short_path.resolve()),
                    thumbnail_path=str(thumb_path.resolve()),
                    title=clip.title,
                    description=clip.description,
                    tags=clip.tags,
                    start_time=clip.start_time,
                    end_time=clip.end_time,
                )

            db.mark_source_video_status(video_id, "PROCESSED")
            moved_to = _move_to_processed(video_path, config.processed_dir)
            logger.info(
                "Completed %s -> %d Shorts queued; source moved to %s",
                video_path.name,
                len(clips),
                moved_to,
            )
            processed_count += 1
        except Exception as exc:
            db.mark_source_video_status(video_id, "FAILED", str(exc))
            logger.exception("Failed processing %s: %s", video_path.name, exc)

    return processed_count


def run_dry_run(config: Config, db: StateDB) -> int:
    """Verify config, directories, SQLite DB, FFmpeg availability, and slot calculation."""
    ffmpeg_ok, ffmpeg_msg = check_ffmpeg()
    next_utc, next_date_ist, next_slot_ist = calculate_next_available_slot(db, config)
    stats = db.get_stats()

    print("\n=== YT Automation Dry-Run Check ===")
    print(f"Base dir         : {config.base_dir}")
    print(f"Upload mode      : {config.upload_mode}")
    print(f"IST slots        : {', '.join(config.upload_slots_ist)} ({config.timezone})")
    print(f"Max daily uploads: {config.max_daily_uploads}")
    print(f"Groq API key     : {'CONFIGURED' if config.groq_api_key and config.groq_api_key != 'your_groq_api_key_here' else 'NOT SET (set GROQ_API_KEY in .env)'}")
    print(f"Pexels API key   : {'CONFIGURED' if config.pexels_api_key else 'NOT SET (set PEXELS_API_KEY in .env)'}")
    print(f"YouTube token    : {'PRESENT' if config.token_path.exists() else 'MISSING (run python auth_setup.py)'}")
    print(f"FFmpeg status    : {'OK (' + ffmpeg_msg + ')' if ffmpeg_ok else 'MISSING'}")
    if not ffmpeg_ok:
        print(ffmpeg_msg)
    print(f"SQLite DB        : OK ({config.db_path})")
    print(f"DB stats         : {stats}")
    links_urls = read_links_file(config.links_file)
    pending_links = sum(1 for u in links_urls if not db.is_url_downloaded(u))
    print(f"Links file       : {config.links_file} ({len(links_urls)} URL(s), {pending_links} new)")
    print(f"Discovery mode   : {config.discovery_mode} (processed_ids={len(load_processed_ids(config.processed_ids_file))})")
    print(f"Commentary       : {'ENABLED' if config.commentary_enabled else 'DISABLED'} ({config.commentary_language}, voice={config.tts_voice})")
    print(f"Upload target    : {'Make.com webhook' if config.make_webhook_url else 'YouTube Data API v3'}")
    print(f"Next open slot   : {next_date_ist} {next_slot_ist} IST ({next_utc})")
    print("===================================\n")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-touch YouTube Shorts automation pipeline."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--process-once",
        action="store_true",
        help="Process videos currently in input_videos/ once and exit.",
    )
    group.add_argument(
        "--upload-once",
        action="store_true",
        help="Run one upload pass for queued Shorts and exit.",
    )
    group.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, SQLite DB, FFmpeg, and slot calculation without calling APIs.",
    )
    group.add_argument(
        "--auto-daily",
        action="store_true",
        help="Stateless cloud run: discover 1 fresh video, cut 4-5 Shorts, upload/schedule, and clean up.",
    )
    parser.add_argument(
        "--url",
        action="append",
        dest="urls",
        metavar="VIDEO_URL",
        help="Download a video URL via yt-dlp into input_videos/, cut Shorts, and run the pipeline.",
    )
    return parser.parse_args()


def _cleanup_media_dirs(config: Config) -> None:
    """Remove temporary media files after `--auto-daily` to save disk space."""
    for folder in (config.input_dir, config.queue_dir, config.processed_dir):
        if not folder.exists():
            continue
        for item in folder.iterdir():
            if item.is_file():
                try:
                    item.unlink()
                except OSError as exc:
                    logger.warning("Could not delete temp file %s: %s", item, exc)


def run_auto_daily(config: Config, db: StateDB, scheduler: UploadScheduler) -> int:
    """Stateless cloud runner: generate 1 original Faceless Short (Groq + Pexels + edge-tts) and upload."""
    tz = ZoneInfo(config.timezone)
    today_ist = datetime.now(timezone.utc).astimezone(tz).strftime("%Y-%m-%d")
    today_count = db.get_daily_slot_count(today_ist)

    if today_count >= config.max_daily_uploads:
        logger.info(
            "--auto-daily: %d/%d Shorts already scheduled for %s; skipping.",
            today_count,
            config.max_daily_uploads,
            today_ist,
        )
        return 0

    logger.info(
        "--auto-daily: generating 1 original Faceless Short (niches='%s', voice=%s)",
        config.niche_topics,
        config.tts_voice,
    )
    script = generate_viral_script(
        groq_api_key=config.groq_api_key,
        niche_topics=config.niche_topics,
        commentary_language=config.commentary_language,
        processed_ids_path=config.processed_ids_file,
    )

    used_pexels_ids: set[int] = set()
    scene_assets: list[tuple[Path, VoiceoverTrack]] = []
    uploaded = 0

    with tempfile.TemporaryDirectory(prefix="yt_daily_") as tmp_str:
        tmp_dir = Path(tmp_str)
        for idx, scene in enumerate(script.scenes, start=1):
            broll_path = fetch_pexels_portrait_clip(
                query=scene.pexels_query,
                api_key=config.pexels_api_key,
                output_path=tmp_dir / f"broll_{idx:02d}.mp4",
                used_video_ids=used_pexels_ids,
            )
            vo_track = generate_voiceover(
                text=scene.spoken_text,
                output_mp3=tmp_dir / f"vo_{idx:02d}.mp3",
                voice=config.tts_voice,
                rate="+10%",
            )
            scene_assets.append((broll_path, vo_track))

        short_path = render_faceless_short(
            scene_assets=scene_assets,
            topic_id=script.topic_id,
            title=script.title,
            output_dir=config.queue_dir,
        )

    total_dur = sum(vo.duration for _, vo in scene_assets)
    db.add_queued_short(
        source_video_id=None,
        file_path=str(short_path.resolve()),
        title=script.title,
        description=script.description,
        tags=script.tags,
        start_time=0.0,
        end_time=total_dur,
    )

    uploaded = scheduler.run_schedule_ahead_pass()
    if uploaded > 0:
        save_processed_topic(config.processed_ids_file, script.topic_id, script.title)

    _cleanup_media_dirs(config)
    logger.info(
        "--auto-daily complete: topic='%s' (%s), uploaded=%d",
        script.title,
        script.topic_id,
        uploaded,
    )
    return 0


def main() -> int:
    args = parse_args()
    config = load_config(require_groq_key=not (args.dry_run or args.upload_once))
    setup_logging(config.logs_dir)
    db = StateDB(config.db_path)

    try:
        if args.dry_run:
            return run_dry_run(config, db)

        if not args.upload_once:
            ffmpeg_ok, ffmpeg_msg = check_ffmpeg()
            if not ffmpeg_ok:
                logger.error(ffmpeg_msg)
                return 1
            logger.info("FFmpeg check passed: %s", ffmpeg_msg)

        scheduler = UploadScheduler(config, db)

        if args.auto_daily:
            return run_auto_daily(config, db, scheduler)

        if args.urls:
            downloaded = download_urls(args.urls, config, db)
            processed = process_input_videos(config, db)
            if processed > 0:
                for u in args.urls:
                    vid = extract_youtube_id(u)
                    if vid:
                        save_processed_id(config.processed_ids_file, vid)
            uploaded = 0
            if config.upload_mode == "schedule_ahead" and not args.process_once:
                uploaded = scheduler.run_schedule_ahead_pass()
            logger.info(
                "--url finished. Downloaded %d URL(s), processed %d video(s), uploaded %d Short(s).",
                downloaded,
                processed,
                uploaded,
            )
            return 0

        if args.process_once:
            downloaded = process_links_file(config, db)
            count = process_input_videos(config, db)
            logger.info(
                "--process-once finished. Downloaded %d URL(s), processed %d video(s).",
                downloaded,
                count,
            )
            return 0

        if args.upload_once:
            if config.upload_mode == "schedule_ahead":
                uploaded = scheduler.run_schedule_ahead_pass()
            else:
                uploaded = scheduler.run_cron_live_slot()
            logger.info("--upload-once finished. Uploaded %d Short(s).", uploaded)
            return 0

        # Continuous zero-touch mode
        stop_requested = False

        def _handle_signal(signum: int, _frame: object) -> None:
            nonlocal stop_requested
            logger.info("Received signal %d; shutting down gracefully...", signum)
            stop_requested = True

        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

        scheduler.start()
        logger.info(
            "Watching %s every %ds (mode=%s, slots=%s %s)...",
            config.input_dir,
            config.watch_interval_seconds,
            config.upload_mode,
            ",".join(config.upload_slots_ist),
            config.timezone,
        )

        # Initial upload sweep on startup in schedule_ahead mode
        if config.upload_mode == "schedule_ahead":
            scheduler.run_schedule_ahead_pass()

        while not stop_requested:
            try:
                process_links_file(config, db)
                newly_processed = process_input_videos(config, db)
                if newly_processed > 0 and config.upload_mode == "schedule_ahead":
                    scheduler.run_schedule_ahead_pass()
            except Exception as exc:
                logger.exception("Unexpected error in watcher loop: %s", exc)

            # Interruptible sleep
            for _ in range(config.watch_interval_seconds):
                if stop_requested:
                    break
                time.sleep(1)

        scheduler.stop()
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
