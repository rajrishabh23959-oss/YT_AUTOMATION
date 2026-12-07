"""FFmpeg 9:16 vertical cropping, 3-part commentary assembly, ducking, and .ass captions."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import tempfile
from pathlib import Path

from src.clip_selector import ClipCandidate
from src.transcriber import TranscriptResult, TranscriptWord
from src.voiceover import VoiceoverTrack, generate_voiceover

logger = logging.getLogger(__name__)

TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920


def _slugify(text: str, max_len: int = 45) -> str:
    cleaned = re.sub(r"#shorts", "", text, flags=re.IGNORECASE)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", cleaned).strip("_").lower()
    return (slug[:max_len] or "short_clip").strip("_")


def _probe_video_dimensions(video_path: Path) -> tuple[int, int]:
    """Return `(width, height)` of the first video stream."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)
    stream = data["streams"][0]
    return int(stream["width"]), int(stream["height"])


def _detect_face_center_x(
    video_path: Path, start_time: float, end_time: float, width: int
) -> int | None:
    """Optionally detect median face X-coordinate using OpenCV if installed."""
    try:
        import cv2  # type: ignore
    except ImportError:
        return None

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not cascade_path.exists():
        return None

    face_cascade = cv2.CascadeClassifier(str(cascade_path))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    centers: list[int] = []
    try:
        duration = max(1.0, end_time - start_time)
        sample_points = [start_time + duration * frac for frac in (0.15, 0.35, 0.55, 0.75)]
        for ts in sample_points:
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )
            if len(faces) > 0:
                x, _, w, _ = max(faces, key=lambda f: f[2] * f[3])
                centers.append(int(x + w / 2))
    finally:
        cap.release()

    if not centers:
        return None

    centers.sort()
    median_x = centers[len(centers) // 2]
    return max(0, min(width, median_x))


def _build_vertical_crop_filter(
    width: int, height: int, face_center_x: int | None
) -> str:
    """Build FFmpeg crop+scale filter to convert source video to 1080x1920 (9:16)."""
    target_ratio = TARGET_WIDTH / TARGET_HEIGHT
    source_ratio = width / height

    if source_ratio > target_ratio:
        crop_w = int(round(height * target_ratio))
        crop_w = max(2, crop_w - (crop_w % 2))
        if face_center_x is not None:
            x_offset = max(0, min(width - crop_w, face_center_x - crop_w // 2))
        else:
            x_offset = max(0, (width - crop_w) // 2)
        return (
            f"crop={crop_w}:{height}:{x_offset}:0,"
            f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:flags=lanczos"
        )

    return (
        f"scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=decrease:flags=lanczos,"
        f"pad={TARGET_WIDTH}:{TARGET_HEIGHT}:(ow-iw)/2:(oh-ih)/2:black"
    )


def _format_ass_time(seconds: float) -> str:
    """Format seconds as ASS timestamp `H:MM:SS.cs`."""
    seconds = max(0.0, seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    centisecs = int(round((secs - int(secs)) * 100))
    whole_secs = int(secs)
    if centisecs == 100:
        centisecs = 0
        whole_secs += 1
    return f"{hours}:{minutes:02d}:{whole_secs:02d}.{centisecs:02d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _words_to_hormozi_events(
    words: list[TranscriptWord],
    timeline_offset: float,
    max_duration: float,
) -> list[tuple[float, float, str]]:
    """Build 2-4 word Hormozi-style `.ass` cues with spoken keyword highlighted in yellow."""
    if not words:
        return []

    groups: list[list[TranscriptWord]] = []
    current_group: list[TranscriptWord] = []
    for w in words:
        if not w.word.strip():
            continue
        current_group.append(w)
        ends_phrase = w.word.strip().endswith((".", "!", "?", ","))
        if len(current_group) >= 3 or (len(current_group) >= 2 and ends_phrase):
            groups.append(current_group)
            current_group = []
    if current_group:
        groups.append(current_group)

    events: list[tuple[float, float, str]] = []
    for grp in groups:
        words_upper = [_escape_ass_text(item.word.strip().upper()) for item in grp]
        for idx, item in enumerate(grp):
            w_start = max(0.0, min(max_duration, item.start))
            next_start = grp[idx + 1].start if idx + 1 < len(grp) else item.end
            cue_end = max(item.end, next_start)
            cue_end = min(max_duration, cue_end)
            if cue_end <= w_start:
                cue_end = min(max_duration, w_start + 0.2)

            styled_tokens = [
                f"{{\\c&H0000FFFF&}}{wt}{{\\c&H00FFFFFF&}}" if j == idx else wt
                for j, wt in enumerate(words_upper)
            ]
            events.append(
                (timeline_offset + w_start, timeline_offset + cue_end, " ".join(styled_tokens))
            )
    return events


def _build_main_clip_events(
    transcript: TranscriptResult,
    start_time: float,
    end_time: float,
    timeline_offset: float,
) -> list[tuple[float, float, str]]:
    clip_duration = max(0.1, end_time - start_time)
    clip_words = [
        TranscriptWord(
            word=w.word,
            start=max(0.0, w.start - start_time),
            end=min(clip_duration, max(w.end - start_time, (w.start - start_time) + 0.2)),
        )
        for w in transcript.words
        if w.end > start_time and w.start < end_time and w.word.strip()
    ]
    if clip_words:
        return _words_to_hormozi_events(clip_words, timeline_offset, clip_duration)

    events: list[tuple[float, float, str]] = []
    for seg in transcript.segments:
        if seg.end <= start_time or seg.start >= end_time:
            continue
        rel_start = max(0.0, seg.start - start_time)
        rel_end = min(clip_duration, seg.end - start_time)
        words = seg.text.strip().split()
        if not words or rel_end <= rel_start:
            continue
        step = (rel_end - rel_start) / max(1, (len(words) + 2) // 3)
        for idx in range(0, len(words), 3):
            sub_start = rel_start + (idx // 3) * step
            sub_end = min(rel_end, sub_start + step)
            text = _escape_ass_text(" ".join(words[idx : idx + 3]).upper())
            events.append((timeline_offset + sub_start, timeline_offset + sub_end, text))
    return events


def _write_ass_file(ass_path: Path, cues: list[tuple[float, float, str]]) -> None:
    """Write Hormozi-style `.ass` subtitles in YouTube Shorts' safe zone."""
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {TARGET_WIDTH}\n"
        f"PlayResY: {TARGET_HEIGHT}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Arial,78,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,6,2,2,80,140,450,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    events = [
        f"Dialogue: 0,{_format_ass_time(c_start)},{_format_ass_time(c_end)},"
        f"Default,,0,0,0,,{text}"
        for c_start, c_end, text in cues
    ]
    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def render_short_clip(
    source_video: Path,
    clip: ClipCandidate,
    transcript: TranscriptResult,
    output_dir: Path,
    clip_index: int,
    commentary_enabled: bool = True,
    tts_voice: str = "hi-IN-MadhurNeural",
) -> Path:
    """Cut, crop to 9:16, optionally add intro/outro commentary + ducking, burn captions, and encode."""
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = _slugify(clip.title)
    stem = _slugify(source_video.stem, max_len=24)
    output_path = output_dir / f"{stem}_short_{clip_index:02d}_{slug}.mp4"

    width, height = _probe_video_dimensions(source_video)
    face_x = _detect_face_center_x(source_video, clip.start_time, clip.end_time, width)
    if face_x is not None:
        logger.debug("Using face-aware crop centered at x=%d", face_x)

    crop_filter = _build_vertical_crop_filter(width, height, face_x)
    main_dur = max(1.0, clip.end_time - clip.start_time)

    use_commentary = (
        commentary_enabled
        and bool(clip.intro_commentary.strip())
        and bool(clip.outro_commentary.strip())
    )

    with tempfile.TemporaryDirectory(prefix="yt_sub_") as tmp_str:
        tmp_dir = Path(tmp_str)
        ass_file = tmp_dir / "subtitles.ass"

        if not use_commentary:
            cues = _build_main_clip_events(transcript, clip.start_time, clip.end_time, 0.0)
            _write_ass_file(ass_file, cues)
            vf_chain = f"{crop_filter},fps=30,ass=subtitles.ass"
            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{clip.start_time:.3f}",
                "-i",
                str(source_video.resolve()),
                "-t",
                f"{main_dur:.3f}",
                "-vf",
                vf_chain,
                "-af",
                "loudnorm=I=-16:TP=-1.5:LRA=11",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ar",
                "44100",
                "-movflags",
                "+faststart",
                str(output_path.resolve()),
            ]
        else:
            intro_track = generate_voiceover(
                clip.intro_commentary, tmp_dir / "intro.mp3", voice=tts_voice
            )
            outro_track = generate_voiceover(
                clip.outro_commentary, tmp_dir / "outro.mp3", voice=tts_voice
            )
            intro_dur = max(0.5, intro_track.duration)
            outro_dur = max(0.5, outro_track.duration)

            cues = []
            cues.extend(_words_to_hormozi_events(intro_track.words, 0.0, intro_dur))
            cues.extend(
                _build_main_clip_events(transcript, clip.start_time, clip.end_time, intro_dur)
            )
            cues.extend(
                _words_to_hormozi_events(outro_track.words, intro_dur + main_dur, outro_dur)
            )
            _write_ass_file(ass_file, cues)

            outro_src_dur = min(outro_dur, main_dur)
            outro_seek = max(0.0, main_dur - outro_src_dur)
            pad_extra = max(0.0, outro_dur - outro_src_dur)

            # 3-part video: Intro (subtle zoom) + Main Clip + Outro (subtle zoom/hold) -> concat -> .ass
            # 3-part audio: Intro (10% orig + 100% VO) + Main (100% orig) + Outro (10% orig + 100% VO) -> concat -> loudnorm
            filter_complex = (
                f"[0:v]{crop_filter},fps=30,setpts=PTS-STARTPTS,split=3[vb1][vb2][vb3];"
                f"[vb1]trim=0:{intro_dur:.3f},setpts=PTS-STARTPTS,"
                f"scale=w='1080*(1+0.06*t/{intro_dur:.3f})':h=-2:eval=frame,"
                f"crop=1080:1920:(iw-1080)/2:(ih-1920)/2[v1];"
                f"[vb2]trim=0:{main_dur:.3f},setpts=PTS-STARTPTS[v2];"
                f"[vb3]trim={outro_seek:.3f}:{main_dur:.3f},setpts=PTS-STARTPTS,"
                f"tpad=stop_mode=clone:stop_duration={pad_extra:.3f},"
                f"trim=0:{outro_dur:.3f},setpts=PTS-STARTPTS,"
                f"scale=w='1080*(1+0.06*t/{outro_dur:.3f})':h=-2:eval=frame,"
                f"crop=1080:1920:(iw-1080)/2:(ih-1920)/2[v3];"
                f"[v1][v2][v3]concat=n=3:v=1:a=0,ass=subtitles.ass[vout];"
                f"[0:a]aformat=sample_rates=44100:channel_layouts=stereo,asetpts=PTS-STARTPTS,asplit=3[ab1][ab2][ab3];"
                f"[ab1]atrim=0:{intro_dur:.3f},asetpts=PTS-STARTPTS,volume=0.10[a1_bg];"
                f"[1:a]aformat=sample_rates=44100:channel_layouts=stereo,atrim=0:{intro_dur:.3f},asetpts=PTS-STARTPTS,volume=1.0[a1_vo];"
                f"[a1_bg][a1_vo]amix=inputs=2:duration=longest:normalize=0,atrim=0:{intro_dur:.3f},asetpts=PTS-STARTPTS[a1];"
                f"[ab2]atrim=0:{main_dur:.3f},asetpts=PTS-STARTPTS,volume=1.0[a2];"
                f"[ab3]atrim={outro_seek:.3f}:{main_dur:.3f},asetpts=PTS-STARTPTS,apad,atrim=0:{outro_dur:.3f},volume=0.10[a3_bg];"
                f"[2:a]aformat=sample_rates=44100:channel_layouts=stereo,atrim=0:{outro_dur:.3f},asetpts=PTS-STARTPTS,volume=1.0[a3_vo];"
                f"[a3_bg][a3_vo]amix=inputs=2:duration=longest:normalize=0,atrim=0:{outro_dur:.3f},asetpts=PTS-STARTPTS[a3];"
                f"[a1][a2][a3]concat=n=3:v=0:a=1,loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
            )

            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{clip.start_time:.3f}",
                "-t",
                f"{main_dur:.3f}",
                "-i",
                str(source_video.resolve()),
                "-i",
                str(intro_track.audio_path.resolve()),
                "-i",
                str(outro_track.audio_path.resolve()),
                "-filter_complex",
                filter_complex,
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ar",
                "44100",
                "-movflags",
                "+faststart",
                str(output_path.resolve()),
            ]

        logger.info(
            "Rendering Short #%d: '%s' (%.1fs - %.1fs, commentary=%s)",
            clip_index,
            clip.title,
            clip.start_time,
            clip.end_time,
            use_commentary,
        )
        proc = subprocess.run(cmd, cwd=str(tmp_dir), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg Short rendering failed:\n{proc.stderr}")

    return output_path


def render_faceless_short(
    scene_assets: list[tuple[Path, VoiceoverTrack]],
    topic_id: str,
    title: str,
    output_dir: Path,
) -> Path:
    """Assemble multi-scene Pexels B-roll + edge-tts voiceovers + Hormozi captions (<20MB)."""
    if not scene_assets:
        raise ValueError("scene_assets cannot be empty.")

    output_dir.mkdir(parents=True, exist_ok=True)
    slug = _slugify(title)
    output_path = output_dir / f"{topic_id}_{slug}.mp4"

    with tempfile.TemporaryDirectory(prefix="yt_faceless_") as tmp_str:
        tmp_dir = Path(tmp_str)
        ass_file = tmp_dir / "subtitles.ass"

        all_cues: list[tuple[float, float, str]] = []
        offset = 0.0
        for _, vo in scene_assets:
            all_cues.extend(_words_to_hormozi_events(vo.words, offset, vo.duration))
            offset += vo.duration
        _write_ass_file(ass_file, all_cues)

        cmd: list[str] = ["ffmpeg", "-y"]
        filter_parts: list[str] = []
        v_labels: list[str] = []
        a_labels: list[str] = []

        n = len(scene_assets)
        for idx, (clip_path, vo) in enumerate(scene_assets):
            dur = max(0.5, vo.duration)
            # Video input idx (looped so shorter stock clips never freeze/cut early)
            cmd.extend(["-stream_loop", "-1", "-t", f"{dur:.3f}", "-i", str(clip_path.resolve())])
            # Audio input n + idx
            filter_parts.append(
                f"[{idx}:v]scale={TARGET_WIDTH}:{TARGET_HEIGHT}:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop={TARGET_WIDTH}:{TARGET_HEIGHT},fps=30,setsar=1,setpts=PTS-STARTPTS[v{idx}]"
            )
            v_labels.append(f"[v{idx}]")

        for idx, (_, vo) in enumerate(scene_assets):
            a_idx = n + idx
            cmd.extend(["-i", str(vo.audio_path.resolve())])
            filter_parts.append(
                f"[{a_idx}:a]aformat=sample_rates=44100:channel_layouts=stereo,"
                f"atrim=0:{max(0.5, vo.duration):.3f},asetpts=PTS-STARTPTS[a{idx}]"
            )
            a_labels.append(f"[a{idx}]")

        filter_parts.append(
            f"{''.join(v_labels)}concat=n={n}:v=1:a=0,ass=subtitles.ass[vout]"
        )
        filter_parts.append(
            f"{''.join(a_labels)}concat=n={n}:v=0:a=1,loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
        )

        cmd.extend(
            [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ar",
                "44100",
                "-movflags",
                "+faststart",
                str(output_path.resolve()),
            ]
        )

        logger.info("Rendering faceless Short '%s' (%d scenes, %.1fs)", title, n, offset)
        proc = subprocess.run(cmd, cwd=str(tmp_dir), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg faceless render failed:\n{proc.stderr}")

    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info("Rendered faceless Short: %s (%.2f MB)", output_path.name, size_mb)
    return output_path


def _ken_burns_filter(scene_idx: int, duration: float) -> str:
    """Return an FFmpeg zoompan filter alternating zoom-in, zoom-out, and L/R pan."""
    frames = max(15, int(round(duration * 30)))
    mode = scene_idx % 4
    if mode == 0:
        expr = "z='min(zoom+0.0015,1.25)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif mode == 1:
        expr = "z='if(lte(on,1),1.25,max(1.0,zoom-0.0015))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif mode == 2:
        expr = f"z='1.15':x='(iw-iw/zoom)*(on/{frames})':y='ih/2-(ih/zoom/2)'"
    else:
        expr = f"z='1.15':x='(iw-iw/zoom)*(1-on/{frames})':y='ih/2-(ih/zoom/2)'"

    return (
        f"scale=1620:2880:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop=1620:2880,"
        f"zoompan={expr}:d={frames}:s={TARGET_WIDTH}x{TARGET_HEIGHT}:fps=30,"
        f"setsar=1,setpts=PTS-STARTPTS"
    )


def render_sheru_short(
    scene_assets: list[tuple[Path, VoiceoverTrack]],
    topic_id: str,
    title: str,
    output_dir: Path,
) -> Path:
    """Animate 3D Sheru Bhai images with Ken Burns zoompan, voiceovers, and Hormozi captions."""
    if not scene_assets:
        raise ValueError("scene_assets cannot be empty.")

    output_dir.mkdir(parents=True, exist_ok=True)
    slug = _slugify(title)
    output_path = output_dir / f"{topic_id}_{slug}.mp4"

    with tempfile.TemporaryDirectory(prefix="yt_sheru_") as tmp_str:
        tmp_dir = Path(tmp_str)
        ass_file = tmp_dir / "subtitles.ass"

        all_cues: list[tuple[float, float, str]] = []
        offset = 0.0
        for _, vo in scene_assets:
            all_cues.extend(_words_to_hormozi_events(vo.words, offset, vo.duration))
            offset += vo.duration
        _write_ass_file(ass_file, all_cues)

        cmd: list[str] = ["ffmpeg", "-y"]
        filter_parts: list[str] = []
        v_labels: list[str] = []
        a_labels: list[str] = []

        n = len(scene_assets)
        for idx, (img_path, vo) in enumerate(scene_assets):
            dur = max(0.5, vo.duration)
            cmd.extend(["-i", str(img_path.resolve())])
            kb = _ken_burns_filter(idx, dur)
            filter_parts.append(f"[{idx}:v]{kb}[v{idx}]")
            v_labels.append(f"[v{idx}]")

        for idx, (_, vo) in enumerate(scene_assets):
            a_idx = n + idx
            cmd.extend(["-i", str(vo.audio_path.resolve())])
            filter_parts.append(
                f"[{a_idx}:a]aformat=sample_rates=44100:channel_layouts=stereo,"
                f"atrim=0:{max(0.5, vo.duration):.3f},asetpts=PTS-STARTPTS[a{idx}]"
            )
            a_labels.append(f"[a{idx}]")

        filter_parts.append(
            f"{''.join(v_labels)}concat=n={n}:v=1:a=0,ass=subtitles.ass[vout]"
        )
        filter_parts.append(
            f"{''.join(a_labels)}concat=n={n}:v=0:a=1,loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
        )

        cmd.extend(
            [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ar",
                "44100",
                "-movflags",
                "+faststart",
                str(output_path.resolve()),
            ]
        )

        logger.info("Rendering Sheru Bhai 3D Short '%s' (%d scenes, %.1fs)", title, n, offset)
        proc = subprocess.run(cmd, cwd=str(tmp_dir), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg Sheru Bhai render failed:\n{proc.stderr}")

    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info("Rendered Sheru Bhai Short: %s (%.2f MB)", output_path.name, size_mb)
    return output_path
