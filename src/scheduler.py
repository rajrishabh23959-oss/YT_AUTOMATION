"""IST slot calculator and APScheduler runner for unattended YouTube Shorts uploads."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from src.config import Config
from src.db import StateDB
from src.youtube_uploader import (
    QuotaExceededError,
    get_authenticated_service,
    upload_short,
    upload_via_make_webhook,
)

logger = logging.getLogger(__name__)


def calculate_next_available_slot(
    db: StateDB,
    config: Config,
    now_utc: datetime | None = None,
    lookahead_days: int = 60,
) -> tuple[str, str, str]:
    """Find the next open IST slot respecting `MAX_DAILY_UPLOADS`.

    Returns `(publish_at_utc_iso, slot_date_ist, slot_time_ist)`.
    """
    tz = ZoneInfo(config.timezone)
    current_utc = now_utc or datetime.now(timezone.utc)
    now_local = current_utc.astimezone(tz)
    min_publish_local = now_local + timedelta(minutes=5)

    occupied = db.get_occupied_slots()

    for day_offset in range(lookahead_days):
        day_date = (now_local + timedelta(days=day_offset)).date()
        date_str = day_date.strftime("%Y-%m-%d")

        if db.get_daily_slot_count(date_str) >= config.max_daily_uploads:
            continue

        for slot_str in config.upload_slots_ist:
            if (date_str, slot_str) in occupied:
                continue
            hour, minute = (int(part) for part in slot_str.split(":"))
            slot_local = datetime(
                day_date.year, day_date.month, day_date.day, hour, minute, tzinfo=tz
            )
            if slot_local <= min_publish_local:
                continue

            slot_utc_iso = slot_local.astimezone(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
            return slot_utc_iso, date_str, slot_str

    raise RuntimeError(
        f"No available upload slots found within the next {lookahead_days} days."
    )


class UploadScheduler:
    """Coordinates `schedule_ahead` and `cron_live` YouTube upload workflows."""

    def __init__(self, config: Config, db: StateDB) -> None:
        self.config = config
        self.db = db
        self._scheduler: BackgroundScheduler | None = None
        self._quota_paused_until: datetime | None = None

    def _is_quota_paused(self) -> bool:
        if self._quota_paused_until is None:
            return False
        if datetime.now(timezone.utc) >= self._quota_paused_until:
            self._quota_paused_until = None
            return False
        return True

    def _pause_for_quota(self) -> None:
        # Pause until next UTC midnight + 15 minutes
        now_utc = datetime.now(timezone.utc)
        next_day = (now_utc + timedelta(days=1)).replace(
            hour=0, minute=15, second=0, microsecond=0
        )
        self._quota_paused_until = next_day
        logger.warning(
            "YouTube quota exceeded. Pausing uploads until %s.",
            next_day.strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

    def run_schedule_ahead_pass(self) -> int:
        """Upload all PENDING Shorts immediately as `private` with `publishAt` slots."""
        if self._is_quota_paused():
            logger.info("Skipping upload pass: YouTube quota pause active.")
            return 0

        pending = self.db.get_pending_shorts()
        if not pending:
            return 0

        use_webhook = bool(self.config.make_webhook_url)
        youtube = None if use_webhook else get_authenticated_service(self.config.token_path)
        uploaded_count = 0

        for short in pending:
            short_id = int(short["id"])
            short_path = Path(short["file_path"])
            if not short_path.exists():
                self.db.mark_short_failed(short_id, f"File missing: {short_path}")
                logger.error("Pending Short file missing: %s", short_path)
                continue

            publish_utc_iso, date_ist, slot_ist = calculate_next_available_slot(
                self.db, self.config
            )
            thumb_raw = short.get("thumbnail_path")
            thumb_path = Path(thumb_raw) if thumb_raw else None
            self.db.mark_short_uploading(short_id)
            try:
                if use_webhook:
                    video_id = upload_via_make_webhook(
                        webhook_url=self.config.make_webhook_url,
                        file_path=short_path,
                        title=short["title"],
                        description=short["description"],
                        tags=short["tags"],
                        privacy="public",
                    )
                else:
                    video_id = upload_short(
                        youtube=youtube,
                        file_path=short_path,
                        title=short["title"],
                        description=short["description"],
                        tags=short["tags"],
                        category_id=self.config.youtube_category_id,
                        privacy_status="private",
                        publish_at_utc=publish_utc_iso,
                        thumbnail_path=thumb_path,
                    )
            except QuotaExceededError as exc:
                self.db.reset_short_to_pending(short_id, str(exc))
                self._pause_for_quota()
                break
            except Exception as exc:
                self.db.reset_short_to_pending(short_id, str(exc))
                logger.exception("Failed uploading Short #%d: %s", short_id, exc)
                continue

            self.db.mark_short_uploaded(
                short_id=short_id,
                youtube_video_id=video_id,
                scheduled_publish_at=None if use_webhook else publish_utc_iso,
                slot_date_ist=date_ist,
                slot_time_ist=slot_ist,
                mode="make_webhook" if use_webhook else "schedule_ahead",
                privacy_status="public" if use_webhook else "private",
            )
            uploaded_count += 1
            logger.info(
                "Scheduled Short #%d (%s) for %s %s IST (%s)",
                short_id,
                video_id,
                date_ist,
                slot_ist,
                publish_utc_iso,
            )

        return uploaded_count

    def run_cron_live_slot(self, slot_time_ist: str | None = None) -> int:
        """Upload 1 PENDING Short immediately as `DEFAULT_PRIVACY` for the current IST slot."""
        if self._is_quota_paused():
            logger.info("Skipping cron_live slot: YouTube quota pause active.")
            return 0

        tz = ZoneInfo(self.config.timezone)
        now_local = datetime.now(timezone.utc).astimezone(tz)
        date_ist = now_local.strftime("%Y-%m-%d")
        effective_slot = slot_time_ist or now_local.strftime("%H:%M")

        if self.db.get_daily_slot_count(date_ist) >= self.config.max_daily_uploads:
            logger.info(
                "Daily upload limit (%d) already reached for %s.",
                self.config.max_daily_uploads,
                date_ist,
            )
            return 0

        pending = self.db.get_pending_shorts(limit=1)
        if not pending:
            logger.info("No PENDING Shorts in queue for slot %s IST.", effective_slot)
            return 0

        short = pending[0]
        short_id = int(short["id"])
        short_path = Path(short["file_path"])
        if not short_path.exists():
            self.db.mark_short_failed(short_id, f"File missing: {short_path}")
            logger.error("Pending Short file missing: %s", short_path)
            return 0

        use_webhook = bool(self.config.make_webhook_url)
        youtube = None if use_webhook else get_authenticated_service(self.config.token_path)
        thumb_raw = short.get("thumbnail_path")
        thumb_path = Path(thumb_raw) if thumb_raw else None
        self.db.mark_short_uploading(short_id)
        try:
            if use_webhook:
                video_id = upload_via_make_webhook(
                    webhook_url=self.config.make_webhook_url,
                    file_path=short_path,
                    title=short["title"],
                    description=short["description"],
                    tags=short["tags"],
                    privacy="public",
                )
            else:
                video_id = upload_short(
                    youtube=youtube,
                    file_path=short_path,
                    title=short["title"],
                    description=short["description"],
                    tags=short["tags"],
                    category_id=self.config.youtube_category_id,
                    privacy_status=self.config.default_privacy,
                    publish_at_utc=None,
                    thumbnail_path=thumb_path,
                )
        except QuotaExceededError as exc:
            self.db.reset_short_to_pending(short_id, str(exc))
            self._pause_for_quota()
            return 0
        except Exception as exc:
            self.db.reset_short_to_pending(short_id, str(exc))
            logger.exception("cron_live upload failed for Short #%d: %s", short_id, exc)
            return 0

        self.db.mark_short_uploaded(
            short_id=short_id,
            youtube_video_id=video_id,
            scheduled_publish_at=None,
            slot_date_ist=date_ist,
            slot_time_ist=effective_slot,
            mode="cron_live",
            privacy_status=self.config.default_privacy,
        )
        logger.info(
            "Published Short #%d (%s) live for %s %s IST",
            short_id,
            video_id,
            date_ist,
            effective_slot,
        )
        return 1

    def start(self) -> None:
        """Start APScheduler for `cron_live` (or periodic retry in `schedule_ahead`)."""
        if self._scheduler is not None:
            return

        tz = ZoneInfo(self.config.timezone)
        self._scheduler = BackgroundScheduler(timezone=tz)

        if self.config.upload_mode == "cron_live":
            for slot_str in self.config.upload_slots_ist:
                hour, minute = (int(part) for part in slot_str.split(":"))
                self._scheduler.add_job(
                    self.run_cron_live_slot,
                    trigger=CronTrigger(hour=hour, minute=minute, timezone=tz),
                    kwargs={"slot_time_ist": slot_str},
                    id=f"cron_live_{slot_str}",
                    replace_existing=True,
                    max_instances=1,
                    coalesce=True,
                )
            logger.info(
                "APScheduler started in cron_live mode for %s slots: %s",
                self.config.timezone,
                ", ".join(self.config.upload_slots_ist),
            )
        else:
            # Periodic sweep in schedule_ahead in case a previous upload was deferred
            self._scheduler.add_job(
                self.run_schedule_ahead_pass,
                trigger="interval",
                minutes=15,
                id="schedule_ahead_sweep",
                replace_existing=True,
                max_instances=1,
                coalesce=True,
            )
            logger.info("APScheduler started in schedule_ahead mode.")

        self._scheduler.start()

    def stop(self) -> None:
        if self._scheduler is not None:
            self._scheduler.shutdown(wait=False)
            self._scheduler = None
            logger.info("APScheduler stopped.")
