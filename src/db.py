"""SQLite state management for source videos, queued Shorts, and upload slots."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class StateDB:
    """Thread-safe SQLite persistence layer for the automation pipeline."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.execute("PRAGMA journal_mode = WAL;")
        self.init_db()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            try:
                yield cur
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def init_db(self) -> None:
        """Create tables and indexes if they do not exist."""
        with self._tx() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS source_videos (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT UNIQUE NOT NULL,
                    file_name TEXT NOT NULL,
                    file_hash TEXT,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    processed_at TEXT
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS queued_shorts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_video_id INTEGER REFERENCES source_videos(id) ON DELETE SET NULL,
                    file_path TEXT UNIQUE NOT NULL,
                    thumbnail_path TEXT,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    tags TEXT NOT NULL,
                    start_time REAL NOT NULL,
                    end_time REAL NOT NULL,
                    duration REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    youtube_video_id TEXT,
                    scheduled_publish_at TEXT,
                    slot_date_ist TEXT,
                    slot_time_ist TEXT,
                    error_message TEXT,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    uploaded_at TEXT
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS upload_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    short_id INTEGER REFERENCES queued_shorts(id) ON DELETE SET NULL,
                    youtube_video_id TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    privacy_status TEXT NOT NULL,
                    scheduled_publish_at TEXT,
                    slot_date_ist TEXT NOT NULL,
                    slot_time_ist TEXT NOT NULL,
                    uploaded_at TEXT NOT NULL
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_shorts_status ON queued_shorts(status);"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_history_slot ON upload_history(slot_date_ist, slot_time_ist);"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS downloaded_urls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT UNIQUE NOT NULL,
                    file_path TEXT,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    downloaded_at TEXT
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_downloaded_urls_status ON downloaded_urls(status);"
            )
            # Safe migration for existing databases created before thumbnail_path was added
            cols = {
                row["name"]
                for row in cur.execute("PRAGMA table_info(queued_shorts);").fetchall()
            }
            if "thumbnail_path" not in cols:
                cur.execute("ALTER TABLE queued_shorts ADD COLUMN thumbnail_path TEXT;")

    def is_video_processed(self, file_path: str, file_hash: str | None = None) -> bool:
        """Return True if a source video (by path or hash) was already processed or is in progress."""
        with self._lock:
            if file_hash:
                row = self._conn.execute(
                    """
                    SELECT id FROM source_videos
                    WHERE (file_path = ? OR file_hash = ?)
                      AND status IN ('PROCESSING', 'PROCESSED')
                    LIMIT 1
                    """,
                    (file_path, file_hash),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT id FROM source_videos
                    WHERE file_path = ? AND status IN ('PROCESSING', 'PROCESSED')
                    LIMIT 1
                    """,
                    (file_path,),
                ).fetchone()
            return row is not None

    def register_source_video(
        self, file_path: str, file_name: str, file_hash: str | None = None
    ) -> int:
        """Insert or reset a source video record to PROCESSING and return its ID."""
        now = _utc_now_iso()
        with self._tx() as cur:
            existing = cur.execute(
                "SELECT id FROM source_videos WHERE file_path = ?", (file_path,)
            ).fetchone()
            if existing:
                cur.execute(
                    """
                    UPDATE source_videos
                    SET file_name = ?, file_hash = ?, status = 'PROCESSING',
                        error_message = NULL, processed_at = NULL
                    WHERE id = ?
                    """,
                    (file_name, file_hash, existing["id"]),
                )
                return int(existing["id"])

            cur.execute(
                """
                INSERT INTO source_videos (file_path, file_name, file_hash, status, created_at)
                VALUES (?, ?, ?, 'PROCESSING', ?)
                """,
                (file_path, file_name, file_hash, now),
            )
            return int(cur.lastrowid)

    def mark_source_video_status(
        self, video_id: int, status: str, error_message: str | None = None
    ) -> None:
        """Update a source video's status (`PROCESSED` or `FAILED`)."""
        processed_at = _utc_now_iso() if status == "PROCESSED" else None
        with self._tx() as cur:
            cur.execute(
                """
                UPDATE source_videos
                SET status = ?, error_message = ?, processed_at = ?
                WHERE id = ?
                """,
                (status, error_message, processed_at, video_id),
            )

    def add_queued_short(
        self,
        source_video_id: int | None,
        file_path: str,
        title: str,
        description: str,
        tags: list[str],
        start_time: float,
        end_time: float,
        thumbnail_path: str | None = None,
    ) -> int:
        """Register a newly rendered Short in `PENDING` state."""
        now = _utc_now_iso()
        duration = round(max(0.0, end_time - start_time), 2)
        with self._tx() as cur:
            cur.execute(
                """
                INSERT INTO queued_shorts (
                    source_video_id, file_path, thumbnail_path, title, description, tags,
                    start_time, end_time, duration, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
                """,
                (
                    source_video_id,
                    file_path,
                    thumbnail_path,
                    title,
                    description,
                    json.dumps(tags, ensure_ascii=False),
                    start_time,
                    end_time,
                    duration,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_pending_shorts(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Fetch Shorts ready to upload (`PENDING` or retryable `FAILED`), oldest first."""
        query = """
            SELECT * FROM queued_shorts
            WHERE status = 'PENDING'
            ORDER BY id ASC
        """
        params: tuple[Any, ...] = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (limit,)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["tags"] = json.loads(item["tags"])
            except Exception:
                item["tags"] = []
            result.append(item)
        return result

    def mark_short_uploading(self, short_id: int) -> None:
        with self._tx() as cur:
            cur.execute(
                "UPDATE queued_shorts SET status = 'UPLOADING', error_message = NULL WHERE id = ?",
                (short_id,),
            )

    def reset_short_to_pending(self, short_id: int, error_message: str | None = None) -> None:
        """Return a Short to PENDING after a transient or quota deferral."""
        with self._tx() as cur:
            cur.execute(
                """
                UPDATE queued_shorts
                SET status = 'PENDING', error_message = ?, retry_count = retry_count + 1
                WHERE id = ?
                """,
                (error_message, short_id),
            )

    def mark_short_uploaded(
        self,
        short_id: int,
        youtube_video_id: str,
        scheduled_publish_at: str | None,
        slot_date_ist: str,
        slot_time_ist: str,
        mode: str,
        privacy_status: str,
    ) -> None:
        """Mark Short as UPLOADED and record slot usage in `upload_history`."""
        now = _utc_now_iso()
        with self._tx() as cur:
            cur.execute(
                """
                UPDATE queued_shorts
                SET status = 'UPLOADED',
                    youtube_video_id = ?,
                    scheduled_publish_at = ?,
                    slot_date_ist = ?,
                    slot_time_ist = ?,
                    error_message = NULL,
                    uploaded_at = ?
                WHERE id = ?
                """,
                (
                    youtube_video_id,
                    scheduled_publish_at,
                    slot_date_ist,
                    slot_time_ist,
                    now,
                    short_id,
                ),
            )
            cur.execute(
                """
                INSERT INTO upload_history (
                    short_id, youtube_video_id, mode, privacy_status,
                    scheduled_publish_at, slot_date_ist, slot_time_ist, uploaded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    short_id,
                    youtube_video_id,
                    mode,
                    privacy_status,
                    scheduled_publish_at,
                    slot_date_ist,
                    slot_time_ist,
                    now,
                ),
            )

    def mark_short_failed(self, short_id: int, error_message: str) -> None:
        with self._tx() as cur:
            cur.execute(
                """
                UPDATE queued_shorts
                SET status = 'FAILED', error_message = ?, retry_count = retry_count + 1
                WHERE id = ?
                """,
                (error_message, short_id),
            )

    def get_occupied_slots(self) -> set[tuple[str, str]]:
        """Return all `(slot_date_ist, slot_time_ist)` pairs already claimed."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT slot_date_ist, slot_time_ist FROM upload_history"
            ).fetchall()
        return {(r["slot_date_ist"], r["slot_time_ist"]) for r in rows}

    def get_daily_slot_count(self, date_ist: str) -> int:
        """Count how many Shorts are scheduled or uploaded for a given `YYYY-MM-DD` IST date."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM upload_history WHERE slot_date_ist = ?",
                (date_ist,),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def get_uploads_made_today_utc(self) -> int:
        """Count actual API uploads performed on the current UTC date (for quota awareness)."""
        today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM upload_history WHERE uploaded_at LIKE ?",
                (f"{today_utc}%",),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def get_stats(self) -> dict[str, Any]:
        """Return summary counts for monitoring and `--dry-run` checks."""
        with self._lock:
            src_rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM source_videos GROUP BY status"
            ).fetchall()
            short_rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM queued_shorts GROUP BY status"
            ).fetchall()
            hist_count = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM upload_history"
            ).fetchone()["cnt"]
            url_rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM downloaded_urls GROUP BY status"
            ).fetchall()

        return {
            "source_videos": {r["status"]: r["cnt"] for r in src_rows},
            "queued_shorts": {r["status"]: r["cnt"] for r in short_rows},
            "downloaded_urls": {r["status"]: r["cnt"] for r in url_rows},
            "total_uploads": int(hist_count),
        }

    def is_url_downloaded(self, url: str) -> bool:
        """Return True if `url` was already downloaded or is currently downloading."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT id FROM downloaded_urls
                WHERE url = ? AND status IN ('DOWNLOADING', 'DOWNLOADED')
                LIMIT 1
                """,
                (url,),
            ).fetchone()
        return row is not None

    def register_download_url(self, url: str) -> int:
        """Insert or reset a URL record to DOWNLOADING and return its ID."""
        now = _utc_now_iso()
        with self._tx() as cur:
            existing = cur.execute(
                "SELECT id FROM downloaded_urls WHERE url = ?", (url,)
            ).fetchone()
            if existing:
                cur.execute(
                    """
                    UPDATE downloaded_urls
                    SET status = 'DOWNLOADING', error_message = NULL, downloaded_at = NULL
                    WHERE id = ?
                    """,
                    (existing["id"],),
                )
                return int(existing["id"])

            cur.execute(
                """
                INSERT INTO downloaded_urls (url, status, created_at)
                VALUES (?, 'DOWNLOADING', ?)
                """,
                (url, now),
            )
            return int(cur.lastrowid)

    def mark_url_downloaded(self, url_id: int, file_path: str) -> None:
        """Mark URL as DOWNLOADED with the saved MP4 path."""
        now = _utc_now_iso()
        with self._tx() as cur:
            cur.execute(
                """
                UPDATE downloaded_urls
                SET status = 'DOWNLOADED', file_path = ?, error_message = NULL, downloaded_at = ?
                WHERE id = ?
                """,
                (file_path, now, url_id),
            )

    def mark_url_failed(self, url_id: int, error_message: str) -> None:
        """Mark URL download as FAILED."""
        with self._tx() as cur:
            cur.execute(
                """
                UPDATE downloaded_urls
                SET status = 'FAILED', error_message = ?
                WHERE id = ?
                """,
                (error_message, url_id),
            )
