"""Crash-safe SQLite + JSON state store for ``tt-microscopy live``."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class LiveStateStore:
    """Persist movie progress, QC metrics, 2D class rounds, and events across restarts.

    SQLite (WAL mode) is the source of truth for crash recovery; an atomic
    ``live_state.json`` summary snapshot is also updated so external tools and
    ``tt-microscopy live status`` can read state without locking the database.
    """

    def __init__(self, out_dir: str | Path) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.out_dir / "live_state.sqlite3"
        self.json_path = self.out_dir / "live_state.json"
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS session_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS movies (
                    movie_id TEXT PRIMARY KEY,
                    path TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    mtime REAL NOT NULL DEFAULT 0.0,
                    discovered_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    micrograph_path TEXT,
                    denoised_path TEXT,
                    coords_path TEXT,
                    total_motion_a REAL,
                    early_motion_a REAL,
                    late_motion_a REAL,
                    drift_trajectory_json TEXT,
                    defocus_u_a REAL,
                    defocus_v_a REAL,
                    defocus_angle_deg REAL,
                    astigmatism_a REAL,
                    ctf_max_res_a REAL,
                    ctf_fit_cc REAL,
                    ice_score REAL,
                    qc_pass INTEGER,
                    qc_reasons_json TEXT,
                    num_particles INTEGER NOT NULL DEFAULT 0,
                    pick_round INTEGER NOT NULL DEFAULT 1,
                    elapsed_motioncorr_s REAL,
                    elapsed_ctf_s REAL,
                    elapsed_pick_s REAL,
                    error TEXT,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS class2d_rounds (
                    round_num INTEGER PRIMARY KEY,
                    status TEXT NOT NULL,
                    trigger_movies INTEGER NOT NULL DEFAULT 0,
                    trigger_particles INTEGER NOT NULL DEFAULT 0,
                    mrcs_path TEXT,
                    model_star_path TEXT,
                    data_star_path TEXT,
                    selected_star_path TEXT,
                    num_classes INTEGER NOT NULL DEFAULT 0,
                    num_selected_classes INTEGER NOT NULL DEFAULT 0,
                    num_selected_particles INTEGER NOT NULL DEFAULT 0,
                    mean_selected_score REAL,
                    elapsed_s REAL,
                    classes_json TEXT,
                    error TEXT,
                    created_at REAL NOT NULL,
                    finished_at REAL
                );

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    level TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    message TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def set_meta(self, key: str, value: Any) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO session_meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, json.dumps(value)),
            )
            self._conn.commit()

    def get_meta(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._conn.execute("SELECT value FROM session_meta WHERE key = ?", (key,)).fetchone()
            if row is None:
                return default
            return json.loads(row["value"])

    def log_event(self, stage: str, message: str, *, level: str = "info") -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO events(ts, level, stage, message) VALUES(?, ?, ?, ?)",
                (time.time(), level, stage, message),
            )
            # Keep event log bounded
            self._conn.execute(
                "DELETE FROM events WHERE id NOT IN (SELECT id FROM events ORDER BY id DESC LIMIT 500)"
            )
            self._conn.commit()

    def get_events(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, ts, level, stage, message FROM events ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def known_movie_ids(self) -> set[str]:
        with self._lock:
            rows = self._conn.execute("SELECT movie_id FROM movies").fetchall()
            return {str(r["movie_id"]) for r in rows}

    def register_movie(self, movie_id: str, path: str | Path, size_bytes: int, mtime: float) -> bool:
        """Insert a newly stable movie if not already tracked. Returns True if newly added."""
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO movies(
                    movie_id, path, size_bytes, mtime, discovered_at, status, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'queued', ?)
                """,
                (movie_id, str(path), int(size_bytes), float(mtime), now, now),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def recover_in_flight(self) -> list[dict[str, Any]]:
        """Reset any interrupted in-flight movies from a prior crash back to ``queued``.

        Finished (``done`` / ``rejected`` / ``failed``) movies are never reprocessed.
        Returns all movies currently in ``queued`` status so the session can enqueue them.
        """
        now = time.time()
        with self._lock:
            self._conn.execute(
                "UPDATE movies SET status = 'queued', updated_at = ? "
                "WHERE status IN ('motioncorr', 'ctf', 'picking')",
                (now,),
            )
            self._conn.commit()
            rows = self._conn.execute(
                "SELECT * FROM movies WHERE status = 'queued' ORDER BY discovered_at ASC"
            ).fetchall()
            return [self._row_to_movie(r) for r in rows]

    def update_movie(self, movie_id: str, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = time.time()
        if "drift_trajectory" in fields:
            fields["drift_trajectory_json"] = json.dumps(fields.pop("drift_trajectory"))
        if "qc_reasons" in fields:
            fields["qc_reasons_json"] = json.dumps(fields.pop("qc_reasons"))
        if "qc_pass" in fields and fields["qc_pass"] is not None:
            fields["qc_pass"] = 1 if fields["qc_pass"] else 0

        cols = ", ".join(f"{k} = ?" for k in fields.keys())
        vals = list(fields.values()) + [movie_id]
        with self._lock:
            self._conn.execute(f"UPDATE movies SET {cols} WHERE movie_id = ?", vals)
            self._conn.commit()

    def get_movie(self, movie_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM movies WHERE movie_id = ?", (movie_id,)).fetchone()
            return self._row_to_movie(row) if row is not None else None

    def list_movies(self, *, status: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM movies"
        params: list[Any] = []
        if status is not None:
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY discovered_at DESC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
            return [self._row_to_movie(r) for r in rows]

    def completed_movies(self, *, qc_only: bool = True) -> list[dict[str, Any]]:
        query = "SELECT * FROM movies WHERE status = 'done'"
        if qc_only:
            query += " AND qc_pass = 1"
        query += " ORDER BY discovered_at ASC"
        with self._lock:
            rows = self._conn.execute(query).fetchall()
            return [self._row_to_movie(r) for r in rows]

    def record_class2d_round(
        self,
        round_num: int,
        *,
        status: str,
        trigger_movies: int = 0,
        trigger_particles: int = 0,
        mrcs_path: str | None = None,
        model_star_path: str | None = None,
        data_star_path: str | None = None,
        selected_star_path: str | None = None,
        num_classes: int = 0,
        num_selected_classes: int = 0,
        num_selected_particles: int = 0,
        mean_selected_score: float | None = None,
        elapsed_s: float | None = None,
        classes: list[dict[str, Any]] | None = None,
        error: str | None = None,
        finished: bool = False,
    ) -> None:
        now = time.time()
        classes_json = json.dumps(classes) if classes is not None else None
        finished_at = now if finished else None
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO class2d_rounds(
                    round_num, status, trigger_movies, trigger_particles,
                    mrcs_path, model_star_path, data_star_path, selected_star_path,
                    num_classes, num_selected_classes, num_selected_particles,
                    mean_selected_score, elapsed_s, classes_json, error, created_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(round_num) DO UPDATE SET
                    status=excluded.status,
                    trigger_movies=excluded.trigger_movies,
                    trigger_particles=excluded.trigger_particles,
                    mrcs_path=COALESCE(excluded.mrcs_path, class2d_rounds.mrcs_path),
                    model_star_path=COALESCE(excluded.model_star_path, class2d_rounds.model_star_path),
                    data_star_path=COALESCE(excluded.data_star_path, class2d_rounds.data_star_path),
                    selected_star_path=COALESCE(excluded.selected_star_path, class2d_rounds.selected_star_path),
                    num_classes=excluded.num_classes,
                    num_selected_classes=excluded.num_selected_classes,
                    num_selected_particles=excluded.num_selected_particles,
                    mean_selected_score=excluded.mean_selected_score,
                    elapsed_s=excluded.elapsed_s,
                    classes_json=COALESCE(excluded.classes_json, class2d_rounds.classes_json),
                    error=excluded.error,
                    finished_at=COALESCE(excluded.finished_at, class2d_rounds.finished_at)
                """,
                (
                    int(round_num),
                    status,
                    int(trigger_movies),
                    int(trigger_particles),
                    mrcs_path,
                    model_star_path,
                    data_star_path,
                    selected_star_path,
                    int(num_classes),
                    int(num_selected_classes),
                    int(num_selected_particles),
                    mean_selected_score,
                    elapsed_s,
                    classes_json,
                    error,
                    now,
                    finished_at,
                ),
            )
            self._conn.commit()

    def list_class2d_rounds(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM class2d_rounds ORDER BY round_num ASC").fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["classes"] = json.loads(d.pop("classes_json") or "[]")
                out.append(d)
            return out

    def latest_class2d_round(self) -> dict[str, Any] | None:
        rounds = self.list_class2d_rounds()
        for rnd in reversed(rounds):
            if rnd["status"] == "done":
                return rnd
        return rounds[-1] if rounds else None

    def summary_stats(self) -> dict[str, Any]:
        with self._lock:
            counts_rows = self._conn.execute(
                "SELECT status, COUNT(*) AS n FROM movies GROUP BY status"
            ).fetchall()
            counts = {str(r["status"]): int(r["n"]) for r in counts_rows}
            agg = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done_n,
                    SUM(CASE WHEN status = 'done' AND qc_pass = 1 THEN 1 ELSE 0 END) AS qc_pass_n,
                    SUM(CASE WHEN status = 'done' AND qc_pass = 0 THEN 1 ELSE 0 END) AS qc_fail_n,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed_n,
                    COALESCE(SUM(CASE WHEN status = 'done' AND qc_pass = 1 THEN num_particles ELSE 0 END), 0) AS qc_particles,
                    COALESCE(SUM(num_particles), 0) AS total_particles
                FROM movies
                """
            ).fetchone()
            done_n = int(agg["done_n"] or 0)
            qc_pass_n = int(agg["qc_pass_n"] or 0)
            return {
                "counts_by_status": counts,
                "total_movies": int(agg["total"] or 0),
                "done_movies": done_n,
                "qc_pass_movies": qc_pass_n,
                "qc_fail_movies": int(agg["qc_fail_n"] or 0),
                "failed_movies": int(agg["failed_n"] or 0),
                "qc_pass_rate_pct": round(100.0 * qc_pass_n / done_n, 1) if done_n > 0 else 100.0,
                "total_particles": int(agg["total_particles"] or 0),
                "qc_particles": int(agg["qc_particles"] or 0),
            }

    def write_json_snapshot(self, snapshot: dict[str, Any]) -> Path:
        tmp = self.json_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(snapshot, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        tmp.replace(self.json_path)
        return self.json_path

    @staticmethod
    def _row_to_movie(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["drift_trajectory"] = json.loads(d.pop("drift_trajectory_json") or "[]")
        d["qc_reasons"] = json.loads(d.pop("qc_reasons_json") or "[]")
        if d["qc_pass"] is not None:
            d["qc_pass"] = bool(d["qc_pass"])
        return d
