"""Episode replay repository storing compressed After-Action Review (AAR) telemetry."""

import json
import zlib
from typing import Any

from src.database.config import JSON_SEPARATORS
from src.database.db import Database


class ReplayRepository:
    """Persists and retrieves compressed episode replays and AAR scorecards."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def save_replay(
        self,
        scenario_name: str,
        seed: int,
        roe_mode: str,
        winner: str | None,
        total_steps: int,
        summary: dict[str, Any],
        frames: list[dict[str, Any]],
        scenario_id: int | None = None,
    ) -> int:
        """Compress and persist an episode replay record."""
        summary_json = json.dumps(summary, separators=JSON_SEPARATORS, default=str)
        frames_raw = json.dumps(frames, separators=JSON_SEPARATORS, default=str).encode("utf-8")
        frames_blob = zlib.compress(frames_raw, level=6)

        query = """
        INSERT INTO episode_replays (
            scenario_id, scenario_name, seed, roe_mode, winner,
            total_steps, summary_json, frames_blob
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
        """
        params = (
            scenario_id,
            scenario_name,
            int(seed),
            roe_mode,
            winner,
            int(total_steps),
            summary_json,
            frames_blob,
        )
        return self.db.execute(query, params)

    def list_replays(self, limit: int = 50) -> list[dict[str, Any]]:
        """List recent episode replay metadata without decompressing frame blobs."""
        query = """
        SELECT replay_id, scenario_id, scenario_name, seed, roe_mode,
               winner, total_steps, summary_json, created_at
        FROM episode_replays
        ORDER BY replay_id DESC
        LIMIT ?;
        """
        rows = self.db.fetch_all(query, (int(limit),))
        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            if isinstance(item.get("summary_json"), str):
                item["summary"] = json.loads(item["summary_json"])
            else:
                item["summary"] = {}
            item.pop("summary_json", None)
            results.append(item)
        return results

    def get_replay(self, replay_id: int) -> dict[str, Any] | None:
        """Retrieve a full replay including decompressed telemetry frames."""
        query = "SELECT * FROM episode_replays WHERE replay_id = ?;"
        row = self.db.fetch_one(query, (int(replay_id),))
        if row is None:
            return None

        res = dict(row)
        summary_raw = res.pop("summary_json", "{}")
        res["summary"] = json.loads(summary_raw) if isinstance(summary_raw, str) else {}

        blob = res.pop("frames_blob", b"")
        if blob:
            try:
                decompressed = zlib.decompress(blob).decode("utf-8")
                res["frames"] = json.loads(decompressed)
            except Exception:
                res["frames"] = []
        else:
            res["frames"] = []
        return res

    def delete(self, replay_id: int) -> None:
        """Delete a stored replay record by ID."""
        self.db.execute("DELETE FROM episode_replays WHERE replay_id = ?;", (int(replay_id),))
