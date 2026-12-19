"""Twitch Helix API helpers for M1 fetch.

- App token via client credentials
- User ID by login
- Latest archive VOD for a user
- Viewer clips for a VOD's time range
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Optional

import requests


BASE_URL = "https://api.twitch.tv/helix"
TOKEN_URL = "https://id.twitch.tv/oauth2/token"


class TwitchAPIError(RuntimeError):
    pass


@dataclass
class AppToken:
    access_token: str
    expires_at: float  # epoch seconds


@dataclass
class Clip:
    id: str
    title: str
    url: str
    broadcaster_id: str
    broadcaster_name: str
    created_at: str
    view_count: int
    duration: float  # seconds
    vod_offset: Optional[float] = None  # seconds into the source VOD


@dataclass
class VOD:
    id: str
    title: str
    url: str
    duration: float  # seconds
    published_at: str
    viewer_count: int
    muted_segments: list[dict] = field(default_factory=list)  # [{offset, duration}]


class TwitchAPI:
    def __init__(self, client_id: str, client_secret: str):
        self.client_id = client_id
        self.client_secret = client_secret
        self._token: Optional[AppToken] = None

    # ---- auth ----

    def _headers(self) -> dict[str, str]:
        if not self._token or time.time() > self._token.expires_at - 60:
            self._fetch_token()
        return {
            "Client-ID": self.client_id,
            "Authorization": f"Bearer {self._token.access_token}",
        }

    def _fetch_token(self) -> None:
        r = requests.post(
            TOKEN_URL,
            params={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "grant_type": "client_credentials",
            },
            timeout=30,
        )
        if r.status_code != 200:
            raise TwitchAPIError(
                f"app token failed (HTTP {r.status_code}): {r.text.strip()}"
            )
        data = r.json()
        self._token = AppToken(
            access_token=data["access_token"],
            expires_at=time.time() + float(data.get("expires_in", 3600)),
        )

    # ---- user ----

    def user_id_by_login(self, login: str) -> str:
        r = requests.get(
            f"{BASE_URL}/users",
            params={"login": login},
            headers=self._headers(),
            timeout=30,
        )
        if r.status_code != 200:
            raise TwitchAPIError(
                f"user lookup failed (HTTP {r.status_code}): {r.text.strip()}"
            )
        data = r.json().get("data", [])
        if not data:
            raise TwitchAPIError(f"no Twitch user found for login '{login}'")
        return data[0]["id"]

    # ---- VODs ----

    def latest_archive_vod(self, user_id: str) -> VOD:
        r = requests.get(
            f"{BASE_URL}/videos",
            params={"user_id": user_id, "type": "archive", "first": 1},
            headers=self._headers(),
            timeout=30,
        )
        if r.status_code != 200:
            raise TwitchAPIError(
                f"vod lookup failed (HTTP {r.status_code}): {r.text.strip()}"
            )
        items = r.json().get("data", [])
        if not items:
            raise TwitchAPIError(f"no archive VODs found for user {user_id}")
        v = items[0]
        duration_s = self._parse_duration(v.get("duration", "0s"))
        return VOD(
            id=v["id"],
            title=v["title"],
            url=v["url"],
            duration=duration_s,
            published_at=v["published_at"],
            viewer_count=v.get("view_count", 0),
            muted_segments=v.get("muted_segments", []),
        )

    def latest_finished_vod(self, user_id: str) -> VOD:
        """Newest archive VOD, skipping the one still being recorded if live."""
        def get(path: str, params: dict) -> list:
            r = requests.get(f"{BASE_URL}/{path}", params=params,
                             headers=self._headers(), timeout=30)
            if r.status_code != 200:
                raise TwitchAPIError(f"{path} lookup failed (HTTP {r.status_code}): {r.text.strip()}")
            return r.json().get("data", [])

        live = {s["id"] for s in get("streams", {"user_id": user_id})}
        for v in get("videos", {"user_id": user_id, "type": "archive", "first": 5}):
            if v.get("stream_id") not in live:
                return VOD(
                    id=v["id"], title=v["title"], url=v["url"],
                    duration=self._parse_duration(v.get("duration", "0s")),
                    published_at=v["published_at"], viewer_count=v.get("view_count", 0),
                    muted_segments=v.get("muted_segments") or [],
                )
        raise TwitchAPIError(f"no finished archive VODs found for user {user_id}")

    @staticmethod
    def _parse_duration(duration: str) -> float:
        """Parse Twitch duration like '1h23m45s' into seconds."""
        total = 0.0
        num = ""
        for ch in duration:
            if ch.isdigit():
                num += ch
            else:
                if not num:
                    continue
                if ch == "h":
                    total += float(num) * 3600
                elif ch == "m":
                    total += float(num) * 60
                elif ch == "s":
                    total += float(num)
                num = ""
        return total

    # ---- clips ----

    def viewer_clips_for_vod(
        self, broadcaster_id: str, vod: VOD
    ) -> list[Clip]:
        """Fetch clips whose created_at falls within the VOD's time range."""
        start = datetime.fromisoformat(vod.published_at.replace("Z", "+00:00"))
        end = start + timedelta(seconds=vod.duration)

        clips: list[Clip] = []
        cursor: Optional[str] = None
        while True:
            params: dict[str, str] = {
                "broadcaster_id": broadcaster_id,
                "started_at": start.isoformat(),
                "ended_at": end.isoformat(),
                "first": "100",
            }
            if cursor:
                params["after"] = cursor
            r = requests.get(
                f"{BASE_URL}/clips",
                params=params,
                headers=self._headers(),
                timeout=30,
            )
            if r.status_code != 200:
                raise TwitchAPIError(
                    f"clips lookup failed (HTTP {r.status_code}): {r.text.strip()}"
                )
            data = r.json()
            for c in data.get("data", []):
                clips.append(
                    Clip(
                        id=c["id"],
                        title=c["title"],
                        url=c["url"],
                        broadcaster_id=c["broadcaster_id"],
                        broadcaster_name=c["broadcaster_name"],
                        created_at=c["created_at"],
                        view_count=c.get("view_count", 0),
                        duration=c.get("duration", 0.0),
                    )
                )
            cursor = data.get("pagination", {}).get("cursor")
            if not cursor:
                break
        return clips


def enrich_clips_with_vod_offset(
    clips: list[Clip], vod_start: datetime
) -> None:
    """Fill clip.vod_offset (seconds into the VOD) from created_at."""
    for c in clips:
        created = datetime.fromisoformat(c.created_at.replace("Z", "+00:00"))
        c.vod_offset = (created - vod_start).total_seconds()
