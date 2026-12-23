"""Injury report ingestion from ESPN JSON API and optional official NBA PDF."""

import argparse
import logging
import re
from datetime import UTC, date, datetime
from io import BytesIO

import httpx
import pdfplumber

from src.config import settings
from src.ingestion.db import ensure_bronze_tables, get_engine, insert_injuries
from src.ingestion.nba_client import call_with_retry
from src.ingestion.schemas import InjuryReportRaw

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"

# Map ESPN / alternate abbreviations to canonical NBA 3-letter tricodes
TEAM_ABBR_MAP: dict[str, str] = {
    "GS": "GSW",
    "NO": "NOP",
    "NY": "NYK",
    "SA": "SAS",
    "UTAH": "UTA",
    "WSH": "WAS",
    "PHO": "PHX",
    "BKN": "BKN",
    "BRK": "BKN",
    "CHO": "CHA",
}

_NBA_PDF_STATUS_RE = re.compile(
    r"^(?P<player>[A-Za-zÀ-ÖØ-öø-ÿ'.,\-\s]+?)\s+"
    r"(?P<status>Out|Doubtful|Questionable|Probable)\b\s*(?P<detail>.*)$"
)

_TEAM_NAME_TO_TRICODE: dict[str, str] = {
    "Atlanta Hawks": "ATL",
    "Boston Celtics": "BOS",
    "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW",
    "Houston Rockets": "HOU",
    "Indiana Pacers": "IND",
    "LA Clippers": "LAC",
    "Los Angeles Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}


def normalize_team_abbreviation(abbr: str) -> str:
    """Normalize external team abbreviations into canonical NBA 3-letter tricodes."""
    cleaned = abbr.strip().upper()
    return TEAM_ABBR_MAP.get(cleaned, cleaned)


def parse_espn_injuries_payload(
    payload: dict,
    report_date: date,
    fetched_at: datetime,
) -> list[InjuryReportRaw]:
    """Parse ESPN NBA injuries JSON response into validated InjuryReportRaw records."""
    records: list[InjuryReportRaw] = []
    for team_block in payload.get("injuries", []):
        team_name = team_block.get("displayName", "")
        team_fallback = _TEAM_NAME_TO_TRICODE.get(team_name, "")

        for item in team_block.get("injuries", []):
            athlete = item.get("athlete", {})
            player_name = (athlete.get("displayName") or "").strip()
            raw_abbr = (athlete.get("team", {}).get("abbreviation") or team_fallback).strip()
            raw_status = (item.get("status") or "").strip()
            if not player_name or not raw_abbr or not raw_status:
                continue

            team_abbr = normalize_team_abbreviation(raw_abbr)
            detail = (item.get("shortComment") or item.get("longComment") or "").strip() or None
            try:
                records.append(
                    InjuryReportRaw(
                        report_date=report_date,
                        fetched_at=fetched_at,
                        source="espn",
                        team_abbreviation=team_abbr,
                        player_name=player_name,
                        status=raw_status,
                        detail=detail,
                    )
                )
            except ValueError as exc:
                logger.debug("Skipping unrecognized ESPN injury row (%s): %s", player_name, exc)
    return records


def fetch_espn_injuries(
    report_date: date | None = None,
    fetched_at: datetime | None = None,
    timeout: float = 20.0,
) -> list[InjuryReportRaw]:
    """Fetch current NBA injury report from ESPN JSON API."""
    now = fetched_at or datetime.now(UTC).replace(microsecond=0)
    r_date = report_date or now.date()

    def _get() -> dict:
        resp = httpx.get(ESPN_INJURIES_URL, timeout=timeout)
        resp.raise_for_status()
        return resp.json()

    payload = call_with_retry(_get, description="ESPN NBA injuries JSON", rate_limit_delay=0.0)
    return parse_espn_injuries_payload(payload, report_date=r_date, fetched_at=now)


def parse_nba_injury_pdf(
    pdf_bytes: bytes,
    report_date: date,
    fetched_at: datetime,
) -> list[InjuryReportRaw]:
    """Parse an official NBA injury report PDF using pdfplumber."""
    records: list[InjuryReportRaw] = []
    current_team: str | None = None

    with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            for raw_line in text.splitlines():
                line = " ".join(raw_line.split())
                if not line:
                    continue

                for full_name, tricode in _TEAM_NAME_TO_TRICODE.items():
                    if full_name in line:
                        current_team = tricode
                        line = line.split(full_name, 1)[1].strip()
                        break

                if not current_team:
                    continue

                match = _NBA_PDF_STATUS_RE.match(line)
                if not match:
                    continue

                raw_player = match.group("player").strip(" ,")
                if "," in raw_player:
                    last, first = [part.strip() for part in raw_player.split(",", 1)]
                    player_name = f"{first} {last}".strip()
                else:
                    player_name = raw_player

                records.append(
                    InjuryReportRaw(
                        report_date=report_date,
                        fetched_at=fetched_at,
                        source="nba_pdf",
                        team_abbreviation=current_team,
                        player_name=player_name,
                        status=match.group("status"),
                        detail=match.group("detail").strip() or None,
                    )
                )
    return records


def sync_injuries(pdf_url: str | None = None) -> int:
    """Fetch current injury snapshot (ESPN JSON, or optional NBA PDF) and insert into Bronze."""
    now = datetime.now(UTC).replace(microsecond=0)
    report_date = now.date()

    if pdf_url:
        def _get_pdf() -> bytes:
            resp = httpx.get(pdf_url, timeout=30.0)
            resp.raise_for_status()
            return resp.content

        pdf_bytes = call_with_retry(_get_pdf, description="NBA injury PDF", rate_limit_delay=0.0)
        records = parse_nba_injury_pdf(pdf_bytes, report_date=report_date, fetched_at=now)
    else:
        records = fetch_espn_injuries(report_date=report_date, fetched_at=now)

    engine = get_engine()
    ensure_bronze_tables(engine)
    inserted = insert_injuries(engine, records)
    logger.info("Injuries sync complete: %d records extracted, %d inserted.", len(records), inserted)
    return inserted


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest current NBA injury report into Bronze.")
    parser.add_argument(
        "--pdf-url",
        default=None,
        help="Optional official NBA injury report PDF URL (defaults to ESPN JSON API).",
    )
    args = parser.parse_args()
    sync_injuries(pdf_url=args.pdf_url)


if __name__ == "__main__":
    main()
