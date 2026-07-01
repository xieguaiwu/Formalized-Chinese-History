"""CTEXT API client — fetch classical Chinese texts with rate limiting and caching."""
from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

import httpx
from tqdm import tqdm

from fch.data.schema import CorpusDocument
from fch.utils.config import config
from fch.utils.logging import log


class CTEXTClient:
    """Rate-limited CTEXT API client with local XML caching.

    Usage:
        client = CTEXTClient()
        text = client.fetch_text("ctp:han-shu/wu-di-ji")
        chapters = client.fetch_toc("ctp:han-shu")
    """

    def __init__(
        self,
        base_url: str | None = None,
        cache_dir: str | Path | None = None,
        rate_limit_delay: float | None = None,
        timeout: float | None = None,
        api_key: str | None = None,
    ) -> None:
        self.base_url = base_url or config.get("ctext", "base_url", default="https://api.ctext.org")
        self.cache_dir = Path(cache_dir or config.get("ctext", "cache_dir", default="data/raw/ctext_cache"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rate_limit_delay = rate_limit_delay or config.get("ctext", "rate_limit_delay", default=0.5)
        self.timeout = timeout or config.get("ctext", "timeout", default=30.0)
        self.api_key = api_key
        self._client = httpx.Client(timeout=self.timeout)
        self._last_request: float = 0.0

    def _rate_limit(self) -> None:
        """Enforce rate limiting between API calls."""
        elapsed = time.monotonic() - self._last_request
        if elapsed < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - elapsed)

    def _cache_path(self, urn: str) -> Path:
        """Get cache file path for a URN."""
        safe = urn.replace(":", "_").replace("/", "_")
        return self.cache_dir / f"{safe}.xml"

    def fetch_text(self, urn: str) -> str:
        """Fetch full text for a CTEXT URN. Uses local cache."""
        cache_path = self._cache_path(urn)
        if cache_path.exists():
            log.debug("Cache hit for %s", urn)
            return cache_path.read_text(encoding="utf-8")

        self._rate_limit()
        log.info("Fetching from CTEXT: %s", urn)
        params: dict[str, str] = {"urn": urn}
        if self.api_key:
            params["apikey"] = self.api_key
        try:
            resp = self._client.get(f"{self.base_url}/gettext", params=params)
            resp.raise_for_status()
        except httpx.HTTPError as e:
            log.error("CTEXT API error for %s: %s", urn, e)
            raise

        text = resp.text
        cache_path.write_text(text, encoding="utf-8")
        self._last_request = time.monotonic()
        return text

    def fetch_toc(self, urn: str) -> list[dict[str, str]]:
        """Fetch table of contents for a work.

        Returns list of {"title": str, "urn": str}.
        """
        xml_text = self.fetch_text(urn)
        root = ET.fromstring(xml_text)

        chapters: list[dict[str, str]] = []
        for node in root.iter("node"):
            title = node.get("title", "")
            child_urn = node.get("urn", "")
            if child_urn:
                chapters.append({"title": title, "urn": child_urn})
        return chapters

    def fetch_work(
        self,
        urn: str,
        source_name: str,
        year_map: dict[str, tuple[int, int]] | None = None,
    ) -> Iterator[CorpusDocument]:
        """Fetch an entire work, yielding CorpusDocuments chapter by chapter.

        Args:
            urn: Top-level CTEXT URN (e.g., "ctp:han-shu")
            source_name: Human-readable source name (e.g., "漢書")
            year_map: Optional dict mapping reign period names → (start_year, end_year)

        Yields:
            CorpusDocument for each chapter
        """
        chapters = self.fetch_toc(urn)
        log.info("Fetching work: %s (%d chapters)", source_name, len(chapters))

        for ch in tqdm(chapters, desc=f"Fetching {source_name}"):
            xml_text = self.fetch_text(ch["urn"])

            # Parse chapter metadata
            chapter_num, category = _parse_chapter_title(ch["title"])

            # Extract text content (strip XML tags)
            text = _extract_text_from_xml(xml_text)

            if not text.strip():
                continue

            # Determine reign period from content
            reign_period = _detect_reign_period(text, year_map) if year_map else ""

            # Determine year range
            year_range = year_map.get(reign_period, (0, 0)) if year_map else (0, 0)

            yield CorpusDocument(
                source=source_name,
                category=category,
                chapter_num=chapter_num,
                chapter_title=ch["title"],
                reign_period=reign_period,
                year_range=year_range,
                text=text,
                ctext_urn=ch["urn"],
            )


def _parse_chapter_title(title: str) -> tuple[int, str]:
    """Parse chapter number and category from title.

    Examples:
        "高帝紀上" → (1, "本紀")
        "蕭何傳" → (1, "列傳")
    """
    # Try to extract category
    for cat in ["本紀", "列傳", "志", "表"]:
        if cat in title:
            # Try to find number
            num_match = re.search(r"第([一二三四五六七八九十百]+)", title)
            if num_match:
                return _cn_num_to_int(num_match.group(1)), cat
            return 0, cat
    return 0, "列傳"  # Default


def _cn_num_to_int(s: str) -> int:
    """Convert Chinese numerals to int: 一→1, 二十→20, 一百二十→120."""
    mapping = {
        "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
        "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
        "百": 100,
    }
    if len(s) == 1 and s in mapping:
        return mapping[s]
    if s == "十":
        return 10

    result = 0
    current = 0
    for ch in s:
        if ch in mapping:
            current = mapping[ch]
        else:
            result += current
            current = 0
    result += current
    return result


def _extract_text_from_xml(xml_text: str) -> str:
    """Extract plain text from CTEXT XML response.

    CTEXT wraps text in <p> tags within the response. We strip all markup
    and return concatenated paragraph text.
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        # Fallback: strip all XML tags manually
        return re.sub(r"<[^>]+>", "", xml_text)

    paragraphs: list[str] = []
    for p in root.iter("p"):
        text = "".join(p.itertext())
        if text.strip():
            paragraphs.append(text.strip())
    return "\n".join(paragraphs)


def _detect_reign_period(
    text: str,
    year_map: dict[str, tuple[int, int]] | None,
) -> str:
    """Detect which reign period a text belongs to by keyword matching."""
    if not year_map:
        return ""
    for name in year_map:
        if name in text[:500]:  # Check first 500 chars
            return name
    return ""
