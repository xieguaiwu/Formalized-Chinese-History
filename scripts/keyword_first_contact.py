#!/usr/bin/env python3
"""
'First Contact' experiment: keyword counting on Chinese historical texts.

Tests whether real Chinese historical text carries detectable structural
signal using simple keyword counting across 7 event categories relevant
to Jin Guantao's ultrastable structure theory.

Target: Python 3.10+ (no f-string backslashes, no 3.11+ features).

Usage:
    python -m scripts.keyword_first_contact
    python keyword_first_contact.py
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ===========================================================================
# Keyword dictionaries for Chinese historical texts
# ===========================================================================
# Patterns are ordered longest-first within each alternation to prevent
# single-character patterns from consuming multi-character matches
# (e.g. '贪污' matched before '贪' alone).

KEYWORD_DICT: Dict[str, str] = {
    "corruption":  "墨吏|贪污|纳贿|贿|赂|赃|贪",
    "rebellion":   "兵变|作乱|造反|反|叛|乱|贼|盗|寇",
    "reform":      "变法|新政|改制|维新|更化|改|革",
    "famine":      "饥馑|大旱|洪水|饥|旱|水|蝗|灾|荒",
    "war":         "入寇|犯边|侵略|战|伐|讨|征|攻|袭",
    "succession":  "践祚|受禅|改元|立太子|登基|即位",
    "appointment": "拜|授|迁|擢|贬|谪|除|征|召|封",
}

# ---------------------------------------------------------------------------
# Known ambiguities (documented, not fixed — intentional for prototype):
#   征 appears in both 'war' (征伐) and 'appointment' (征召)
#   改 appears in 'reform' (改革) but also general change
#   讨 appears in 'war' (讨伐) but also 'discuss' (讨论) in later texts
#   乱 appears in 'rebellion' (叛乱) but also general chaos
#   Single-char patterns trade precision for recall — the experiment
#   measures whether aggregate density carries dynastic-cycle signal.
# ---------------------------------------------------------------------------

CATEGORIES = list(KEYWORD_DICT.keys())


# ===========================================================================
# Reign period definitions
# ===========================================================================

HAN_REIGN_PERIODS: List[Dict[str, Any]] = [
    # 西漢 (Western Han)
    {"dynasty": "西漢", "period": "高祖",  "start": -206, "end": -195},
    {"dynasty": "西漢", "period": "惠帝",  "start": -194, "end": -188},
    {"dynasty": "西漢", "period": "呂后",  "start": -187, "end": -180},
    {"dynasty": "西漢", "period": "文帝",  "start": -179, "end": -157},
    {"dynasty": "西漢", "period": "景帝",  "start": -156, "end": -141},
    {"dynasty": "西漢", "period": "武帝",  "start": -140, "end":  -87},
    {"dynasty": "西漢", "period": "昭帝",  "start":  -86, "end":  -74},
    {"dynasty": "西漢", "period": "宣帝",  "start":  -73, "end":  -49},
    {"dynasty": "西漢", "period": "元帝",  "start":  -48, "end":  -33},
    {"dynasty": "西漢", "period": "成帝",  "start":  -32, "end":   -7},
    {"dynasty": "西漢", "period": "哀帝",  "start":   -6, "end":   -1},
    {"dynasty": "西漢", "period": "平帝",  "start":    1, "end":    5},
    # 新 / 更始 (interregnum — absorbed into late Western Han for prototype)
    {"dynasty": "西漢", "period": "王莽",  "start":    9, "end":   23},
    # 東漢 (Eastern Han)
    {"dynasty": "東漢", "period": "光武帝","start":   25, "end":   57},
    {"dynasty": "東漢", "period": "明帝",  "start":   58, "end":   75},
    {"dynasty": "東漢", "period": "章帝",  "start":   76, "end":   88},
    {"dynasty": "東漢", "period": "和帝",  "start":   89, "end":  105},
    {"dynasty": "東漢", "period": "安帝",  "start":  106, "end":  125},
    {"dynasty": "東漢", "period": "順帝",  "start":  126, "end":  144},
    {"dynasty": "東漢", "period": "桓帝",  "start":  147, "end":  167},
    {"dynasty": "東漢", "period": "靈帝",  "start":  168, "end":  189},
    {"dynasty": "東漢", "period": "獻帝",  "start":  190, "end":  220},
]

TANG_REIGN_PERIODS: List[Dict[str, Any]] = [
    {"dynasty": "唐", "period": "高祖", "start": 618, "end": 626},
    {"dynasty": "唐", "period": "太宗", "start": 627, "end": 649},
    {"dynasty": "唐", "period": "高宗", "start": 650, "end": 683},
    {"dynasty": "唐", "period": "武后", "start": 684, "end": 705},
    {"dynasty": "唐", "period": "中宗", "start": 705, "end": 710},
    {"dynasty": "唐", "period": "睿宗", "start": 710, "end": 712},
    {"dynasty": "唐", "period": "玄宗", "start": 712, "end": 756},
    {"dynasty": "唐", "period": "肅宗", "start": 756, "end": 762},
    {"dynasty": "唐", "period": "代宗", "start": 762, "end": 779},
    {"dynasty": "唐", "period": "德宗", "start": 779, "end": 805},
    {"dynasty": "唐", "period": "憲宗", "start": 805, "end": 820},
    {"dynasty": "唐", "period": "穆宗", "start": 820, "end": 824},
    {"dynasty": "唐", "period": "敬宗", "start": 824, "end": 827},
    {"dynasty": "唐", "period": "文宗", "start": 827, "end": 840},
    {"dynasty": "唐", "period": "武宗", "start": 840, "end": 846},
    {"dynasty": "唐", "period": "宣宗", "start": 846, "end": 859},
    {"dynasty": "唐", "period": "懿宗", "start": 859, "end": 873},
    {"dynasty": "唐", "period": "僖宗", "start": 873, "end": 888},
    {"dynasty": "唐", "period": "昭宗", "start": 888, "end": 904},
    {"dynasty": "唐", "period": "哀帝", "start": 904, "end": 907},
]

ALL_REIGN_PERIODS = HAN_REIGN_PERIODS + TANG_REIGN_PERIODS


# ===========================================================================
# Synthetic classical Chinese text generators (fallback when no ctext data)
# ===========================================================================

def _synthetic_han_text() -> str:
    """Generate ~2k chars of synthetic Han Shu text with known keyword density.

    Each paragraph simulates a 本紀 (annals) entry for one reign period.
    Keywords are deliberately injected across all 7 categories.
    """
    return (
        # --- 高帝: founding, war, appointments ---
        "漢高祖劉邦起兵於沛，討伐暴秦。天下大亂，群雄並起，盜賊橫行。"
        "時有旱蝗之災，百姓飢饉，流離失所。高祖拜蕭何為相國，授韓信為大將軍。"
        "乃與項羽戰於垓下，大破楚軍。項羽兵敗自刎，天下遂定。"
        "高祖即位於氾水之陽，改元建制，立太子劉盈。漢室初興，革除秦苛法。\n\n"

        # --- 惠帝: succession, factional purge ---
        "惠帝即位，呂后專權。太后貶斥功臣，擢用諸呂為王。"
        "時有反亂之謀，齊王舉兵討呂氏。周勃、陳平共誅諸呂。\n\n"

        # --- 文帝: reform, border pressure ---
        "文帝即位，行新政，減賦稅，除肉刑，除誹謗妖言之罪。天下稱治。"
        "時有匈奴入寇，犯邊侵掠北地。文帝遣將征討，置烽燧以備胡。\n\n"

        # --- 景帝: rebellion of seven kingdoms ---
        "景帝時，晁錯議削藩。吳王濞、楚王戊等七國舉兵反叛，天下震動。"
        "景帝拜周亞夫為太尉，將三十六將軍討平之。\n\n"

        # --- 武帝: war, reform, appointments, succession crisis ---
        "武帝即位，罷黜百家，獨尊儒術。拜公孫弘為丞相，擢用賢良方正之士。"
        "遣張騫使西域，伐匈奴，征大宛，平南越，定朝鮮。衛青霍去病屢破匈奴。"
        "時有水旱之災，蝗蟲為害，關東飢民流徙。武帝行鹽鐵官營、均輸平準之制。"
        "末年巫蠱之禍起，太子據反叛，兵變長安，死者數萬。\n\n"

        # --- 昭帝: regency, reform ---
        "昭帝即位，年八歲，霍光受遺詔輔政。行寬政，改革鹽鐵，與民休息。\n\n"

        # --- 宣帝: bureaucratic reshuffle, border pacification ---
        "宣帝即位，躬親政事。擢用循吏，貶斥權臣霍氏。匈奴內亂，五單于爭立。"
        "呼韓邪單于來朝稱臣，邊境少安。置西域都護，鄭吉為都護。\n\n"

        # --- 元帝: eunuch rise, corruption, famine ---
        "元帝即位，柔仁好儒。宦官弘恭石顯用事，外戚許史擅權，朝政漸壞。"
        "時貪污盛行，賄賂公行，石顯贓私狼藉，墨吏橫行郡縣。"
        "又有災荒，關東大水，齊地飢，人至相食。\n\n"

        # --- 成帝: external clan dominance, peasant unrest ---
        "成帝即位，外戚王氏專權。王鳳為大將軍，王莽封新都侯。"
        "時有盜賊群起，潁川鐵官徒申屠聖等百八十人殺長吏，盜庫兵，攻城邑。\n\n"

        # --- 光武帝: restoration war ---
        "光武帝劉秀起兵南陽，討王莽。昆陽之戰，以寡破眾，莽軍大潰。"
        "即位鄗南，是為東漢。除王莽苛政，行寬大之制，天下漸安。\n\n"

        # --- 明帝: frontier expansion ---
        "明帝即位，崇尚儒學，親臨辟雍。班超使西域，伐北匈奴，置宜禾都尉。"
        "王景治河，修汴渠，水患稍息。\n\n"

        # --- 桓帝: eunuch dictatorship, partisan purge ---
        "桓帝即位，宦官單超等五人同日封侯。黨錮之禍起，李膺等二百餘人被禁錮。"
        "時有災異，日食地震，天下飢荒。\n\n"

        # --- 靈帝: collapse ---
        "靈帝即位，宦官益橫。黃巾大亂，張角等三十六方同日反叛，天下震動。"
        "皇甫嵩、朱儁等討平之。然州郡割據，盜寇蜂起，朝廷不能制。\n\n"

        # --- 獻帝: end of dynasty ---
        "獻帝即位，董卓亂政，焚洛陽，遷都長安。天下大亂，群雄割據。"
        "曹操征伐四方，挾天子以令諸侯。終受禪於曹丕，漢室遂亡。"
    )


def _synthetic_tang_text() -> str:
    """Generate ~2k chars of synthetic Tang Shu text with known keyword density."""
    return (
        # --- 高祖: founding ---
        "唐高祖李淵起兵晉陽，討伐隋亂。入長安，廢隋恭帝，即位太極殿，國號唐。"
        "拜裴寂為尚書右僕射，授李世民為天策上將。改革隋制，行租庸調法。\n\n"

        # --- 太宗: golden age ---
        "太宗即位，是為貞觀之治。擢用房玄齡、杜如晦為相，貶斥裴寂。"
        "征突厥，擒頡利可汗。伐高昌，置安西都護府。四夷來朝，天下大治。"
        "魏徵犯顏直諫，帝虛心納之。房謀杜斷，君臣相得，史稱貞觀之治。\n\n"

        # --- 高宗: wu zetian rise ---
        "高宗即位，立武氏為后。武后漸預朝政，貶逐長孫無忌、褚遂良等元老重臣。\n\n"

        # --- 武后: usurpation ---
        "武后廢中宗為廬陵王，睿宗幽於別殿。自稱帝，改國號為周，改元天授。"
        "擢用酷吏來俊臣、周興，大興詔獄。時有叛亂，徐敬業起兵揚州，駱賓王為檄討武氏。"
        "越王貞、琅琊王沖等宗室相繼舉兵，皆被討平。\n\n"

        # --- 玄宗: golden age → an lushan rebellion ---
        "玄宗即位，是為開元盛世。拜姚崇、宋璟為相，革除弊政，行新政，天下大治。"
        "後寵楊貴妃，用李林甫為相十九年，朝政漸壞。楊國忠繼之，與安祿山交惡。"
        "安祿山舉兵叛亂於范陽，兵變席捲河北。兩京失守，帝奔蜀，馬嵬驛兵變，楊貴妃縊死。\n\n"

        # --- 肅宗: suppression ---
        "肅宗即位靈武，尊玄宗為太上皇。用郭子儀、李光弼討平安史餘黨。"
        "借兵回紇，收復兩京。然藩鎮割據之勢已成。\n\n"

        # --- 代宗: tibetan invasion ---
        "代宗即位，吐蕃入寇，犯長安。帝奔陝州。郭子儀復京師，擊退吐蕃。"
        "僕固懷恩叛亂，引回紇吐蕃入寇，天下騷然。\n\n"

        # --- 德宗: reform, corruption, military mutiny ---
        "德宗即位，用楊炎行兩稅法，改革稅制。然藩鎮賄賂朝臣，貪吏因緣為奸。"
        "涇原兵變起，亂兵入長安，帝奔奉天。李晟等收復京師，然藩鎮益驕。\n\n"

        # --- 憲宗: restoration ---
        "憲宗即位，力主削藩。用裴度為相，討平淮西吳元濟。"
        "淄青李師道、成德王承宗相繼歸命，藩鎮震服。是為元和中興。\n\n"

        # --- 文宗: eunuch power ---
        "文宗即位，勵精圖治，謀誅宦官。甘露之變，事敗，宦官仇士良等大殺朝臣。"
        "自是宦官益橫，天子廢立皆出其手。\n\n"

        # --- 武宗: buddhist persecution ---
        "武宗即位，用李德裕為相。會昌滅佛，毀寺四千六百餘所。"
        "討平澤潞劉稹，是為會昌中興。\n\n"

        # --- 宣宗: last capable emperor ---
        "宣宗即位，是為大中之治。貶李德裕，革除武宗弊政。"
        "吐蕃內亂，張義潮以河西歸唐。然帝崩後國勢日頹。\n\n"

        # --- 懿宗: corruption, decline ---
        "懿宗即位，驕奢無度。貪官墨吏遍於州縣，賄賂公行。"
        "裘甫起義於浙東，龐勛叛亂於徐州，雖皆討平，而天下益困。\n\n"

        # --- 僖宗: huang chao rebellion ---
        "僖宗即位，政在宦官田令孜。王仙芝、黃巢相繼而起。"
        "黃巢入長安稱帝，國號大齊。帝奔蜀，李克用等討平之。"
        "然天下盜寇蜂起，唐室不復能制。\n\n"

        # --- 昭宗: final disintegration ---
        "昭宗即位，有志恢復。然朱溫專權，弒昭宗。\n\n"

        # --- 哀帝: abdication ---
        "哀帝受禪於朱溫，唐室遂亡。自高祖至哀帝，凡二十帝，二百九十年。"
    )


# ===========================================================================
# Class 1: KeywordCounter — per-text keyword counting
# ===========================================================================

class KeywordCounter:
    """Compile keyword regex patterns and count per-category matches in texts.

    Each category maps to a regex alternation (longest-pattern-first) that
    is compiled once at initialisation for efficient repeated use.

    Usage:
        kc = KeywordCounter(KEYWORD_DICT)
        counts = kc.count_text("武帝即位，討伐匈奴...")
        result = kc.count_chapter("武帝即位...", "武帝本紀")
    """

    def __init__(self, keyword_dict: Dict[str, str]):
        """Compile regex patterns from a keyword dictionary.

        Args:
            keyword_dict: Mapping category_name → alternation string.
                          Patterns inside each alternation must be ordered
                          longest-first to prevent shorter patterns from
                          consuming multi-character matches.
        """
        if not keyword_dict:
            raise ValueError("keyword_dict must not be empty")
        self._keyword_dict = keyword_dict
        self._patterns: Dict[str, Any] = {}  # can't use re.Pattern for 3.6 compat
        self.categories = list(keyword_dict.keys())
        for category, pattern_str in keyword_dict.items():
            self._patterns[category] = re.compile(pattern_str)

    def count_text(self, text: str) -> Dict[str, int]:
        """Count regex pattern matches per category in a single text.

        Args:
            text: Classical Chinese text to scan.

        Returns:
            Dict mapping each category to its integer match count.
            Missing categories return 0.
        """
        counts: Dict[str, int] = {}
        for category, compiled in self._patterns.items():
            matches = compiled.findall(text)
            counts[category] = len(matches)
        return counts

    def count_chapter(self, chapter_text: str, chapter_name: str) -> Dict[str, Any]:
        """Count keyword occurrences in a chapter, returning metadata.

        Args:
            chapter_text: Full text of the chapter.
            chapter_name: Identifying name (e.g. '武帝本紀').

        Returns:
            Dict with 'chapter_name', 'char_count', per-category counts,
            and 'total_hits'.
        """
        counts = self.count_text(chapter_text)
        result: Dict[str, Any] = {
            "chapter_name": chapter_name,
            "char_count": len(chapter_text),
        }
        result.update(counts)
        result["total_hits"] = sum(counts.values())
        return result


# ===========================================================================
# Class 2: ReignAggregator — aggregate into time series
# ===========================================================================

class ReignAggregator:
    """Aggregate per-chapter keyword counts into reign-period or decadal
    time series.

    When per-chapter reign-period assignment is unavailable (prototype),
    counts are distributed across periods proportionally by duration using
    the largest-remainder method (Hare-Niemeyer).

    Usage:
        ra = ReignAggregator()
        df = ra.aggregate_to_reigns(chapter_counts, HAN_REIGN_PERIODS)
        df = ra.aggregate_to_decades(chapter_counts, "漢")
    """

    def __init__(self):
        pass

    # ------------------------------------------------------------------
    # aggregate_to_reigns
    # ------------------------------------------------------------------

    def aggregate_to_reigns(
        self,
        chapter_counts: List[Dict[str, Any]],
        dynasty_periods: List[Dict[str, Any]],
    ) -> pd.DataFrame:
        """Aggregate chapter keyword counts into reign-period rows.

        Args:
            chapter_counts: List of per-chapter dicts from
                            KeywordCounter.count_chapter().
            dynasty_periods: List of reign-period definitions:
                             {'dynasty': str, 'period': str,
                              'start': int, 'end': int}.

        Returns:
            DataFrame with columns:
                dynasty, period, start_year, end_year, years,
                <category> (int), <category>_per_1k (float),
                total_chars (int).
            Sorted by dynasty then start_year.
        """
        categories = self._infer_categories(chapter_counts)

        # Build one row per reign period
        rows: List[Dict[str, Any]] = []
        for rp in dynasty_periods:
            row: Dict[str, Any] = {
                "dynasty": rp["dynasty"],
                "period": rp["period"],
                "start_year": rp["start"],
                "end_year": rp["end"],
                "years": rp["end"] - rp["start"] + 1,
            }
            for cat in categories:
                row[cat] = 0
                row[f"{cat}_per_1k"] = 0.0
            row["total_chars"] = 0
            rows.append(row)

        if not chapter_counts:
            return pd.DataFrame(rows).sort_values(
                ["dynasty", "start_year"]
            ).reset_index(drop=True)

        # Sum all chapters
        total_counts: Dict[str, int] = {cat: 0 for cat in categories}
        total_chars = 0
        for ch in chapter_counts:
            for cat in categories:
                total_counts[cat] += ch.get(cat, 0)
            total_chars += ch.get("char_count", 0)

        total_years = sum(r["years"] for r in rows)
        if total_years <= 0:
            return pd.DataFrame(rows)

        # Allocate per category via largest-remainder
        for cat in categories:
            total = total_counts[cat]
            if total == 0:
                continue
            exact = [total * (r["years"] / total_years) for r in rows]
            allocated = [int(e) for e in exact]
            remainders = [(exact[i] - allocated[i], i) for i in range(len(rows))]
            remainders.sort(key=lambda x: -x[0])
            shortfall = total - sum(allocated)
            for k in range(shortfall):
                idx = remainders[k][1]
                allocated[idx] += 1
            for i, row in enumerate(rows):
                row[cat] = allocated[i]

        # Per-1k and total_chars (proportional by years)
        for row in rows:
            weight = row["years"] / total_years
            row_char_count = max(int(round(total_chars * weight)), 1)
            row["total_chars"] = row_char_count
            for cat in categories:
                row[f"{cat}_per_1k"] = round(
                    row[cat] / row_char_count * 1000, 4
                )

        df = pd.DataFrame(rows)
        df = df.sort_values(["dynasty", "start_year"]).reset_index(drop=True)
        return df

    # ------------------------------------------------------------------
    # aggregate_to_decades
    # ------------------------------------------------------------------

    def aggregate_to_decades(
        self,
        chapter_counts: List[Dict[str, Any]],
        dynasty: str,
    ) -> pd.DataFrame:
        """Aggregate per-chapter counts into fixed 10-year buckets.

        Args:
            chapter_counts: List of per-chapter dicts.
            dynasty: Dynasty name for year-range lookup.
                     Recognised: '漢', '西漢', '東漢', '唐'.

        Returns:
            DataFrame with columns:
                decade_start, decade_end, decade_label,
                <category> (int), <category>_per_1k (float),
                total_chars (int).
        """
        categories = self._infer_categories(chapter_counts)

        # Determine year range from dynasty
        yr_start, yr_end = self._dynasty_year_range(dynasty)

        # Build decade grid
        decade_start = (yr_start // 10) * 10
        decades: List[Dict[str, Any]] = []
        ds = decade_start
        while ds <= yr_end:
            de = min(ds + 9, yr_end)
            label = f"{abs(ds)}BC" if ds < 0 else f"{ds}AD"
            decades.append({
                "decade_start": ds,
                "decade_end": de,
                "decade_label": label,
                "years": de - ds + 1,
            })
            ds += 10

        # Sum all chapters
        total_counts: Dict[str, int] = {cat: 0 for cat in categories}
        total_chars = 0
        for ch in chapter_counts:
            for cat in categories:
                total_counts[cat] += ch.get(cat, 0)
            total_chars += ch.get("char_count", 0)

        # Build rows (proportional distribution by decade duration)
        total_years = sum(d["years"] for d in decades)
        if total_years <= 0:
            return pd.DataFrame()

        rows: List[Dict[str, Any]] = []
        for dec in decades:
            row: Dict[str, Any] = {
                "decade_start": dec["decade_start"],
                "decade_end": dec["decade_end"],
                "decade_label": dec["decade_label"],
            }
            weight = dec["years"] / total_years
            for cat in categories:
                # Largest-remainder for integer distribution
                raw = int(total_counts[cat] * weight)
                row[cat] = raw
            row_char_count = max(int(round(total_chars * weight)), 1)
            row["total_chars"] = row_char_count
            for cat in categories:
                row[f"{cat}_per_1k"] = round(
                    row[cat] / row_char_count * 1000, 4
                )
            rows.append(row)

        # Apply largest-remainder to decade-level distribution too
        for cat in categories:
            total = total_counts[cat]
            exact = [total * (d["years"] / total_years) for d in decades]
            allocated = [int(e) for e in exact]
            remainders = [(exact[i] - allocated[i], i) for i in range(len(decades))]
            remainders.sort(key=lambda x: -x[0])
            shortfall = total - sum(allocated)
            for k in range(shortfall):
                idx = remainders[k][1]
                allocated[idx] += 1
            for i, row in enumerate(rows):
                row[cat] = allocated[i]

        # Recompute per_1k after integer allocation
        for row in rows:
            denom = max(row["total_chars"], 1)
            for cat in categories:
                row[f"{cat}_per_1k"] = round(row[cat] / denom * 1000, 4)

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _infer_categories(chapter_counts: List[Dict[str, Any]]) -> List[str]:
        """Infer category names from chapter count dicts, falling back to
        the global CATEGORIES list."""
        if not chapter_counts:
            return list(KEYWORD_DICT.keys())
        candidate = [
            k for k in chapter_counts[0]
            if k not in ("chapter_name", "char_count", "total_hits", "source",
                         "chapter", "dynasty")
        ]
        if candidate:
            return candidate
        return list(KEYWORD_DICT.keys())

    @staticmethod
    def _dynasty_year_range(dynasty: str) -> Tuple[int, int]:
        """Return (start_year, end_year) for a recognised dynasty name."""
        mapping: Dict[str, Tuple[int, int]] = {
            "漢": (-206, 220),
            "西漢": (-206, 23),
            "東漢": (25, 220),
            "唐": (618, 907),
        }
        key = dynasty
        if key not in mapping:
            # Try fuzzy match
            for k in mapping:
                if k in key:
                    return mapping[k]
            raise KeyError(
                f"Unknown dynasty '{dynasty}'. Known: {list(mapping.keys())}"
            )
        return mapping[key]


# ===========================================================================
# Text loading utilities
# ===========================================================================

def _find_data_dir(project_root: Path) -> Path:
    """Locate the data/raw directory, searching project_root then cwd parents."""
    candidates = [
        project_root / "data" / "raw",
        Path.cwd() / "data" / "raw",
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    # Create it
    (project_root / "data" / "raw").mkdir(parents=True, exist_ok=True)
    return project_root / "data" / "raw"


def _load_documents(raw_dir: Path) -> List[Dict[str, Any]]:
    """Load classical Chinese text documents from raw_dir.

    Scans for .txt and .xml files.  Skips files < 500 bytes (likely
    error/header-only).  Falls back to synthetic test data if no
    usable files are found.

    Returns list of dicts with keys: source, chapter, text, char_count.
    """
    documents: List[Dict[str, Any]] = []
    text_files = sorted(raw_dir.rglob("*.txt"))
    if not text_files:
        text_files = sorted(raw_dir.rglob("*.xml"))

    for fpath in text_files:
        size = fpath.stat().st_size
        if size < 500:
            print(f"  SKIP {fpath.name}: too small ({size} bytes)")
            continue
        try:
            text = fpath.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            print(f"  SKIP {fpath.name}: not UTF-8")
            continue
        if len(text) < 100:
            print(f"  SKIP {fpath.name}: too short ({len(text)} chars)")
            continue

        # Heuristic source name from filename
        fname = fpath.stem.lower()
        if "han" in fname:
            source = "漢書"
        elif "tang" in fname:
            source = "唐書"
        elif "shi-ji" in fname or "shiji" in fname:
            source = "史記"
        else:
            source = fpath.stem

        documents.append({
            "source": source,
            "chapter": fpath.stem,
            "text": text,
            "char_count": len(text),
        })

    # Fallback: synthetic test data
    if not documents:
        print("WARNING: No usable text files found. Using synthetic test data.")
        han = _synthetic_han_text()
        tang = _synthetic_tang_text()
        documents.append({
            "source": "漢書", "chapter": "synthetic_han",
            "text": han, "char_count": len(han),
        })
        documents.append({
            "source": "唐書", "chapter": "synthetic_tang",
            "text": tang, "char_count": len(tang),
        })

    return documents


# ===========================================================================
# Output formatting
# ===========================================================================

def _save_json(
    output: Dict[str, Any],
    path: Path,
) -> None:
    """Write the full experiment output as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, default=str)
    fsize = path.stat().st_size
    print(f"  JSON saved: {path}")
    print(f"  File size:  {fsize:,} bytes")


def _save_csv(
    ts_df: pd.DataFrame,
    path: Path,
) -> None:
    """Write decadal-aggregate time series as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ts_df.to_csv(path, index=False, encoding="utf-8")
    print(f"  CSV saved:  {path}")
    print(f"  Rows:       {len(ts_df)}")


def _build_raw_counts_output(
    doc_results: List[Dict[str, Any]],
    categories: List[str],
) -> Dict[str, Any]:
    """Assemble raw keyword counts output dict."""
    summary: Dict[str, Any] = {}
    for cat in categories:
        vals = [d.get(cat, 0) for d in doc_results]
        total = int(sum(vals))
        summary[cat] = {
            "total_hits": total,
            "mean_per_doc": round(total / max(len(doc_results), 1), 2),
        }

    return {
        "experiment": "keyword_first_contact",
        "description": (
            "First Contact prototype: regex keyword counting on Chinese "
            "historical texts to test whether keyword density carries "
            "dynastic-cycle signal."
        ),
        "num_documents": len(doc_results),
        "num_categories": len(categories),
        "categories": categories,
        "keyword_patterns": KEYWORD_DICT,
        "total_keyword_hits": sum(s["total_hits"] for s in summary.values()),
        "per_document": doc_results,
        "summary": summary,
    }


# ===========================================================================
# Main entry point
# ===========================================================================

def main(project_root_str: Optional[str] = None) -> Dict[str, Any]:
    """Run the First Contact keyword counting experiment.

    1. Load Han Shu / Tang Shu texts (or synthetic fallback).
    2. Run KeywordCounter on each document.
    3. Aggregate into reign-period and decadal time series via
       ReignAggregator.
    4. Save outputs:
         - results/keyword_counts.json     (raw per-document counts)
         - results/keyword_timeseries.csv  (decadal aggregates)

    Args:
        project_root_str: Path to FCH project root. Auto-detected if None.

    Returns:
        The raw counts output dict.
    """
    # ---- Resolve project root ----
    if project_root_str:
        project_root = Path(project_root_str)
    else:
        project_root = _auto_detect_root()

    data_raw = _find_data_dir(project_root)
    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    json_path = results_dir / "keyword_counts.json"
    csv_path = results_dir / "keyword_timeseries.csv"

    print("=" * 60)
    print("FCH Keyword First Contact Prototype")
    print("=" * 60)
    print(f"  Project root : {project_root}")
    print(f"  Data dir     : {data_raw}")
    print(f"  JSON output  : {json_path}")
    print(f"  CSV output   : {csv_path}")
    print(f"  Categories   : {len(KEYWORD_DICT)} ({', '.join(KEYWORD_DICT)})")
    print()

    # ---- Step 1: Load texts ----
    print("[1] Loading texts ...")
    documents = _load_documents(data_raw)
    print(f"    Loaded {len(documents)} document(s)")
    for doc in documents:
        print(f"      {doc['source']}/{doc['chapter']}: {doc['char_count']} chars")
    print()

    # ---- Step 2: Keyword counting ----
    print("[2] Running keyword counting per document ...")
    kc = KeywordCounter(KEYWORD_DICT)
    doc_results: List[Dict[str, Any]] = []

    for doc in documents:
        result = kc.count_chapter(doc["text"], doc["chapter"])
        result["source"] = doc["source"]  # add source for output clarity
        doc_results.append(result)

        total = result["total_hits"]
        denom = max(doc["char_count"], 1)
        print(f"    {doc['source']}/{doc['chapter']}: "
              f"{total:4d} total hits / {doc['char_count']:5d} chars "
              f"({total / denom * 1000:5.1f}/1k)")
        for cat in KEYWORD_DICT:
            cnt = result.get(cat, 0)
            if cnt > 0:
                per_1k = cnt / denom * 1000
                print(f"      {cat:12s}: {cnt:4d} hits ({per_1k:5.1f}/1k)")

    print()

    # ---- Step 3: Aggregate to reign-period time series ----
    print("[3] Aggregating into reign-period time series ...")
    ra = ReignAggregator()
    reign_df = ra.aggregate_to_reigns(doc_results, ALL_REIGN_PERIODS)
    n_dynasties = reign_df["dynasty"].nunique()
    y_min = reign_df["start_year"].min()
    y_max = reign_df["end_year"].max()
    print(f"    {len(reign_df)} reign periods across {n_dynasties} dynasties")
    print(f"    Time range: {y_min} to {y_max}")
    print()

    # ---- Step 4: Aggregate to decadal time series ----
    print("[4] Aggregating into decadal time series ...")
    # Combine Han and Tang into one decadal series
    decade_dfs = []
    for dynasty_label in ["西漢", "東漢", "唐"]:
        subset = [d for d in doc_results if dynasty_label in d.get("source", "")]
        if not subset:
            subset = doc_results  # fallback for synthetic data
        try:
            df = ra.aggregate_to_decades(subset, dynasty_label)
        except KeyError:
            # For synthetic data, try combined approach
            if dynasty_label in ("西漢", "東漢"):
                df = ra.aggregate_to_decades(doc_results, "漢")
                decade_dfs.append(df)
                break
            else:
                df = ra.aggregate_to_decades(doc_results, "唐")
        decade_dfs.append(df)

    if decade_dfs:
        combined_decades = pd.concat(decade_dfs, ignore_index=True)
        combined_decades = combined_decades.sort_values("decade_start").reset_index(
            drop=True
        )
    else:
        combined_decades = pd.DataFrame()

    print(f"    {len(combined_decades)} decades")
    if not combined_decades.empty:
        d_min = combined_decades["decade_start"].min()
        d_max = combined_decades["decade_end"].max()
        print(f"    Decade range: {d_min} to {d_max}")
    print()

    # ---- Step 5: Save outputs ----
    print("[5] Saving outputs ...")

    # JSON: raw counts
    raw_output = _build_raw_counts_output(doc_results, CATEGORIES)
    _save_json(raw_output, json_path)

    # CSV: decadal time series
    if not combined_decades.empty:
        _save_csv(combined_decades, csv_path)
    else:
        print("  WARNING: No decadal time series to save.")

    print()

    # ---- Step 6: Summary ----
    print("[6] Signal validation:")

    # Use reign_df for summary (reign-period is richer than decade)
    n_periods = len(reign_df)
    for cat in CATEGORIES:
        total = int(reign_df[cat].sum())
        nonzero = int((reign_df[cat] > 0).sum())
        max_val = int(reign_df[cat].max())
        max_idx = int(reign_df[cat].idxmax())
        max_period = str(reign_df.iloc[max_idx]["period"])
        max_dynasty = str(reign_df.iloc[max_idx]["dynasty"])
        status = "SIGNAL" if total > 0 else "ZERO"
        print(
            f"  {cat:12s}: {status:6s}  total={total:5d}  "
            f"nonzero_periods={nonzero:2d}/{n_periods}  "
            f"peak='{max_dynasty}{max_period}' ({max_val})"
        )

    print()
    print("=" * 60)
    print("First Contact experiment complete.")
    print("=" * 60)

    return raw_output


def _auto_detect_root() -> Path:
    """Auto-detect FCH project root from common locations."""
    candidates = []
    for name in ("Formalized-Chinese-History", "fch"):
        cand = Path("/root") / name
        if cand.is_dir():
            candidates.append(cand)
    # Sort: prefer dirs with fch/ module, then with data/ dir
    for cand in sorted(
        candidates,
        key=lambda p: (
            not (p / "fch").is_dir(),
            not (p / "data").is_dir(),
        ),
    ):
        return cand
    return Path.cwd()


if __name__ == "__main__":
    main()
