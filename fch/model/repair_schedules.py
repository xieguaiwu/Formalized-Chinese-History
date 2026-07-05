"""
Multi-event repair schedule module for civilization SSM models.

Replaces the single T/2 hardcoded repair event with real historical
crisis/unification events mapped onto the model's 25-year time grid.

Each civilization has a list of historically significant event years
(dynastic transitions, major crises, unifications, collapses).

Events referenced:
  China_YellowRiver: Qin unification (-221), Han founding (-202),
    Wang Mang interregnum (9), Later Han restoration (25),
    Sui reunification (589), Tang founding (618), Song founding (960),
    Yuan founding (1271), Ming founding (1368), Qing conquest (1644).
  Rome: Republic founding (-509), Empire transition (-27),
    Crisis of the Third Century (235), Constantinople founding (330),
    Western Empire fall (476).
  Mesopotamia: Akkadian Empire (Sargon, -2334), Ur III (-2112),
    Old Babylonian / Hammurabi (-1792), Kassite / collapse (-1365),
    Neo-Assyrian (-626), Abbasid Caliphate (750).
  Japan: Kofun unification (250), Fujiwara regency / Heian peak (858),
    Kamakura shogunate (1185), Kenmu restoration (1333),
    Tokugawa shogunate (1603), Meiji restoration (1868).
  Mesoamerica: Teotihuacan rise (100), Classic Maya collapse / Toltec (800),
    Aztec Tenochtitlan founding (1325), Aztec Triple Alliance (1428),
    Spanish conquest (1521).
"""
import numpy as np

_REPAIR_EVENTS = {
    "China_YellowRiver": [-221, -202, 9, 25, 589, 618, 960, 1271, 1368, 1644],
    "Rome":              [-509, -27, 235, 330, 476],
    "Mesopotamia":       [-2334, -2112, -1792, -1365, -626, 750],
    "Japan":             [250, 858, 1185, 1333, 1603, 1868],
    "Mesoamerica":       [100, 800, 1325, 1428, 1521],
    # ── NEW: India_Deccan (Maurya→Gupta→Delhi Sultanate→Mughal→Maratha) ──
    "India_Deccan":      [-322, -185, -100, 320, 606, 1206, 1526, 1674],
    # ── NEW: CentralAsia (Xiongnu→Göktürk→Mongol→Timurid) ──
    "CentralAsia":       [-209, 552, 744, 1206, 1370],
    # ── NEW: Egypt (Old→Middle→New Kingdom→Ptolemaic→Roman conquest) ──
    "Egypt":             [-2686, -2055, -1550, -1070, -525, -332, 642],
    # ── NEW: Andean (Chavín→Moche→Wari→Tiwanaku→Inca) ──
    "Andean":            [-900, 100, 600, 1000, 1438, 1533],
    # ── NEW: Persia (Achaemenid→Parthian→Sassanid→Safavid) ──
    "Persia":            [-559, -330, -247, 224, 651, 1501],
    # ── NEW: Southeast Asia (Funan→Khmer→Ayutthaya) ──
    "SoutheastAsia":     [100, 802, 1351, 1431],
    # ── NEW: Europe/Frankish (Merovingian→Carolingian→Capetian→Revolution) ──
    "Europe":            [-481, -752, 800, 987, 1789],
}


def get_repair_schedule(
    civilization_name: str,
    T: int,
    time_grid: list,
) -> np.ndarray:
    """Return a binary array of length T indicating repair/crisis time points.

    For each historical event year, finds the closest index in ``time_grid``
    and sets ``schedule[idx] = 1.0``.  Events outside the grid range are
    silently ignored.  Falls back to a single midpoint repair (``T // 2``) if
    the civilization name is unknown or no events fall within the grid.

    Args:
        civilization_name: Key in ``_REPAIR_EVENTS`` (e.g. ``'China_YellowRiver'``).
        T: Length of the output schedule array.
        time_grid: List of calendar-year values corresponding to indices
                   ``0 .. T-1`` (typically ``range(start, end+1, 25)``).

    Returns:
        np.ndarray of shape ``(T,)`` with dtype ``float64`` — 1.0 at indices
        closest to historical event years, 0.0 elsewhere.
    """
    events = _REPAIR_EVENTS.get(civilization_name)

    schedule = np.zeros(T, dtype=np.float64)

    if events is None:
        schedule[T // 2] = 1.0
        return schedule

    tg_array = np.array(time_grid, dtype=np.float64)

    for year in events:
        if year < tg_array[0] or year > tg_array[-1]:
            continue
        idx = int(np.argmin(np.abs(tg_array - year)))
        if 0 <= idx < T:
            schedule[idx] = 1.0

    if schedule.sum() == 0.0:
        schedule[T // 2] = 1.0

    return schedule
