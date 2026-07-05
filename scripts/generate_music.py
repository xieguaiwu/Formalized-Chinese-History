#!/usr/bin/env python3
"""
Schopenhauerian Music Engine v2 — Time-Compressed, Civilization-Differentiated
==============================================================================

Core improvements over v1:
  1. Non-linear time: B(t) drives note density, stable periods compressed
  2. Expanded pitch: pentatonic base + chromatic crisis + blue notes
  3. Civilization identity: unique scale, tempo, instruments per civ
  4. Musical form: phrases, rests, dynamic arcs, articulation variety

Philosophy (Schopenhauer):
  Bass    = The Will (blind striving ground, slow pedal tones)
  Harmony = Six theory voices (grades of objectification)
  Melody  = Dynasty narrative (will's story — striving → satisfaction → suffering)

Usage:
    python3 scripts/generate_music.py --civ China_YellowRiver
    python3 scripts/generate_music.py --all
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fch.model.repair_schedules import get_repair_schedule
from fch.model.theory_dynamics import THEORY_REGISTRY

# ══════════════════════════════════════════════════════════════════════
# Civilization Musical Identity
# ══════════════════════════════════════════════════════════════════════

# Each civilization gets a unique scale (pentatonic mode + chromatic extensions),
# a characteristic tempo, and instrument palette.

# Pentatonic intervals from tonic (semitones)
PENTA_GONG  = [0, 2, 4, 7, 9]    # 宫调 C D E G A
PENTA_SHANG = [0, 3, 5, 7, 10]   # 商调 D F G A C  (more metallic/tragic)
PENTA_JUE   = [0, 2, 5, 7, 9]    # 角调 E G A C D  (woody/organic)
PENTA_ZHI   = [0, 2, 4, 7, 10]   # 徵调 G A C D F  (fiery)
PENTA_YU    = [0, 3, 5, 8, 10]   # 羽调 A C D F G  (watery/melancholic)

# Mode name → pentatonic intervals
MODE_INTERVALS_MAP = {
    "gong":   PENTA_GONG,
    "shang":  PENTA_SHANG,
    "jue":    PENTA_JUE,
    "zhi":    PENTA_ZHI,
    "yu":     PENTA_YU,
    "dorian": [0, 2, 3, 7, 10],  # Dorian pentatonic — martial
}

class CivIdentity:
    def __init__(self, name: str, root_note: int, mode_name: str,
                 tempo: int, melody_prog: int, harmony_progs: List[int],
                 bass_prog: int, description: str):
        self.name = name
        self.root_note = root_note
        self.mode_name = mode_name
        self.mode_intervals = MODE_INTERVALS_MAP.get(mode_name, PENTA_GONG)
        self.tempo = tempo
        self.melody_prog = melody_prog
        self.harmony_progs = harmony_progs
        self.bass_prog = bass_prog
        self.description = description

# Extended scales: pentatonic + blue notes / chromatic passing tones
def build_scale(intervals: List[int], root: int, octaves: int = 3) -> List[int]:
    """Build a scale across multiple octaves, with octave-wrapped notes."""
    notes = []
    for octave in range(octaves):
        base = root + octave * 12
        for iv in intervals:
            n = base + iv
            if 36 <= n <= 96:  # usable range
                notes.append(n)
    return sorted(set(notes))

# Chromatic neighbor tones for crisis ornamentation
def chromatic_neighbors(note: int, n: int = 4) -> List[int]:
    """Return n closest chromatic notes around `note` (both directions)."""
    neighbors = []
    for i in range(1, n + 1):
        neighbors.append(note + i)
        neighbors.append(note - i)
    return sorted(set(n for n in neighbors if 36 <= n <= 96))

CIV_IDENTITIES = {
    "China_YellowRiver": CivIdentity(
        "China", 60, "gong", 96,
        melody_prog=73,   # Flute
        harmony_progs=[49, 62, 13, 95, 7, 91],
        bass_prog=14,     # Tubular Bells
        description="宫调·黄河 — 中心/稳定，最长的连续文明"
    ),
    "Rome": CivIdentity(
        "Rome", 62, "dorian", 108,
        melody_prog=41,   # Violin
        harmony_progs=[49, 61, 13, 95, 7, 89],
        bass_prog=33,     # Acoustic Bass
        description="Dorian·罗马 — 军事/纪律，三世纪危机"
    ),
    "Mesopotamia": CivIdentity(
        "Mesopotamia", 57, "yu", 84,
        melody_prog=76,   # Pan Flute (ancient)
        harmony_progs=[49, 62, 13, 95, 7, 91],
        bass_prog=15,     # Church Organ (ancient/temple)
        description="羽调·两河 — 最古老文明，水/重生"
    ),
    "Japan": CivIdentity(
        "Japan", 64, "zhi", 92,
        melody_prog=78,   # Shakuhachi
        harmony_progs=[49, 55, 13, 95, 7, 91],
        bass_prog=108,    # Koto (approximation)
        description="徵调·日本 — 火/武士，连续皇室"
    ),
    "Mesoamerica": CivIdentity(
        "Mesoamerica", 59, "shang", 88,
        melody_prog=80,   # Ocarina
        harmony_progs=[49, 62, 13, 95, 7, 101],
        bass_prog=115,    # Steel Drums
        description="商调·中美 — 金属/衰落，周期性崩溃"
    ),
    "India_Deccan": CivIdentity(
        "India", 61, "jue", 100,
        melody_prog=72,   # Clarinet
        harmony_progs=[49, 62, 13, 95, 7, 91],
        bass_prog=104,    # Sitar
        description="角调·印度 — 木/生长，多王朝交替"
    ),
    "CentralAsia": CivIdentity(
        "CentralAsia", 58, "shang", 104,
        melody_prog=71,   # Bassoon (reedy, nomadic)
        harmony_progs=[49, 62, 13, 95, 7, 91],
        bass_prog=61,     # French Horn
        description="商调·中亚 — 草原帝国，快速兴衰"
    ),
    "Egypt": CivIdentity(
        "Egypt", 55, "gong", 80,
        melody_prog=75,   # Recorder (ancient)
        harmony_progs=[49, 62, 13, 95, 7, 91],
        bass_prog=20,     # Harp (ancient Egyptian)
        description="宫调·埃及 — 古王国延续，尼罗河的稳定"
    ),
    "Andean": CivIdentity(
        "Andean", 63, "yu", 90,
        melody_prog=79,   # Pan Flute (Andean)
        harmony_progs=[49, 62, 13, 95, 7, 91],
        bass_prog=13,     # Marimba
        description="羽调·安第斯 — 高海拔，山与水的文明"
    ),
    "Persia": CivIdentity(
        "Persia", 60, "zhi", 98,
        melody_prog=74,   # Oboe
        harmony_progs=[49, 62, 13, 95, 7, 91],
        bass_prog=106,    # Santur
        description="徵调·波斯 — 千年帝国，火与征服"
    ),
    "SoutheastAsia": CivIdentity(
        "SoutheastAsia", 65, "jue", 100,
        melody_prog=77,   # Piccolo
        harmony_progs=[49, 62, 13, 95, 7, 91],
        bass_prog=47,     # Timpani
        description="角调·东南亚 — 吴哥的兴衰"
    ),
    "Europe": CivIdentity(
        "Europe", 60, "dorian", 102,
        melody_prog=41,   # Violin
        harmony_progs=[49, 61, 7, 95, 7, 89],  # harpsichord for acemoglu
        bass_prog=6,      # Piano
        description="Dorian·欧洲 — 封建到革命，制度的漂移"
    ),
}

CIVILIZATIONS = {
    "China_YellowRiver": {"start": -2000, "end": 1911},
    "Rome":              {"start":  -753, "end": 1453},
    "Mesopotamia":       {"start": -3000, "end": 1900},
    "Japan":             {"start":  -500, "end": 1868},
    "Mesoamerica":       {"start": -2000, "end": 1521},
    "India_Deccan":      {"start":  -500, "end": 1800},
    "CentralAsia":       {"start":  -500, "end": 1500},
    "Egypt":             {"start": -3000, "end":  700},
    "Andean":            {"start": -1000, "end": 1600},
    "Persia":            {"start":  -600, "end": 1600},
    "SoutheastAsia":     {"start":     0, "end": 1500},
    "Europe":            {"start":  -800, "end": 1850},
}

TIME_STEP = 25
OUTPUT_DIR = ROOT / "results" / "music"
SOUNDFONTS = [
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "/usr/share/soundfonts/FluidR3_GM.sf2",
    "/usr/share/sounds/sf2/default-GM.sf2",
    "/usr/share/sounds/sf2/default.sf2",
]

# ══════════════════════════════════════════════════════════════════════
# Time Compression Engine
# ══════════════════════════════════════════════════════════════════════

def time_compression_factor(B: float, collapse_risk: float) -> float:
    """Non-linear time mapping: brittle/crisis periods get MORE musical time.
    
    Returns: multiplier for note density at this time step.
      B < 0.5 (very stable) → 0.2  (sparse, almost no notes — compression)
      0.5 ≤ B < 1.5         → 0.5  (half notes)
      1.5 ≤ B < 3.0         → 1.0  (quarter notes — baseline)
      3.0 ≤ B < 5.0         → 2.0  (eighth notes — expanding)
      B ≥ 5.0                → 4.0  (16th notes — crisis fully expanded)
    """
    if B < 0.5:
        return 0.2   # very sparse — compress boring stable periods
    elif B < 1.5:
        return 0.5   # half notes
    elif B < 3.0:
        return 1.0   # quarter notes — baseline
    elif B < 5.0:
        return 2.0   # eighth notes
    else:
        # Crisis: full expansion with collapse_risk modulation
        return 2.0 + collapse_risk * 3.0  # up to 5.0 → 32nd notes


def step_duration_beats(B: float) -> float:
    """How many musical beats does this historical time step occupy?
    
    Stable periods get compressed (fewer beats), crisis gets expanded.
    """
    if B < 0.5:
        return 2.0   # half note — stable, compressed
    elif B < 1.5:
        return 4.0   # whole bar
    elif B < 3.0:
        return 8.0   # 2 bars — more space for development
    else:
        return 12.0  # 3 bars — crisis gets the most musical space


# ══════════════════════════════════════════════════════════════════════
# Pitch Vocabulary
# ══════════════════════════════════════════════════════════════════════

class PitchVocabulary:
    """Multi-tier pitch system: pentatonic base + chromatic crisis extension."""
    
    def __init__(self, scale_intervals: List[int], root_note: int):
        self.root = root_note
        self.intervals = scale_intervals
        
        # Full scale across 4 octaves
        self.scale: List[int] = []
        for octave in range(4):
            base = root_note + (octave - 1) * 12
            for iv in scale_intervals:
                n = base + iv
                if 36 <= n <= 96:
                    self.scale.append(n)
        self.scale = sorted(set(self.scale))
        
        # All chromatic notes in range (for crisis)
        self.chromatic = list(range(36, 97))
    
    def scale_note(self, degree: int) -> int:
        """Get pentatonic note by degree (wraps around)."""
        if not self.scale:
            return self.root
        return self.scale[degree % len(self.scale)]
    
    def note_for_value(self, value: float, octave_shift: int = 0) -> int:
        """Map [0, 1] to a scale note. Higher values → higher notes."""
        n = len(self.scale)
        idx = min(int(value * n), n - 1)
        return self.scale[idx] + octave_shift * 12
    
    def crisis_note(self, base_degree: int, chaos: float, rng: np.random.Generator) -> int:
        """During crisis, introduce chromatic neighbors or leaps.
        
        chaos ∈ [0, 1]: 0 = pure pentatonic, 1 = full chromatic chaos.
        """
        base = self.scale_note(base_degree)
        
        if chaos < 0.3:
            # Mostly pentatonic, slight neighbor ornament
            return base
        
        if chaos < 0.6:
            # Chromatic neighbor tones
            neighbors = [base - 1, base + 1, base - 2, base + 2]
            neighbors = [n for n in neighbors if 36 <= n <= 96]
            if neighbors and rng.random() < chaos:
                return int(rng.choice(neighbors))
            return base
        
        # High chaos: wider chromatic leaps
        offset = int(rng.choice([-3, -2, -1, 1, 2, 3, 5, -5]))
        candidate = base + offset
        if 36 <= candidate <= 96:
            return candidate
        return base


# ══════════════════════════════════════════════════════════════════════
# MIDI Generation v2
# ══════════════════════════════════════════════════════════════════════

def generate_midi_v2(civ_name: str, output_path: str) -> str:
    import pretty_midi
    
    cfg = CIVILIZATIONS[civ_name]
    identity = CIV_IDENTITIES.get(civ_name, CIV_IDENTITIES["China_YellowRiver"])
    vocab = PitchVocabulary(identity.mode_intervals, identity.root_note)
    
    span = cfg["end"] - cfg["start"]
    T = span // TIME_STEP + 1
    t_grid = np.arange(cfg["start"], cfg["end"] + 1, TIME_STEP, dtype=np.float64)[:T]
    rs = get_repair_schedule(civ_name, T, t_grid.tolist())
    repair_events = [int(i) for i in np.where(rs > 0.5)[0]]
    
    print(f"  {civ_name}: T={T}, {len(repair_events)} repairs, "
          f"mode={identity.mode_name}, tempo={identity.tempo} BPM")
    
    rng = np.random.default_rng(42 + hash(civ_name) % 10000)
    
    # Simulate theories
    trajectories = {}
    for tkey, tinfo in THEORY_REGISTRY.items():
        params = {k: v * (1 + rng.normal(0, 0.05)) for k, v in tinfo["params"].items()}
        traj = tinfo["sim"](T=T, repair_schedule=rs.copy(), **params)
        trajectories[tkey] = traj + rng.normal(0, 0.02, traj.shape)
    
    # Derived signals
    I = trajectories["jin"][0]
    D_total = trajectories["jin"][1] + trajectories["jin"][2]
    B = np.divide(D_total, I, out=np.full_like(I, 100.0), where=I > 1e-6)
    collapse_risk = 1.0 / (1.0 + np.exp(-3.0 * (B - 2.0)))
    
    # ── Compute non-linear time map ──
    # Each step's duration in beats
    step_beats = np.array([step_duration_beats(float(B[t])) for t in range(T)])
    cumulative_beats = np.concatenate([[0], np.cumsum(step_beats)])
    total_beats = cumulative_beats[-1]
    
    bps = 60.0 / identity.tempo  # beat duration in seconds
    total_seconds = total_beats * bps
    
    print(f"    Total: {total_beats:.0f} beats, {total_seconds:.0f}s ({total_seconds/60:.1f} min)")
    
    midi = pretty_midi.PrettyMIDI(initial_tempo=identity.tempo)
    
    # ── Helper: convert step index to absolute time ──
    def step_time(t: int) -> float:
        return cumulative_beats[t] * bps
    
    def step_dur(t: int) -> float:
        return step_beats[t] * bps
    
    # ═══════════════════════════════════════════════════════════════
    # Layer 1: Bass — The Will
    # ═══════════════════════════════════════════════════════════════
    bass = pretty_midi.Instrument(program=identity.bass_prog, name="Bass - Will")
    bass_root = identity.root_note - 24  # 2 octaves below
    bass_notes = [bass_root, bass_root + 7, bass_root + 5]  # root, 5th, 4th
    
    current_bass = 0
    # Build bass from phrase boundaries
    phrase_boundaries = [-1] + repair_events + [T - 1]
    for pi in range(len(phrase_boundaries) - 1):
        p_start = phrase_boundaries[pi] + 1
        p_end = phrase_boundaries[pi + 1]
        
        # Bass note for this dynasty cycle
        bn = bass_notes[current_bass % 3]
        current_bass += 1
        
        # Sustain through the phrase
        start_t = step_time(p_start)
        end_t = step_time(p_end) + step_dur(p_end)
        
        # Crescendo toward repair event
        for t in range(p_start, p_end + 1):
            vel = 40 + int(20 * min(1.0, float(collapse_risk[t])))
            bass.notes.append(pretty_midi.Note(
                velocity=vel, pitch=bn,
                start=step_time(t),
                end=step_time(t) + step_dur(t) * 0.95,
            ))
    
    midi.instruments.append(bass)
    
    # ═══════════════════════════════════════════════════════════════
    # Layer 2: Harmony — Six Theory Voices
    # ═══════════════════════════════════════════════════════════════
    theory_names = ["jin", "turchin", "olson", "khaldun", "acemoglu", "beer"]
    for ti, tname in enumerate(theory_names):
        if tname not in trajectories:
            continue
        prog = identity.harmony_progs[ti % len(identity.harmony_progs)]
        inst = pretty_midi.Instrument(program=prog, name=f"Harmony-{tname}")
        
        var = trajectories[tname][0]
        oct_off = [-1, 0, -1, 0, 1, 0][ti]
        
        for t in range(T):
            t0 = step_time(t)
            dur = step_dur(t)
            b_val = float(B[t])
            
            value = float(var[t])
            note = vocab.note_for_value(value, oct_off)
            
            # Density: more notes during crisis
            density = time_compression_factor(b_val, float(collapse_risk[t]))
            
            if density <= 0.3:
                # One long note
                vel = int(30 + abs(value) * 30)
                inst.notes.append(pretty_midi.Note(
                    velocity=vel, pitch=note,
                    start=t0, end=t0 + dur * 0.9,
                ))
            elif density <= 1.0:
                # Quarter notes
                n_notes = max(1, int(density * 4))
                sub_dur = dur / n_notes
                for i in range(n_notes):
                    nn = vocab.note_for_value(value + rng.normal(0, 0.05), oct_off)
                    inst.notes.append(pretty_midi.Note(
                        velocity=int(30 + abs(value) * 40),
                        pitch=nn,
                        start=t0 + i * sub_dur,
                        end=t0 + (i + 0.8) * sub_dur,
                    ))
            else:
                # Eighth/sixteenth notes with chromaticism
                n_notes = max(4, int(density * 4))
                sub_dur = dur / n_notes
                chaos = min(1.0, float(collapse_risk[t]))
                for i in range(n_notes):
                    deg = min(int(value * len(vocab.scale)), len(vocab.scale) - 1)
                    nn = vocab.crisis_note(deg, chaos, rng)
                    nn += oct_off * 12
                    inst.notes.append(pretty_midi.Note(
                        velocity=int(35 + abs(value) * 40 + chaos * 20),
                        pitch=max(36, min(96, nn)),
                        start=t0 + i * sub_dur,
                        end=t0 + (i + 0.7) * sub_dur,
                    ))
        
        midi.instruments.append(inst)
    
    # ═══════════════════════════════════════════════════════════════
    # Layer 3: Melody — Dynasty Narrative
    # ═══════════════════════════════════════════════════════════════
    melody = pretty_midi.Instrument(program=identity.melody_prog, name="Melody - Dynasty")
    
    for pi in range(len(phrase_boundaries) - 1):
        p_start = phrase_boundaries[pi] + 1
        p_end = phrase_boundaries[pi + 1]
        if p_end <= p_start:
            continue
        
        seg_I = I[p_start:p_end + 1]
        p_peak = p_start + int(np.argmax(seg_I))
        p_len = p_end - p_start + 1
        
        # ── Phrase-level dynamic arc: p → mp → f → mp → p ──
        for local_t, global_t in enumerate(range(p_start, p_end + 1)):
            t0 = step_time(global_t)
            dur = step_dur(global_t)
            
            i_val = float(I[global_t])
            b_val = float(B[global_t])
            cr = float(collapse_risk[global_t])
            
            # Pitch contour: ascent → peak → descent
            if local_t < (p_peak - p_start):
                deg = int((local_t / max(1, p_peak - p_start)) * (len(vocab.scale) - 1))
            elif global_t == p_peak:
                deg = len(vocab.scale) - 1  # highest pentatonic note
            else:
                prog = (global_t - p_peak) / max(1, p_end - p_peak)
                deg = max(0, (len(vocab.scale) - 1) - int(prog * len(vocab.scale)))
            
            # Dynamic shape: crescendo to peak, decrescendo after
            arc_progress = local_t / max(1, p_len - 1)
            if arc_progress < 0.5:
                dyn_factor = 0.3 + arc_progress * 1.4  # 0.3 → 1.0
            else:
                dyn_factor = 1.0 - (arc_progress - 0.5) * 1.4  # 1.0 → 0.3
            
            base_vel = int(30 + dyn_factor * 70)  # 30-100 range
            
            # Note density from time compression
            density = time_compression_factor(b_val, cr)
            chaos = min(1.0, cr)
            
            if density <= 0.3:
                # Very stable: long sustained note, possibly tied across steps
                note = vocab.scale_note(deg)
                vel = min(127, base_vel + int(i_val * 20))
                melody.notes.append(pretty_midi.Note(
                    velocity=vel, pitch=note,
                    start=t0, end=t0 + dur * 0.95,
                ))
                
            elif density <= 0.7:
                # Stable: half notes, simple rhythm
                note = vocab.scale_note(deg)
                vel = min(127, base_vel + int(i_val * 20))
                melody.notes.append(pretty_midi.Note(
                    velocity=vel, pitch=note,
                    start=t0, end=t0 + dur * 0.85,
                ))
                # Add a slight rest between steps
                
            elif density <= 1.5:
                # Moderate: quarter notes, some ornament
                n_sub = max(2, int(density * 2))
                sd = dur / n_sub
                for s in range(n_sub):
                    sdg = deg
                    if s > 0 and s % 2 == 0:
                        sdg = max(0, min(len(vocab.scale) - 1, deg + rng.choice([-1, 1])))
                    sn = vocab.scale_note(sdg)
                    vel = min(127, base_vel + int(chaos * 20))
                    st = t0 + s * sd
                    melody.notes.append(pretty_midi.Note(
                        velocity=vel, pitch=sn,
                        start=st, end=st + sd * 0.75,  # staccato feel
                    ))
                    
            else:
                # Crisis: dense figuration with chromatic passing tones
                n_sub = max(6, int(density * 3))
                sd = dur / n_sub
                
                for s in range(n_sub):
                    sub_pos = s / max(1, n_sub - 1)
                    
                    # During crisis, the melodic line becomes more angular
                    if chaos > 0.5 and sub_pos > 0.3 and sub_pos < 0.7:
                        # Wide leap in middle of crisis
                        sdg = deg + rng.choice([-3, -2, 2, 3])
                    else:
                        # Chromatic approach
                        if rng.random() < chaos:
                            sdg = deg + rng.choice([-1, 1])
                        else:
                            sdg = deg
                    
                    # Use crisis note with chromatic possibility
                    if chaos > 0.4:
                        sn = vocab.crisis_note(sdg % len(vocab.scale), chaos, rng)
                    else:
                        sn = vocab.scale_note(sdg % len(vocab.scale))
                    
                    # Velocity: accent pattern on strong beats
                    vel = base_vel
                    if s % 4 == 0:
                        vel = min(127, base_vel + 15)  # downbeat accent
                    if chaos > 0.6 and s % 3 == 0:
                        vel = min(127, base_vel + 20)  # syncopated accent
                    
                    st = t0 + s * sd
                    et = st + sd * (0.5 if chaos > 0.6 else 0.7)  # shorter in crisis
                    
                    melody.notes.append(pretty_midi.Note(
                        velocity=vel, pitch=max(36, min(96, sn)),
                        start=st, end=et,
                    ))
            
            # ── Repair event: cadenza figure ──
            if rs[global_t] > 0.5:
                cs = t0 + dur * 0.15  # start cadenza after short pause
                cdur = dur * 0.7       # cadenza takes 70% of the step
                
                # Build a descending/ascending cadenza through the scale
                cadenza_notes = min(8, len(vocab.scale))
                c_notes = []
                # Descending pentatonic run
                for ci in range(cadenza_notes):
                    c_notes.append(vocab.scale[-(ci % len(vocab.scale)) - 1])
                # Final resolution up to tonic
                c_notes.append(vocab.scale[0] + 12)  # octave up
                
                for ci, cn in enumerate(c_notes):
                    cs_i = cs + ci * cdur / len(c_notes)
                    ce_i = cs_i + cdur / len(c_notes) * 0.8
                    vel = 80 + int(20 * (ci / len(c_notes)))  # crescendo through cadenza
                    if ci == len(c_notes) - 1:
                        vel = 120  # final chord forte
                        ce_i = cs_i + cdur  # hold final note
                    melody.notes.append(pretty_midi.Note(
                        velocity=vel, pitch=cn,
                        start=cs_i, end=ce_i,
                    ))
            
            # ── Add silence/rest after repair events ──
            if global_t in repair_events and global_t < T - 1:
                # Next step starts after a brief pause — no notes during transition
                pass
    
    midi.instruments.append(melody)
    
    # ── Save ──
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    midi.write(output_path)
    total_notes = sum(len(i.notes) for i in midi.instruments)
    print(f"    Saved: {os.path.basename(output_path)}")
    print(f"    {len(midi.instruments)} instruments, {total_notes} notes, "
          f"{total_seconds/60:.1f} min @ {identity.tempo} BPM, mode={identity.mode_name}")
    
    return output_path


# ══════════════════════════════════════════════════════════════════════
# Audio Rendering
# ══════════════════════════════════════════════════════════════════════

def find_soundfont() -> str | None:
    for p in SOUNDFONTS:
        if os.path.exists(p):
            return p
    return None


def midi_to_wav(midi_path: str, wav_path: str, soundfont: str) -> bool:
    cmd = ["fluidsynth", "-ni", "-g", "3.0", "-r", "44100",
           soundfont, midi_path, "-F", wav_path, "-q"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        return r.returncode == 0 and os.path.exists(wav_path)
    except Exception:
        return False


def wav_to_mp3(wav_path: str, mp3_path: str) -> bool:
    cmd = ["ffmpeg", "-y", "-i", wav_path, "-codec:a", "libmp3lame",
           "-b:a", "192k", mp3_path]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return r.returncode == 0 and os.path.exists(mp3_path)
    except Exception:
        return False


def render_civ(civ_name: str, output_dir: str, midi_only: bool = False) -> dict:
    safe = civ_name.replace("_", "-").lower()
    midi_path = os.path.join(output_dir, f"{safe}-schopenhauer.mid")
    
    t0 = time.time()
    midi_path = generate_midi_v2(civ_name, midi_path)
    result = {"midi": midi_path, "civ": civ_name, "gen_s": time.time() - t0}
    
    if midi_only:
        return result
    
    sf = find_soundfont()
    if not sf:
        print("    !! No SoundFont found")
        return result
    
    wav_path = os.path.join(output_dir, f"{safe}-schopenhauer.wav")
    if midi_to_wav(midi_path, wav_path, sf):
        result["wav"] = wav_path
        mp3_path = os.path.join(output_dir, f"{safe}-schopenhauer.mp3")
        if wav_to_mp3(wav_path, mp3_path):
            result["mp3"] = mp3_path
            print(f"    MP3: {os.path.getsize(mp3_path)/1e6:.1f} MB")
    
    return result


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Schopenhauerian Music v2")
    parser.add_argument("--civ", default="China_YellowRiver")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--midi-only", action="store_true")
    parser.add_argument("--output", "-o", default=str(OUTPUT_DIR))
    parser.add_argument("--play", action="store_true")
    args = parser.parse_args()
    
    os.makedirs(args.output, exist_ok=True)
    civs = list(CIVILIZATIONS.keys()) if args.all else [args.civ]
    
    print(f"\n{'='*60}")
    print(f"Schopenhauerian Music Engine v2 — Time-Compressed")
    print(f"{'='*60}\n")
    
    results = []
    for civ in civs:
        if civ not in CIVILIZATIONS:
            print(f"  Unknown: {civ}")
            continue
        print(f"[{civ}]")
        result = render_civ(civ, args.output, midi_only=args.midi_only)
        results.append(result)
        print()
    
    print(f"{'='*60}")
    n_midi = sum(1 for r in results if "midi" in r)
    n_mp3 = sum(1 for r in results if "mp3" in r)
    print(f"Done: {n_midi} MIDI, {n_mp3} MP3 → {args.output}")
    
    if args.play and results:
        mp3 = results[0].get("mp3", "")
        if mp3 and os.path.exists(mp3):
            subprocess.run(["ffplay", "-nodisp", "-autoexit", mp3])
    
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
