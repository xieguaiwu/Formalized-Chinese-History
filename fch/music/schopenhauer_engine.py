#!/usr/bin/env python3
"""
Schopenhauerian Music Engine — Core Implementation
====================================================

Transforms formalized civilization-dynamics trajectories into a three-layer
musical structure rooted in Schopenhauer's metaphysics of music:

  Layer 1 — Bass (Will, inorganic nature)
    The civilization timeline as slow, deep pedal tones.
    Moves only at major repair events.  The blind striving ground.

  Layer 2 — Harmony (Grades of the Will's objectification)
    Six theory-dynamics voices, one per macrohistorical theory.
    Each voice's pitch and intensity are driven by its latent variables.
    Dissonance = will's dissatisfaction; consonance = satisfaction.

  Layer 3 — Melody (Will in its highest form — human history)
    The dynasty cycle as a narrative arc: rise (striving), peak (satisfaction),
    decline (suffering), collapse, repair (renewed striving).
    Driven by Jin's integration I(t) and brittleness B(t).

Chinese pentatonic (宫 商 角 徵 羽) used as the harmonic foundation,
mapping the five-element philosophy to the dynasty life-cycle.

Output: MIDI file (playable anywhere), rendered with FluidSynth to WAV/MP3.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pretty_midi

# ── Ensure package root on sys.path ────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from fch.model.repair_schedules import get_repair_schedule
from fch.model.theory_dynamics import THEORY_REGISTRY


# ══════════════════════════════════════════════════════════════════════
# Musical Constants — Chinese Pentatonic (C 宫 = tonic)
# ══════════════════════════════════════════════════════════════════════

PENTATONIC_INTERVALS = [0, 2, 4, 7, 9]  # semitones from tonic: C D E G A
PENTATONIC_NAMES = ["宫", "商", "角", "徵", "羽"]
# Five-element mapping for dynasty cycle:
#   宫(C)=Earth=center/stability  商(D)=Metal=decline   角(E)=Wood=growth
#   徵(G)=Fire=peak              羽(A)=Water=renewal/repair

# Pentatonic modes built on each degree (for different emotional registers)
PENTA_MODES = {
    "宫": [0, 2, 4, 7, 9],   # Gong mode — stable, centered
    "商": [2, 4, 7, 9, 12],  # Shang mode — metallic, declining
    "角": [4, 7, 9, 12, 14], # Jue mode — woody, growing
    "徵": [7, 9, 12, 14, 16],# Zhi mode — fiery, peak
    "羽": [9, 12, 14, 16, 19],# Yu mode — watery, renewal
}

# MIDI note numbers for octave anchors
MIDDLE_C = 60
BASS_LOW = 36   # C2
BASS_HIGH = 48  # C3
HARMONY_LOW = 48  # C3
HARMONY_HIGH = 72  # C5
MELODY_LOW = 60   # C4
MELODY_HIGH = 84  # C6

# Tempo — civilization pace: ~72 BPM, one beat ≈ 1 model step (25 years)
DEFAULT_TEMPO = 72
SECONDS_PER_BEAT = 60.0 / DEFAULT_TEMPO

# MIDI instruments for each layer (General MIDI program numbers)
BASS_INSTRUMENT = 14    # Tubular Bells — deep, ceremonial, timeless
BASS_INSTRUMENT_ALT = 33  # Acoustic Bass
HARMONY_INSTRUMENTS = {
    "jin": 49,       # String Ensemble 2 — complex texture
    "turchin": 62,   # Synth Brass 1 — martial, elite competition
    "olson": 13,     # Marimba — institutional layers
    "khaldun": 95,   # Pad 7 (Halo) — desert, asabiyya
    "acemoglu": 7,   # Harpsichord — institutional precision
    "beer": 91,      # Pad 3 (Polysynth) — cybernetic
}
MELODY_INSTRUMENT = 73  # Flute — the human voice of the will
MELODY_INSTRUMENT_ALT = 41  # Violin — more expressive

# Chinese-instrument mappings (if using a Chinese soundfont)
CHINESE_INSTRUMENTS = {
    "guqin": None,    # would map to a Chinese SF2 bank
    "erhu": None,
    "dizi": None,     # bamboo flute
}

# Velocity ranges (0-127)
VEL_PPP = 30
VEL_PP = 50
VEL_P = 64
VEL_MF = 80
VEL_F = 96
VEL_FF = 112
VEL_FFF = 127


# ══════════════════════════════════════════════════════════════════════
# Data Types
# ══════════════════════════════════════════════════════════════════════

@dataclass
class TheoryTrajectory:
    """Latent trajectory from one theory simulation."""
    name: str
    data: np.ndarray          # shape (dim, T)
    dim: int
    latent_names: List[str]
    repair_schedule: np.ndarray  # shape (T,)


@dataclass
class CivilizationScore:
    """Complete score data for one civilization."""
    name: str
    T: int
    time_span: str
    time_grid: np.ndarray       # shape (T,) — calendar years
    repair_schedule: np.ndarray  # shape (T,) — binary
    theories: Dict[str, TheoryTrajectory]
    # ── Derived musical features ──
    integration: np.ndarray     # shape (T,) — from Jin's I dimension
    brittleness: np.ndarray     # shape (T,) — D/I
    collapse_risk: np.ndarray   # shape (T,) — sigmoid(B)
    repair_events: List[int]    # indices where repair occurs
    
    @property
    def n_repairs(self) -> int:
        return len(self.repair_events)


# ══════════════════════════════════════════════════════════════════════
# Core Engine
# ══════════════════════════════════════════════════════════════════════

class SchopenhauerEngine:
    """Three-layer music generator for civilization dynamics.
    
    Schopenhauer wrote: "Music is the direct copy of the will itself."
    This engine maps the formalized 24 Histories data onto:
    
      Bass   — the Will as blind striving (civilization substrate)
      Harmony — the grades of objectification (six theory dynamics)
      Melody  — the world as representation (dynasty narrative arcs)
    """
    
    def __init__(
        self,
        base_octave: int = 3,        # C3 = MIDI 48
        tempo: int = DEFAULT_TEMPO,
        scale_root: int = 0,          # semitones above C (0 = C 宫)
        use_chinese_instruments: bool = False,
        seed: int = 42,
    ):
        self.base_octave = base_octave
        self.tempo = tempo
        self.scale_root = scale_root
        self.use_chinese_instruments = use_chinese_instruments
        self.rng = np.random.default_rng(seed)
        
        # Build scale arrays
        self._build_scales()
    
    def _build_scales(self) -> None:
        """Build pentatonic scale arrays across usable octave ranges."""
        root = self.scale_root
        
        # 3 octaves for melody
        self.melody_scale = []
        for octave in range(3):
            base = (self.base_octave + 1 + octave) * 12  # start C4
            for interval in PENTATONIC_INTERVALS:
                note = base + root + interval
                if MELODY_LOW <= note <= MELODY_HIGH:
                    self.melody_scale.append(note)
        
        # 2 octaves for harmony
        self.harmony_scale = []
        for octave in range(2):
            base = (self.base_octave + octave) * 12
            for interval in PENTATONIC_INTERVALS:
                note = base + root + interval
                if HARMONY_LOW <= note <= HARMONY_HIGH:
                    self.harmony_scale.append(note)
        
        # 1.5 octaves for bass
        self.bass_scale = []
        for octave in range(2):
            base = (self.base_octave - 1 + octave) * 12
            for interval in [0, 7, 9]:  # 宫, 徵, 羽 only (structural tones)
                note = base + root + interval
                if BASS_LOW <= note <= BASS_HIGH:
                    self.bass_scale.append(note)
    
    # ── Value → musical parameter mapping ──────────────────────────
    
    def value_to_scale_degree(self, value: float, n_degrees: int = 5) -> int:
        """Map [0, 1] to a scale degree index [0, n_degrees)."""
        clamped = max(0.0, min(1.0, value))
        return min(int(clamped * n_degrees), n_degrees - 1)
    
    def value_to_velocity(self, value: float, v_min: int = VEL_PP, v_max: int = VEL_FF) -> int:
        """Map [0, 1] to MIDI velocity."""
        clamped = max(0.0, min(1.0, value))
        return int(v_min + clamped * (v_max - v_min))
    
    def velocity_for_brittleness(self, B: float) -> int:
        """High brittleness → loud, aggressive. Uses nonlinear mapping."""
        B_clamped = max(0.0, min(B, 10.0))
        norm = np.tanh(B_clamped) / np.tanh(10.0)  # saturating
        return self.value_to_velocity(norm, VEL_P, VEL_FFF)
    
    def note_from_scale(self, degree: int, scale: List[int]) -> int:
        """Get MIDI note from a scale by degree index."""
        if not scale:
            return MIDDLE_C
        idx = degree % len(scale)
        return scale[idx]
    
    # ── Layer 1: Bass — The Will ───────────────────────────────────
    
    def generate_bass(
        self,
        score: CivilizationScore,
        midi: pretty_midi.PrettyMIDI,
    ) -> pretty_midi.Instrument:
        """Generate the bass track — the blind striving Will, inorganic ground.
        
        The bass moves only at major repair events, using deep pedal tones.
        Each repair shifts the tonal center, representing the will's redirection.
        Between repairs: long held notes, the will's ceaseless striving.
        """
        instrument = pretty_midi.Instrument(
            program=BASS_INSTRUMENT,
            name="Bass - The Will (blind striving)"
        )
        
        beat_duration = SECONDS_PER_BEAT
        hold_length = 4.0  # 4 beats per bass note
        
        # Map repair events to bass tonal shifts
        # The bass moves through the structural tones (宫 徵 羽)
        # following the repair schedule
        bass_notes: List[Tuple[float, float, int, int]] = []  # (start, end, note, velocity)
        
        tonic_idx = 0  # starts on 宫
        
        for t in range(score.T):
            start_time = t * beat_duration
            end_time = (t + 1) * beat_duration
            
            is_repair = score.repair_schedule[t] > 0.5
            is_post_repair = t > 0 and score.repair_schedule[t - 1] > 0.5
            
            if is_repair:
                # Shift the bass tonal center at repair events
                # Dynasty founding: shift to 宫 (earth, stability)
                # Collapse: shift to 羽 (water, renewal)
                if score.integration[t] < 0.3:
                    tonic_idx = 4  # 羽 — water, the dissolution before rebirth
                else:
                    tonic_idx = 0  # 宫 — earth, the new foundation
            
            # Bass note: sustain the current tonal center
            bass_degree = tonic_idx  # 宫, 徵, or 羽
            note = self.note_from_scale(bass_degree, self.bass_scale)
            
            # Velocity: louder during crises, softer during stable periods
            if score.brittleness[t] > 3.0:
                vel = VEL_MF
            elif score.brittleness[t] > 1.5:
                vel = VEL_P
            else:
                vel = VEL_PP
            
            # Add bass note — sustained, with slight overlap for legato
            note_start = start_time
            note_end = end_time + 0.1  # slight overlap
            
            bass_notes.append((note_start, note_end, note, vel))
        
        # Merge consecutive identical notes for longer sustains
        merged: List[Tuple[float, float, int, int]] = []
        for ns, ne, note, vel in bass_notes:
            if merged and merged[-1][2] == note and abs(merged[-1][3] - vel) < 10:
                # Extend previous note
                merged[-1] = (merged[-1][0], ne, note, max(merged[-1][3], vel))
            else:
                merged.append((ns, ne, note, vel))
        
        for start_t, end_t, note, vel in merged:
            midi_note = pretty_midi.Note(
                velocity=vel,
                pitch=note,
                start=start_t,
                end=end_t,
            )
            instrument.notes.append(midi_note)
        
        return instrument
    
    # ── Layer 2: Harmony — Theory Dynamics ─────────────────────────
    
    def generate_harmony(
        self,
        score: CivilizationScore,
        midi: pretty_midi.PrettyMIDI,
    ) -> List[pretty_midi.Instrument]:
        """Generate harmony tracks — one voice per theory.
        
        Each of the six macrohistorical theories becomes a voice
        in the harmonic texture.  Together they form evolving chords
        whose consonance/dissonance tracks the civilization's health.
        
        Schopenhauer: middle voices represent intermediate grades
        of the will's objectification — the "organic" realm of
        structural forces (population, institutions, elites).
        """
        instruments = []
        
        theory_order = ["jin", "turchin", "olson", "khaldun", "acemoglu", "beer"]
        theory_octave_offsets = [0, 0, -1, 0, 1, -1]  # spread across octaves
        
        beat_duration = SECONDS_PER_BEAT
        
        for theory_idx, theory_name in enumerate(theory_order):
            if theory_name not in score.theories:
                continue
            
            traj = score.theories[theory_name]
            program = HARMONY_INSTRUMENTS.get(theory_name, 0)
            oct_off = theory_octave_offsets[theory_idx]
            
            inst_name = f"Harmony - {theory_name.title()}"
            instrument = pretty_midi.Instrument(program=program, name=inst_name)
            
            # Use the primary latent variable to drive pitch
            primary_var = traj.data[0]  # first dimension
            
            for t in range(score.T):
                start_t = t * beat_duration
                end_t = (t + 0.95) * beat_duration  # slight gap for articulation
                
                value = float(primary_var[t])
                degree = self.value_to_scale_degree(value, 5)
                note = self.note_from_scale(degree, self.harmony_scale)
                note += oct_off * 12  # octave offset
                note = max(HARMONY_LOW, min(HARMONY_HIGH, note))
                
                # Velocity: theory "activation" based on variable magnitude
                # + extra intensity near repair events
                is_near_repair = False
                for event_idx in score.repair_events:
                    if abs(t - event_idx) <= 2:
                        is_near_repair = True
                        break
                
                base_vel = self.value_to_velocity(abs(value), VEL_PP, VEL_MF)
                if is_near_repair:
                    base_vel = min(127, base_vel + 15)
                
                midi_note = pretty_midi.Note(
                    velocity=base_vel,
                    pitch=note,
                    start=start_t,
                    end=end_t,
                )
                instrument.notes.append(midi_note)
            
            instruments.append(instrument)
        
        return instruments
    
    # ── Layer 3: Melody — Dynasty Narrative ────────────────────────
    
    def generate_melody(
        self,
        score: CivilizationScore,
        midi: pretty_midi.PrettyMIDI,
    ) -> pretty_midi.Instrument:
        """Generate the melody — the will's story in human history.
        
        Melody traces the dynasty cycle: rise (striving) → peak
        (satisfaction) → decline (suffering) → collapse → repair
        (renewed striving).  Each dynasty cycle is one musical phrase.
        
        Driven by Jin's integration I(t) for contour, brittleness B(t)
        for rhythmic density and ornamentation.
        """
        instrument = pretty_midi.Instrument(
            program=MELODY_INSTRUMENT,
            name="Melody - The World as Representation"
        )
        
        beat_duration = SECONDS_PER_BEAT
        
        # Find dynasty cycle boundaries (repair events delimit phrases)
        repair_idxs = [-1] + score.repair_events + [score.T - 1]  # boundary sentinels
        phrases: List[Tuple[int, int, int]] = []  # (start, peak, end)
        
        for i in range(len(repair_idxs) - 1):
            start = repair_idxs[i] + 1
            end = repair_idxs[i + 1]
            if end <= start:
                continue
            
            # Find peak integration within this dynasty cycle
            segment_I = score.integration[start:end + 1]
            if len(segment_I) == 0:
                continue
            peak_local = start + int(np.argmax(segment_I))
            phrases.append((start, peak_local, end))
        
        # Generate melody for each dynasty cycle
        for phrase_start, phrase_peak, phrase_end in phrases:
            phrase_len = phrase_end - phrase_start + 1
            
            for local_t, global_t in enumerate(range(phrase_start, phrase_end + 1)):
                start_t = global_t * beat_duration
                
                I_val = float(score.integration[global_t])
                B_val = float(score.brittleness[global_t])
                collapse_risk = float(score.collapse_risk[global_t])
                
                # ── Pitch contour ──
                # Rising dynasty (I increasing): ascending melody
                # Peak: highest notes, most consonant
                # Declining dynasty (I decreasing): descending, chromatic
                # Collapse: extreme leaps, dissonant intervals
                relative_pos = local_t / max(1, phrase_len - 1)
                
                if local_t < (phrase_peak - phrase_start):
                    # Rising phase: gradual ascent
                    ascent_progress = local_t / max(1, phrase_peak - phrase_start)
                    degree = int(ascent_progress * 4)  # 0→4 ascending
                elif global_t == phrase_peak:
                    # Peak: hold at the top
                    degree = 4
                else:
                    # Declining phase: descent with increasing chromaticism
                    decline_progress = (local_t - (phrase_peak - phrase_start)) / max(1, phrase_end - phrase_peak)
                    degree = max(0, 4 - int(decline_progress * 5))
                
                # Add perturbation from brittleness
                if B_val > 2.0:
                    degree += self.rng.choice([-1, 0, 1])
                degree = max(0, min(4, degree))
                
                note = self.note_from_scale(degree, self.melody_scale)
                
                # ── Rhythm ──
                # Stable periods: longer notes
                # High brittleness / collapse risk: shorter, faster notes
                if collapse_risk > 0.7:
                    # Crisis: rapid rhythmic figures
                    n_subnotes = self.rng.choice([2, 3, 4])
                    sub_duration = beat_duration / n_subnotes
                    
                    for s in range(n_subnotes):
                        sub_start = start_t + s * sub_duration
                        sub_end = sub_start + sub_duration * 0.85
                        
                        # Add ornamental neighbor tones
                        sub_degree = degree
                        if s % 2 == 1:
                            sub_degree = (degree + self.rng.choice([-1, 1])) % 5
                        sub_note = self.note_from_scale(sub_degree, self.melody_scale)
                        
                        vel = self.velocity_for_brittleness(B_val)
                        midi_note = pretty_midi.Note(
                            velocity=vel,
                            pitch=sub_note,
                            start=sub_start,
                            end=sub_end,
                        )
                        instrument.notes.append(midi_note)
                
                elif collapse_risk > 0.4:
                    # Moderate risk: duplets
                    sub_duration = beat_duration / 2
                    for s in range(2):
                        sub_start = start_t + s * sub_duration
                        sub_end = sub_start + sub_duration * 0.85
                        sub_degree = degree if s == 0 else (degree + 1) % 5
                        sub_note = self.note_from_scale(sub_degree, self.melody_scale)
                        vel = self.value_to_velocity(I_val, VEL_P, VEL_F)
                        instrument.notes.append(pretty_midi.Note(
                            velocity=vel, pitch=sub_note,
                            start=sub_start, end=sub_end,
                        ))
                
                else:
                    # Stable: single held note
                    note_duration = beat_duration * (1.8 if I_val > 0.6 else 1.0)
                    end_t = min(start_t + note_duration, (global_t + 1) * beat_duration)
                    
                    vel = self.value_to_velocity(I_val, VEL_P, VEL_MF)
                    midi_note = pretty_midi.Note(
                        velocity=vel,
                        pitch=note,
                        start=start_t,
                        end=end_t,
                    )
                    instrument.notes.append(midi_note)
                
                # ── Repair events: cadence figures ──
                if score.repair_schedule[global_t] > 0.5:
                    cadence_start = global_t * beat_duration + beat_duration * 0.1
                    
                    # Cadence: 角→徵→羽→宫 (E→G→A→C) — growth→peak→water→earth
                    cadence_pitches = [
                        self.note_from_scale(2, self.melody_scale),  # 角
                        self.note_from_scale(3, self.melody_scale),  # 徵
                        self.note_from_scale(4, self.melody_scale),  # 羽
                        self.note_from_scale(0, self.melody_scale),  # 宫
                    ]
                    
                    for ci, cp in enumerate(cadence_pitches):
                        cs = cadence_start + ci * beat_duration * 0.25
                        ce = cs + beat_duration * 0.3
                        instrument.notes.append(pretty_midi.Note(
                            velocity=VEL_FF if ci == 3 else VEL_MF,
                            pitch=cp,
                            start=cs,
                            end=ce,
                        ))
        
        return instrument
    
    # ── Complete MIDI Generation ───────────────────────────────────
    
    def generate_midi(self, score: CivilizationScore) -> pretty_midi.PrettyMIDI:
        """Generate complete three-layer MIDI for one civilization."""
        # Calculate total duration
        total_beats = score.T
        total_seconds = total_beats * SECONDS_PER_BEAT
        
        # 2 extra beats for final resonance
        midi = pretty_midi.PrettyMIDI(initial_tempo=self.tempo)
        
        # Layer 1: Bass
        bass_inst = self.generate_bass(score, midi)
        midi.instruments.append(bass_inst)
        
        # Layer 2: Harmony
        harmony_insts = self.generate_harmony(score, midi)
        for hi in harmony_insts:
            midi.instruments.append(hi)
        
        # Layer 3: Melody
        melody_inst = self.generate_melody(score, midi)
        midi.instruments.append(melody_inst)
        
        return midi


# ══════════════════════════════════════════════════════════════════════
# Score Construction — Bridge from Theory Dynamics to Music
# ══════════════════════════════════════════════════════════════════════


def build_civilization_score(
    civ_name: str,
    civ_config: Dict[str, Any],
    time_step: int = 25,
    noise: float = 0.02,
) -> CivilizationScore:
    """Simulate all 6 theories for a civilization and build a musical score.
    
    Args:
        civ_name: e.g. 'China_YellowRiver'
        civ_config: {'start': -2000, 'end': 1911}
        time_step: years per model step
        noise: observation noise level
        
    Returns:
        CivilizationScore with all theory trajectories and derived features.
    """
    start_year = civ_config["start"]
    end_year = civ_config["end"]
    span = end_year - start_year
    T = span // time_step + 1
    time_grid = np.arange(start_year, end_year + 1, time_step, dtype=np.float64)
    
    if len(time_grid) > T:
        time_grid = time_grid[:T]
    elif len(time_grid) < T:
        time_grid = np.pad(time_grid, (0, T - len(time_grid)), 'edge')
    
    # Get repair schedule
    rs = get_repair_schedule(civ_name, T, time_grid.tolist())
    
    # Simulate all 6 theories
    theories: Dict[str, TheoryTrajectory] = {}
    rng = np.random.default_rng(42)
    
    for theory_key, theory_info in THEORY_REGISTRY.items():
        sim_fn = theory_info["sim"]
        params = theory_info["params"].copy()
        dim = theory_info["dim"]
        latent_names = theory_info["latent_names"]
        
        # Add small jitter to params for each civ to get unique trajectories
        jittered_params = {}
        for k, v in params.items():
            jittered_params[k] = v * (1.0 + rng.normal(0, 0.05))
        
        # Run simulation
        trajectory = sim_fn(T=T, repair_schedule=rs.copy(), **jittered_params)
        
        # Add observation noise
        noisy_trajectory = trajectory + rng.normal(0, noise, trajectory.shape)
        
        theories[theory_key] = TheoryTrajectory(
            name=theory_key,
            data=noisy_trajectory,
            dim=dim,
            latent_names=latent_names,
            repair_schedule=rs.copy(),
        )
    
    # Derive musical features from Jin's theory (primary driver)
    jin_traj = theories["jin"].data
    I = jin_traj[0]     # Integration
    D_pol = jin_traj[1]  # Political disorganization
    D_econ = jin_traj[2] # Economic disorganization
    
    # Brittleness B = D_total / I
    D_total = D_pol + D_econ
    B = np.divide(D_total, I, out=np.full_like(I, 100.0), where=I > 1e-6)
    
    # Collapse risk: sigmoid transformation of brittleness
    collapse_risk = 1.0 / (1.0 + np.exp(-3.0 * (B - 2.0)))
    
    # Repair event indices
    repair_events = [int(i) for i in np.where(rs > 0.5)[0]]
    
    return CivilizationScore(
        name=civ_name,
        T=T,
        time_span=f"{start_year}–{end_year}",
        time_grid=time_grid,
        repair_schedule=rs,
        theories=theories,
        integration=I,
        brittleness=B,
        collapse_risk=collapse_risk,
        repair_events=repair_events,
    )


# ══════════════════════════════════════════════════════════════════════
# Main Interface
# ══════════════════════════════════════════════════════════════════════

CIVILIZATIONS: Dict[str, Dict[str, Any]] = {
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


def render_civilization_midi(
    civ_name: str = "China_YellowRiver",
    output_dir: str | None = None,
    render_audio: bool = True,
) -> Dict[str, str]:
    """Generate MIDI (and optionally audio) for one civilization.
    
    Args:
        civ_name: Civilization key from CIVILIZATIONS.
        output_dir: Directory for output files (default: results/music/).
        render_audio: If True, also render WAV with FluidSynth.
        
    Returns:
        Dict with paths: {'midi': ..., 'wav': ... (if rendered)}.
    """
    if civ_name not in CIVILIZATIONS:
        available = list(CIVILIZATIONS.keys())
        raise KeyError(f"Unknown civilization '{civ_name}'. Available: {available}")
    
    # Set up output
    if output_dir is None:
        output_dir = str(ROOT / "results" / "music")
    os.makedirs(output_dir, exist_ok=True)
    
    # Build score
    print(f"  Simulating theories for {civ_name}...")
    t0 = time.time()
    score = build_civilization_score(civ_name, CIVILIZATIONS[civ_name])
    dt_build = time.time() - t0
    print(f"    Built score in {dt_build:.1f}s: T={score.T}, "
          f"{score.n_repairs} repair events, "
          f"span={score.time_span}")
    
    # Generate MIDI
    print(f"  Composing three-layer Schopenhauerian score...")
    t0 = time.time()
    engine = SchopenhauerEngine()
    midi = engine.generate_midi(score)
    dt_compose = time.time() - t0
    print(f"    Composed in {dt_compose:.1f}s: "
          f"{len(midi.instruments)} instruments, "
          f"{sum(len(i.notes) for i in midi.instruments)} notes")
    
    # Save MIDI
    safe_name = civ_name.replace("_", "-").lower()
    midi_path = os.path.join(output_dir, f"{safe_name}-schopenhauer.mid")
    midi.write(midi_path)
    print(f"  MIDI → {midi_path}")
    
    result = {"midi": midi_path}
    
    # Render audio
    if render_audio:
        wav_path = os.path.join(output_dir, f"{safe_name}-schopenhauer.wav")
        _render_with_fluidsynth(midi_path, wav_path)
        result["wav"] = wav_path
    
    return result


def _render_with_fluidsynth(midi_path: str, wav_path: str) -> None:
    """Render MIDI to WAV using FluidSynth and the system SoundFont."""
    soundfont_paths = [
        "/usr/share/soundfonts/FluidR3_GM.sf2",
        "/usr/share/sounds/sf2/default.sf2",
        "/usr/share/soundfonts/default.sf2",
    ]
    
    sf_path = None
    for p in soundfont_paths:
        if os.path.exists(p):
            sf_path = p
            break
    
    if sf_path is None:
        print(f"  ⚠️  No SoundFont found; skipping audio render. "
              f"Install: apt install fluid-soundfont-gm")
        return
    
    import subprocess
    
    cmd = [
        "fluidsynth",
        "-ni",               # no interactive shell
        "-g", "2.0",         # gain
        "-r", "44100",       # sample rate
        sf_path,
        midi_path,
        "-F", wav_path,
        "-q",                # quiet
    ]
    
    print(f"  Rendering audio with FluidSynth...")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode == 0 and os.path.exists(wav_path):
            size_mb = os.path.getsize(wav_path) / (1024 * 1024)
            print(f"  WAV → {wav_path} ({size_mb:.1f} MB)")
        else:
            print(f"  ⚠️  FluidSynth failed: {result.stderr[:200]}")
            # Try alternative: sox
            _render_with_timidity_fallback(midi_path, wav_path)
    except FileNotFoundError:
        print(f"  ⚠️  FluidSynth not found. Try: apt install fluidsynth")
    except subprocess.TimeoutExpired:
        print(f"  ⚠️  FluidSynth timed out; piece may be too long.")


def _render_with_timidity_fallback(midi_path: str, wav_path: str) -> None:
    """Fallback: render with timidity if available."""
    import subprocess
    try:
        subprocess.run(
            ["timidity", midi_path, "-Ow", "-o", wav_path],
            capture_output=True, text=True, timeout=120,
        )
        if os.path.exists(wav_path):
            print(f"  WAV (timidity) → {wav_path}")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print(f"  ⚠️  No MIDI renderer available. Install fluidsynth or timidity.")


# ══════════════════════════════════════════════════════════════════════
# Batch Rendering
# ══════════════════════════════════════════════════════════════════════

def render_all_civilizations(output_dir: str | None = None) -> List[Dict[str, str]]:
    """Generate music for all 12 civilizations."""
    results = []
    civs = list(CIVILIZATIONS.keys())
    
    print(f"\n{'='*60}")
    print(f"Schopenhauerian Music Engine — Batch Render ({len(civs)} civilizations)")
    print(f"{'='*60}\n")
    
    for i, civ in enumerate(civs):
        print(f"[{i+1}/{len(civs)}] {civ}")
        try:
            result = render_civilization_midi(
                civ_name=civ,
                output_dir=output_dir,
                render_audio=False,  # Audio only for selected civs (too slow)
            )
            results.append(result)
        except Exception as e:
            print(f"  ❌ Failed: {e}")
    
    print(f"\n{'='*60}")
    print(f"Generated {len(results)}/{len(civs)} scores")
    print(f"{'='*60}")
    
    return results


# ══════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Schopenhauerian Music Engine — Turn formalized history into music"
    )
    parser.add_argument(
        "--civ", default="China_YellowRiver",
        help=f"Civilization name. Available: {', '.join(CIVILIZATIONS)}"
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Generate for all 12 civilizations"
    )
    parser.add_argument(
        "--output", "-o", default=None,
        help="Output directory (default: results/music/)"
    )
    parser.add_argument(
        "--no-audio", action="store_true",
        help="Skip audio rendering (MIDI only)"
    )
    parser.add_argument(
        "--tempo", type=int, default=DEFAULT_TEMPO,
        help=f"Tempo in BPM (default: {DEFAULT_TEMPO})"
    )
    
    args = parser.parse_args()
    
    if args.all:
        render_all_civilizations(args.output)
    else:
        result = render_civilization_midi(
            civ_name=args.civ,
            output_dir=args.output,
            render_audio=not args.no_audio,
        )
        print(f"\nDone! Outputs:")
        for k, v in result.items():
            print(f"  {k}: {v}")
