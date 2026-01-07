#!/usr/bin/env python3
"""
Jazz Piano Chord Analyzer - Refined for low-register chord voicings.
Ignores high-register melody, focuses chroma on chord frequencies.
"""

import numpy as np
import librosa
import argparse
from pathlib import Path

from chord_templates import CHORD_TEMPLATES, NOTE_NAMES


def extract_bass_note_hps(y, sr, fmin=40, fmax=200):
    """Extract bass note using Harmonic Product Spectrum."""
    n_fft = 8192
    S = np.abs(librosa.stft(y, n_fft=n_fft))
    spectrum = S.mean(axis=1)
    
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    
    bass_mask = (freqs >= fmin) & (freqs <= fmax)
    bass_freqs = freqs[bass_mask]
    bass_spectrum = spectrum[bass_mask]
    
    if len(bass_spectrum) == 0 or bass_spectrum.max() < 0.001:
        return None, 0.0
    
    hps = bass_spectrum.copy()
    for harmonic in [2, 3]:
        downsampled = bass_spectrum[::harmonic]
        hps[:len(downsampled)] *= downsampled
    
    peak_idx = np.argmax(hps[:len(hps)//3])
    peak_freq = bass_freqs[peak_idx]
    
    if peak_freq < 20:
        return None, 0.0
    
    midi = librosa.hz_to_midi(peak_freq)
    pc = int(round(midi)) % 12
    
    confidence = hps[peak_idx] / (hps.mean() + 1e-10)
    confidence = min(confidence / 5.0, 1.0)
    
    return pc, confidence


def get_chord_register_chroma(y, sr, fmax=523.25):
    """Extract chroma ONLY from frequencies below fmax (C5)."""
    fmin = 65.41  # C2
    n_octaves = np.log2(fmax / fmin)
    n_bins = int(n_octaves * 12)
    
    C = np.abs(librosa.cqt(y, sr=sr, fmin=fmin, n_bins=n_bins, bins_per_octave=12))
    
    chroma = np.zeros((12, C.shape[1]))
    for i in range(C.shape[0]):
        pc = i % 12
        chroma[pc] += C[i]
    
    return chroma


def get_stable_chroma(chroma):
    """Weight chroma by temporal stability."""
    variance = np.var(chroma, axis=1)
    mean_energy = chroma.mean(axis=1)
    cv = variance / (mean_energy + 1e-10)
    stability = 1.0 / (1.0 + cv)
    weighted_chroma = chroma.mean(axis=1) * stability
    return weighted_chroma, stability


def extract_top_peaks(chroma, n_peaks=5, min_ratio=0.25):
    """Extract only top N peaks from chroma."""
    if chroma.max() < 0.001:
        return chroma, []
    
    normalized = chroma / (chroma.max() + 1e-10)
    threshold = normalized.max() * min_ratio
    peaks = [(i, normalized[i]) for i in range(12) if normalized[i] >= threshold]
    peaks.sort(key=lambda x: -x[1])
    peaks = peaks[:n_peaks]
    
    sparse = np.zeros(12)
    for pc, val in peaks:
        sparse[pc] = val
    
    return sparse, [p[0] for p in peaks]


def get_chord_root(chord_name):
    """Extract root pitch class from chord name like 'Bbmaj7' -> 10"""
    if len(chord_name) >= 2 and chord_name[1] in ['#', 'b']:
        root_str = chord_name[:2]
    else:
        root_str = chord_name[0]
    
    # Map to pitch class
    note_map = {'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3,
                'E': 4, 'F': 5, 'F#': 6, 'Gb': 6, 'G': 7, 'G#': 8,
                'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10, 'B': 11}
    return note_map.get(root_str, 0), root_str


def match_chord_direct(chroma, bass_pc, bass_confidence=0.5):
    """
    Match chroma directly against pre-built chord templates.
    Templates already have root in name and are pre-rotated.
    """
    best_score = 0
    best_chord = "N/C"
    all_scores = []
    
    for chord_name, template in CHORD_TEMPLATES.items():
        # Direct correlation - no rotation needed
        score = np.dot(chroma, template) / (np.linalg.norm(chroma) * np.linalg.norm(template) + 1e-10)
        
        # Bass bonus: if detected bass matches chord root
        root_pc, root_str = get_chord_root(chord_name)
        if bass_pc is not None and bass_pc == root_pc:
            score *= (1.0 + 0.3 * bass_confidence)
        
        all_scores.append((chord_name, score, root_pc, root_str))
        
        if score > best_score:
            best_score = score
            best_chord = chord_name
    
    all_scores.sort(key=lambda x: -x[1])
    
    # Get alternatives (within 10% of best)
    alternatives = [(n, s) for n, s, _, _ in all_scores[1:5] if s >= best_score * 0.90]
    
    # Get best root info
    best_root_pc, best_root_str = get_chord_root(best_chord)
    
    return best_chord, best_score, alternatives, best_root_pc, best_root_str


def get_chord_family(chord_name):
    """Determine chord family from name."""
    name_lower = chord_name.lower()
    if 'dim' in name_lower:
        return "dim"
    elif 'sus' in name_lower:
        return "sus"
    elif 'min' in name_lower or (len(chord_name) > 2 and chord_name[1] not in '#b' and 'm' in chord_name[2:]):
        return "min"
    elif '7' in name_lower or '9' in name_lower or '11' in name_lower or '13' in name_lower:
        if 'maj7' in name_lower or 'maj9' in name_lower:
            return "maj7"
        return "dom"
    else:
        return "maj"


def detect_chord_boundaries(y, sr):
    """Detect chord change boundaries."""
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onsets = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, 
        units='time', backtrack=True, delta=0.1
    )
    
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units='time')
    duration = len(y) / sr
    boundaries = [0.0]
    min_segment = 1.5
    
    last_boundary = 0.0
    for onset in onsets:
        if onset - last_boundary >= min_segment:
            if len(beats) > 0:
                nearest_beat = beats[np.argmin(np.abs(beats - onset))]
                if abs(nearest_beat - onset) < 0.3:
                    onset = nearest_beat
            if onset - last_boundary >= min_segment:
                boundaries.append(onset)
                last_boundary = onset
    
    boundaries.append(duration)
    return np.array(boundaries)


def analyze_segment(y, sr, start_time, end_time):
    """Analyze a single segment for chord content."""
    start_sample = int(start_time * sr)
    end_sample = int(end_time * sr)
    segment = y[start_sample:end_sample]
    
    if len(segment) < sr * 0.5:
        return None
    
    # Extract bass
    bass_pc, bass_conf = extract_bass_note_hps(segment, sr, fmin=40, fmax=150)
    
    # Extract chord-register chroma (C2-C5)
    chroma = get_chord_register_chroma(segment, sr, fmax=523.25)
    weighted_chroma, stability = get_stable_chroma(chroma)
    sparse_chroma, peak_pcs = extract_top_peaks(weighted_chroma, n_peaks=5, min_ratio=0.25)
    
    # Match chord directly
    chord, confidence, alternatives, root_pc, root_str = match_chord_direct(sparse_chroma, bass_pc, bass_conf)
    
    family = get_chord_family(chord)
    
    return {
        'chord': chord,
        'root': root_str,
        'confidence': confidence,
        'alternatives': alternatives,
        'bass_pc': bass_pc,
        'bass_name': NOTE_NAMES[bass_pc] if bass_pc is not None else '?',
        'bass_confidence': bass_conf,
        'family': family,
        'peak_notes': [NOTE_NAMES[pc] for pc in peak_pcs],
        'chroma': sparse_chroma
    }


def format_time(seconds):
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}:{secs:05.2f}"


def analyze_audio(audio_path, output_dir=None, min_confidence=0.25):
    """Main analysis pipeline."""
    print(f"Loading: {audio_path}")
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    duration = len(y) / sr
    print(f"Duration: {duration:.2f}s, Sample rate: {sr}")
    
    print("Detecting chord boundaries...")
    boundaries = detect_chord_boundaries(y, sr)
    print(f"Found {len(boundaries)-1} segments")
    
    print("Analyzing segments (chord register C2-C5)...")
    results = []
    
    for i in range(len(boundaries) - 1):
        start = boundaries[i]
        end = boundaries[i + 1]
        
        result = analyze_segment(y, sr, start, end)
        if result:
            result['start'] = start
            result['end'] = end
            results.append(result)
            
            conf_pct = result['confidence'] * 100
            slash = f"/{result['bass_name']}" if result['bass_name'] != result['root'] else ""
            print(f"  [{format_time(start)} - {format_time(end)}] "
                  f"{result['chord']:12s}{slash:4s} ({conf_pct:.0f}%) [{result['family']}]")
    
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Simple output
        simple_path = output_dir / "sample_chords.txt"
        with open(simple_path, 'w') as f:
            f.write("# Jazz Piano Chord Analysis\n")
            f.write("# Register: C2-C5 (melody filtered)\n\n")
            for r in results:
                conf_pct = r['confidence'] * 100
                slash = f"/{r['bass_name']}" if r['bass_name'] != r['root'] else ""
                f.write(f"[{format_time(r['start'])} - {format_time(r['end'])}] "
                       f"{r['chord']}{slash} ({conf_pct:.0f}%)\n")
        print(f"\nSaved: {simple_path}")
        
        # Detailed output
        detail_path = output_dir / "sample_detailed.txt"
        with open(detail_path, 'w') as f:
            f.write("# Jazz Piano Analysis - Detailed\n")
            f.write("# Chord register: C2-C5 (~65-523 Hz)\n")
            f.write("# =====================================\n\n")
            
            for r in results:
                slash = f"/{r['bass_name']}" if r['bass_name'] != r['root'] else ""
                f.write(f"## [{format_time(r['start'])} - {format_time(r['end'])}]\n")
                f.write(f"   Chord: {r['chord']}{slash} ({r['confidence']*100:.0f}%)\n")
                f.write(f"   Root: {r['root']} | Family: {r['family']}\n")
                f.write(f"   Bass: {r['bass_name']} (conf: {r['bass_confidence']*100:.0f}%)\n")
                
                if r['alternatives']:
                    alts = ", ".join([f"{n}({s*100:.0f}%)" for n, s in r['alternatives'][:3]])
                    f.write(f"   Alternatives: {alts}\n")
                
                f.write(f"   Notes detected: {', '.join(r['peak_notes'])}\n\n")
        
        print(f"Saved: {detail_path}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze jazz piano chords")
    parser.add_argument("audio", help="Path to audio file")
    parser.add_argument("-o", "--output", default="output")
    parser.add_argument("--min-confidence", type=float, default=0.25)
    
    args = parser.parse_args()
    analyze_audio(args.audio, args.output, args.min_confidence)
