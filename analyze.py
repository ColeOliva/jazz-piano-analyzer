#!/usr/bin/env python3
"""
Jazz Piano Chord Analyzer - Refined for low-register chord voicings.
Ignores high-register melody, focuses chroma on chord frequencies.

v2.0 - Added onset-based melody filtering, improved confidence scoring,
       chord transition smoothing, and comprehensive edge case handling.
"""

import numpy as np
import librosa
import argparse
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any

from chord_templates import CHORD_TEMPLATES, NOTE_NAMES


# === Constants ===
MIN_SEGMENT_DURATION = 0.3  # Minimum segment length in seconds
MIN_AUDIO_DURATION = 0.5    # Minimum audio file duration
BASS_FMIN = 40              # Bass detection minimum frequency
BASS_FMAX = 150             # Bass detection maximum frequency
CHORD_FMIN = 65.41          # C2 - chord register minimum
CHORD_FMAX = 523.25         # C5 - chord register maximum
MELODY_FMIN = 261.63        # C4 - melody can start here
MELODY_FMAX = 1046.5        # C6 - melody maximum


class AudioAnalysisError(Exception):
    """Custom exception for audio analysis errors."""
    pass


def validate_audio(y: np.ndarray, sr: int) -> None:
    """Validate audio data before processing.
    
    Raises:
        AudioAnalysisError: If audio is invalid.
    """
    if y is None or len(y) == 0:
        raise AudioAnalysisError("Empty audio data")
    
    duration = len(y) / sr
    if duration < MIN_AUDIO_DURATION:
        raise AudioAnalysisError(f"Audio too short ({duration:.2f}s < {MIN_AUDIO_DURATION}s)")
    
    if np.all(np.abs(y) < 1e-6):
        raise AudioAnalysisError("Audio is silent")
    
    if np.any(np.isnan(y)) or np.any(np.isinf(y)):
        raise AudioAnalysisError("Audio contains invalid values (NaN/Inf)")


def safe_normalize(arr: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Safely normalize an array, handling edge cases."""
    if arr is None or len(arr) == 0:
        return np.zeros(12) if len(arr) == 0 else arr
    
    max_val = np.max(np.abs(arr))
    if max_val < eps:
        return np.zeros_like(arr)
    
    return arr / (max_val + eps)


def extract_bass_note_hps(y: np.ndarray, sr: int, 
                          fmin: float = BASS_FMIN, 
                          fmax: float = BASS_FMAX) -> Tuple[Optional[int], float]:
    """Extract bass note using Harmonic Product Spectrum.
    
    Args:
        y: Audio signal
        sr: Sample rate
        fmin: Minimum bass frequency
        fmax: Maximum bass frequency
        
    Returns:
        Tuple of (pitch_class, confidence) or (None, 0.0) on failure
    """
    if y is None or len(y) < 2048:
        return None, 0.0
    
    try:
        n_fft = 8192
        S = np.abs(librosa.stft(y, n_fft=n_fft))
        spectrum = S.mean(axis=1)
        
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        
        bass_mask = (freqs >= fmin) & (freqs <= fmax)
        bass_freqs = freqs[bass_mask]
        bass_spectrum = spectrum[bass_mask]
        
        if len(bass_spectrum) == 0 or bass_spectrum.max() < 0.001:
            return None, 0.0
        
        # Harmonic Product Spectrum
        hps = bass_spectrum.copy()
        for harmonic in [2, 3]:
            downsampled = bass_spectrum[::harmonic]
            min_len = min(len(hps), len(downsampled))
            hps[:min_len] *= downsampled[:min_len]
        
        # Only search in the fundamental range (lower third)
        search_len = max(1, len(hps) // 3)
        peak_idx = np.argmax(hps[:search_len])
        
        if peak_idx >= len(bass_freqs):
            return None, 0.0
            
        peak_freq = bass_freqs[peak_idx]
        
        if peak_freq < 20 or peak_freq > fmax:
            return None, 0.0
        
        midi = librosa.hz_to_midi(peak_freq)
        pc = int(round(midi)) % 12
        
        # Confidence based on peak prominence
        hps_mean = hps.mean() if hps.mean() > 0 else 1e-10
        confidence = hps[peak_idx] / hps_mean
        confidence = np.clip(confidence / 5.0, 0.0, 1.0)
        
        return pc, confidence
        
    except Exception:
        return None, 0.0


def detect_melody_onsets_in_segment(y: np.ndarray, sr: int,
                                     fmin: float = MELODY_FMIN,
                                     fmax: float = MELODY_FMAX) -> np.ndarray:
    """Detect melody note onsets within a segment.
    
    Used to identify and filter melody notes from chord analysis.
    
    Returns:
        Array of pitch classes that appear to be melody notes.
    """
    if y is None or len(y) < sr * 0.1:
        return np.array([])
    
    try:
        # Compute onset strength focused on melody register
        onset_env = librosa.onset.onset_strength(
            y=y, sr=sr, fmin=fmin, fmax=fmax, aggregate=np.median
        )
        
        # Detect onsets
        onsets = librosa.onset.onset_detect(
            onset_envelope=onset_env, sr=sr, units='samples',
            backtrack=True, delta=0.05, wait=2
        )
        
        if len(onsets) == 0:
            return np.array([])
        
        # For each onset, estimate pitch
        melody_pcs = []
        n_bins = int(np.log2(fmax / fmin) * 12)
        
        for onset_sample in onsets:
            window = int(sr * 0.05)  # 50ms window
            start = max(0, onset_sample - window // 2)
            end = min(len(y), onset_sample + window // 2)
            
            if end - start < 256:
                continue
                
            segment = y[start:end]
            
            try:
                C = np.abs(librosa.cqt(segment, sr=sr, fmin=fmin,
                                        n_bins=n_bins, bins_per_octave=12))
                if C.size > 0:
                    pitch_profile = C.mean(axis=1)
                    if pitch_profile.max() > 0.01:
                        peak_bin = np.argmax(pitch_profile)
                        pc = peak_bin % 12
                        melody_pcs.append(pc)
            except Exception:
                continue
        
        return np.array(list(set(melody_pcs)))
        
    except Exception:
        return np.array([])


def get_chord_register_chroma(y: np.ndarray, sr: int,
                               fmin: float = CHORD_FMIN,
                               fmax: float = CHORD_FMAX,
                               melody_pcs: Optional[np.ndarray] = None) -> np.ndarray:
    """Extract chroma ONLY from frequencies in chord register.
    
    Args:
        y: Audio signal
        sr: Sample rate
        fmin: Minimum frequency (default C2)
        fmax: Maximum frequency (default C5)
        melody_pcs: Pitch classes to attenuate (melody filtering)
        
    Returns:
        12-dimensional chroma array
    """
    if y is None or len(y) < 512:
        return np.zeros((12, 1))
    
    try:
        n_octaves = np.log2(fmax / fmin)
        n_bins = int(n_octaves * 12)
        
        if n_bins < 12:
            n_bins = 12
        
        C = np.abs(librosa.cqt(y, sr=sr, fmin=fmin, n_bins=n_bins, bins_per_octave=12))
        
        if C.size == 0:
            return np.zeros((12, 1))
        
        # Aggregate into chroma
        chroma = np.zeros((12, C.shape[1]))
        for i in range(C.shape[0]):
            pc = i % 12
            chroma[pc] += C[i]
        
        # Apply melody attenuation if melody notes detected
        if melody_pcs is not None and len(melody_pcs) > 0:
            for pc in melody_pcs:
                # Attenuate but don't zero out (melody notes can also be chord tones)
                chroma[pc] *= 0.5
        
        return chroma
        
    except Exception:
        return np.zeros((12, 1))


def get_stable_chroma(chroma: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Weight chroma by temporal stability.
    
    Notes that are sustained throughout the segment are more likely chord tones.
    """
    if chroma.shape[1] < 2:
        return chroma.mean(axis=1), np.ones(12)
    
    variance = np.var(chroma, axis=1)
    mean_energy = chroma.mean(axis=1)
    
    # Coefficient of variation (handle division by zero)
    cv = np.divide(variance, mean_energy, 
                   out=np.zeros_like(variance), 
                   where=mean_energy > 1e-10)
    
    stability = 1.0 / (1.0 + cv)
    weighted_chroma = mean_energy * stability
    
    return weighted_chroma, stability


def extract_top_peaks(chroma: np.ndarray, n_peaks: int = 5, 
                      min_ratio: float = 0.25) -> Tuple[np.ndarray, List[int]]:
    """Extract only top N peaks from chroma.
    
    Args:
        chroma: 12-dimensional chroma vector
        n_peaks: Maximum number of peaks to extract
        min_ratio: Minimum ratio to maximum to be considered a peak
        
    Returns:
        Tuple of (sparse chroma, list of peak pitch classes)
    """
    if chroma is None or len(chroma) != 12:
        return np.zeros(12), []
    
    max_val = chroma.max()
    if max_val < 0.001:
        return np.zeros(12), []
    
    normalized = chroma / (max_val + 1e-10)
    threshold = min_ratio
    
    peaks = [(i, normalized[i]) for i in range(12) if normalized[i] >= threshold]
    peaks.sort(key=lambda x: -x[1])
    peaks = peaks[:n_peaks]
    
    sparse = np.zeros(12)
    for pc, val in peaks:
        sparse[pc] = val
    
    return sparse, [p[0] for p in peaks]


def get_chord_root(chord_name: str) -> Tuple[int, str]:
    """Extract root pitch class from chord name like 'Bbmaj7' -> (10, 'Bb')"""
    if not chord_name or chord_name in ["?", "N/C", ""]:
        return 0, "?"
    
    if len(chord_name) >= 2 and chord_name[1] in ['#', 'b']:
        root_str = chord_name[:2]
    else:
        root_str = chord_name[0]
    
    note_map = {
        'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3,
        'E': 4, 'F': 5, 'F#': 6, 'Gb': 6, 'G': 7, 'G#': 8,
        'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10, 'B': 11
    }
    
    return note_map.get(root_str, 0), root_str


def match_chord_direct(chroma: np.ndarray, bass_pc: Optional[int],
                       bass_confidence: float = 0.5,
                       prev_chord: Optional[str] = None) -> Tuple[str, float, List, int, str]:
    """
    Match chroma directly against pre-built chord templates.
    
    Args:
        chroma: 12-dimensional chroma vector
        bass_pc: Detected bass pitch class (0-11) or None
        bass_confidence: Confidence in bass detection
        prev_chord: Previous chord (for transition smoothing)
        
    Returns:
        Tuple of (chord_name, confidence, alternatives, root_pc, root_str)
    """
    if chroma is None or np.all(chroma < 0.001):
        return "N/C", 0.0, [], 0, "?"
    
    best_score = 0
    best_chord = "N/C"
    all_scores = []
    
    chroma_norm = np.linalg.norm(chroma)
    if chroma_norm < 1e-10:
        return "N/C", 0.0, [], 0, "?"
    
    for chord_name, template in CHORD_TEMPLATES.items():
        template_norm = np.linalg.norm(template)
        if template_norm < 1e-10:
            continue
            
        # Cosine similarity
        score = np.dot(chroma, template) / (chroma_norm * template_norm + 1e-10)
        
        # Bass bonus: if detected bass matches chord root
        root_pc, root_str = get_chord_root(chord_name)
        if bass_pc is not None and bass_pc == root_pc:
            score *= (1.0 + 0.3 * bass_confidence)
        
        # Transition smoothing: slight bonus for same chord family as previous
        if prev_chord and prev_chord != "N/C":
            prev_family = get_chord_family(prev_chord)
            curr_family = get_chord_family(chord_name)
            if prev_family == curr_family:
                score *= 1.05
        
        all_scores.append((chord_name, score, root_pc, root_str))
        
        if score > best_score:
            best_score = score
            best_chord = chord_name
    
    all_scores.sort(key=lambda x: -x[1])
    
    # Get alternatives (within 10% of best)
    alternatives = [(n, s) for n, s, _, _ in all_scores[1:5] if s >= best_score * 0.90]
    
    # Get best root info
    best_root_pc, best_root_str = get_chord_root(best_chord)
    
    # Adjust confidence to be more realistic
    adjusted_confidence = np.clip(best_score * 0.85, 0.0, 0.98)
    
    return best_chord, adjusted_confidence, alternatives, best_root_pc, best_root_str


def get_chord_family(chord_name: str) -> str:
    """Determine chord family from name."""
    if not chord_name or chord_name in ["?", "N/C"]:
        return "unknown"
    
    name_lower = chord_name.lower()
    
    if 'dim' in name_lower:
        return "dim"
    elif 'sus' in name_lower:
        return "sus"
    elif 'aug' in name_lower:
        return "aug"
    elif 'min' in name_lower or 'm7' in chord_name or 'm9' in chord_name:
        if 'maj' not in name_lower:
            return "min"
    
    if 'maj7' in name_lower or 'maj9' in name_lower or 'maj11' in name_lower:
        return "maj7"
    elif '7' in name_lower or '9' in name_lower or '11' in name_lower or '13' in name_lower:
        return "dom"
    
    return "maj"


def detect_chord_boundaries(y: np.ndarray, sr: int,
                            min_segment: float = 1.5) -> np.ndarray:
    """Detect chord change boundaries.
    
    Args:
        y: Audio signal
        sr: Sample rate
        min_segment: Minimum segment duration in seconds
        
    Returns:
        Array of boundary times in seconds
    """
    if y is None or len(y) < sr:
        duration = len(y) / sr if y is not None else 0
        return np.array([0.0, max(duration, 0.1)])
    
    try:
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        onsets = librosa.onset.onset_detect(
            onset_envelope=onset_env, sr=sr,
            units='time', backtrack=True, delta=0.1
        )
        
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units='time')
        
        duration = len(y) / sr
        boundaries = [0.0]
        
        last_boundary = 0.0
        for onset in onsets:
            if onset - last_boundary >= min_segment:
                if len(beats) > 0:
                    nearest_beat_idx = np.argmin(np.abs(beats - onset))
                    nearest_beat = beats[nearest_beat_idx]
                    if abs(nearest_beat - onset) < 0.3:
                        onset = nearest_beat
                
                if onset - last_boundary >= min_segment and onset < duration - 0.5:
                    boundaries.append(onset)
                    last_boundary = onset
        
        boundaries.append(duration)
        
        return np.array(boundaries)
        
    except Exception:
        duration = len(y) / sr
        return np.array([0.0, duration])


def analyze_segment(y: np.ndarray, sr: int, start_time: float, end_time: float,
                    prev_chord: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Analyze a single segment for chord content."""
    start_sample = int(start_time * sr)
    end_sample = int(end_time * sr)
    
    start_sample = max(0, start_sample)
    end_sample = min(len(y), end_sample)
    
    segment = y[start_sample:end_sample]
    
    if len(segment) < sr * MIN_SEGMENT_DURATION:
        return None
    
    if np.max(np.abs(segment)) < 1e-5:
        return {
            'chord': 'N/C',
            'root': '?',
            'confidence': 0.0,
            'alternatives': [],
            'bass_pc': None,
            'bass_name': '?',
            'bass_confidence': 0.0,
            'family': 'unknown',
            'peak_notes': [],
            'chroma': np.zeros(12)
        }
    
    melody_pcs = detect_melody_onsets_in_segment(segment, sr)
    bass_pc, bass_conf = extract_bass_note_hps(segment, sr, fmin=BASS_FMIN, fmax=BASS_FMAX)
    chroma = get_chord_register_chroma(segment, sr, fmax=CHORD_FMAX, melody_pcs=melody_pcs)
    weighted_chroma, stability = get_stable_chroma(chroma)
    sparse_chroma, peak_pcs = extract_top_peaks(weighted_chroma, n_peaks=5, min_ratio=0.25)
    
    chord, confidence, alternatives, root_pc, root_str = match_chord_direct(
        sparse_chroma, bass_pc, bass_conf, prev_chord
    )
    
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
        'chroma': sparse_chroma,
        'melody_filtered': len(melody_pcs) > 0
    }


def format_time(seconds: float) -> str:
    """Format time as MM:SS.ss"""
    if seconds < 0:
        seconds = 0
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}:{secs:05.2f}"


def analyze_audio(audio_path: str, output_dir: Optional[str] = None,
                  min_confidence: float = 0.25,
                  min_segment: float = 1.5) -> List[Dict[str, Any]]:
    """Main analysis pipeline."""
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    
    if not audio_path.is_file():
        raise AudioAnalysisError(f"Not a file: {audio_path}")
    
    print(f"Loading: {audio_path}")
    
    try:
        y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    except Exception as e:
        raise AudioAnalysisError(f"Failed to load audio: {e}")
    
    validate_audio(y, sr)
    
    duration = len(y) / sr
    print(f"Duration: {duration:.2f}s, Sample rate: {sr}")
    
    print("Detecting chord boundaries...")
    boundaries = detect_chord_boundaries(y, sr, min_segment=min_segment)
    print(f"Found {len(boundaries)-1} segments")
    
    print("Analyzing segments (chord register C2-C5, melody filtered)...")
    results = []
    prev_chord = None
    
    for i in range(len(boundaries) - 1):
        start = boundaries[i]
        end = boundaries[i + 1]
        
        result = analyze_segment(y, sr, start, end, prev_chord)
        
        if result:
            result['start'] = start
            result['end'] = end
            results.append(result)
            
            prev_chord = result['chord']
            
            conf_pct = result['confidence'] * 100
            slash = f"/{result['bass_name']}" if result['bass_name'] != result['root'] else ""
            melody_flag = " [M]" if result.get('melody_filtered') else ""
            print(f"  [{format_time(start)} - {format_time(end)}] "
                  f"{result['chord']:12s}{slash:4s} ({conf_pct:.0f}%) [{result['family']}]{melody_flag}")
    
    if not results:
        print("Warning: No chords detected in audio")
    
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        simple_path = output_dir / "sample_chords.txt"
        with open(simple_path, 'w') as f:
            f.write("# Jazz Piano Chord Analysis\n")
            f.write("# Register: C2-C5 (melody filtered)\n")
            f.write(f"# Source: {audio_path.name}\n\n")
            
            if not results:
                f.write("No chords detected.\n")
            else:
                for r in results:
                    conf_pct = r['confidence'] * 100
                    slash = f"/{r['bass_name']}" if r['bass_name'] != r['root'] else ""
                    f.write(f"[{format_time(r['start'])} - {format_time(r['end'])}] "
                           f"{r['chord']}{slash} ({conf_pct:.0f}%)\n")
        print(f"\nSaved: {simple_path}")
        
        detail_path = output_dir / "sample_detailed.txt"
        with open(detail_path, 'w') as f:
            f.write("# Jazz Piano Analysis - Detailed\n")
            f.write("# Chord register: C2-C5 (~65-523 Hz)\n")
            f.write(f"# Source: {audio_path.name}\n")
            f.write("# =====================================\n\n")
            
            if not results:
                f.write("No chords detected.\n")
            else:
                for r in results:
                    slash = f"/{r['bass_name']}" if r['bass_name'] != r['root'] else ""
                    f.write(f"## [{format_time(r['start'])} - {format_time(r['end'])}]\n")
                    f.write(f"   Chord: {r['chord']}{slash} ({r['confidence']*100:.0f}%)\n")
                    f.write(f"   Root: {r['root']} | Family: {r['family']}\n")
                    f.write(f"   Bass: {r['bass_name']} (conf: {r['bass_confidence']*100:.0f}%)\n")
                    
                    if r.get('melody_filtered'):
                        f.write(f"   Melody notes filtered: Yes\n")
                    
                    if r['alternatives']:
                        alts = ", ".join([f"{n}({s*100:.0f}%)" for n, s in r['alternatives'][:3]])
                        f.write(f"   Alternatives: {alts}\n")
                    
                    f.write(f"   Notes detected: {', '.join(r['peak_notes'])}\n\n")
        
        print(f"Saved: {detail_path}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze jazz piano chords")
    parser.add_argument("audio", help="Path to audio file")
    parser.add_argument("-o", "--output", default="output",
                       help="Output directory (default: output)")
    parser.add_argument("--min-confidence", type=float, default=0.25,
                       help="Minimum confidence threshold (default: 0.25)")
    parser.add_argument("--min-segment", type=float, default=1.5,
                       help="Minimum segment duration in seconds (default: 1.5)")
    
    args = parser.parse_args()
    
    try:
        analyze_audio(args.audio, args.output, args.min_confidence, args.min_segment)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        exit(1)
    except AudioAnalysisError as e:
        print(f"Analysis error: {e}")
        exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}")
        exit(1)
