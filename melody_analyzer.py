#!/usr/bin/env python3
"""
Jazz Piano Melody Analyzer - Extracts melody from upper register.
Default range: C3-C6 (~131-1047Hz).

v2.0 - Added hybrid CQT/pYIN pitch tracking, octave error correction,
       improved phrase detection, and comprehensive edge case handling.
"""

import numpy as np
import librosa
import argparse
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any


NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# Constants
MIN_AUDIO_DURATION = 0.5
MIN_SEGMENT_SAMPLES = 256
DEFAULT_FMIN = 130.81  # C3
DEFAULT_FMAX = 1046.5  # C6


class MelodyAnalysisError(Exception):
    """Custom exception for melody analysis errors."""
    pass


def validate_audio(y: np.ndarray, sr: int) -> None:
    """Validate audio data before processing."""
    if y is None or len(y) == 0:
        raise MelodyAnalysisError("Empty audio data")
    
    duration = len(y) / sr
    if duration < MIN_AUDIO_DURATION:
        raise MelodyAnalysisError(f"Audio too short ({duration:.2f}s < {MIN_AUDIO_DURATION}s)")
    
    if np.all(np.abs(y) < 1e-6):
        raise MelodyAnalysisError("Audio is silent")
    
    if np.any(np.isnan(y)) or np.any(np.isinf(y)):
        raise MelodyAnalysisError("Audio contains invalid values (NaN/Inf)")


def midi_to_note_name(midi_num: Optional[float]) -> str:
    """Convert MIDI number to note name with octave."""
    if midi_num is None or np.isnan(midi_num):
        return "?"
    midi_int = int(round(midi_num))
    note = NOTE_NAMES[midi_int % 12]
    octave = (midi_int // 12) - 1
    return f"{note}{octave}"


def midi_to_hz(midi_num: float) -> float:
    """Convert MIDI number to frequency in Hz."""
    return 440.0 * (2.0 ** ((midi_num - 69) / 12.0))


def hz_to_midi(freq: float) -> float:
    """Convert frequency in Hz to MIDI number."""
    if freq <= 0:
        return 0
    return 69 + 12 * np.log2(freq / 440.0)


def detect_melody_onsets(y: np.ndarray, sr: int, 
                         fmin: float = DEFAULT_FMIN, 
                         fmax: float = DEFAULT_FMAX, 
                         sensitivity: str = 'normal') -> Tuple[np.ndarray, np.ndarray]:
    """Detect note onsets in melody register.
    
    Args:
        y: Audio signal
        sr: Sample rate
        fmin: Minimum frequency
        fmax: Maximum frequency
        sensitivity: 'low', 'normal', or 'high'
        
    Returns:
        Tuple of (onset_times, onset_envelope)
    """
    if y is None or len(y) < sr * 0.1:
        return np.array([]), np.array([])
    
    try:
        onset_env = librosa.onset.onset_strength(
            y=y, sr=sr,
            fmin=fmin,
            fmax=fmax,
            aggregate=np.median
        )
        
        # Adjust parameters based on sensitivity
        sensitivity_params = {
            'high': {'delta': 0.03, 'wait': 1},
            'normal': {'delta': 0.05, 'wait': 2},
            'low': {'delta': 0.08, 'wait': 3}
        }
        params = sensitivity_params.get(sensitivity, sensitivity_params['normal'])
        
        onsets = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sr,
            units='time',
            backtrack=True,
            delta=params['delta'],
            wait=params['wait']
        )
        
        return onsets, onset_env
        
    except Exception:
        return np.array([]), np.array([])


def estimate_pitch_cqt(y: np.ndarray, sr: int, time: float,
                       window_sec: float = 0.06,
                       fmin: float = DEFAULT_FMIN,
                       fmax: float = DEFAULT_FMAX) -> Tuple[Optional[float], float]:
    """Estimate pitch using CQT peak detection.
    
    Args:
        y: Audio signal
        sr: Sample rate
        time: Time in seconds to analyze
        window_sec: Analysis window duration
        fmin: Minimum frequency
        fmax: Maximum frequency
        
    Returns:
        Tuple of (midi_number, confidence)
    """
    center_sample = int(time * sr)
    half_window = int(window_sec * sr / 2)
    start = max(0, center_sample - half_window)
    end = min(len(y), center_sample + half_window)
    
    segment = y[start:end]
    if len(segment) < MIN_SEGMENT_SAMPLES:
        return None, 0.0
    
    n_octaves = np.log2(fmax / fmin)
    n_bins = max(12, int(n_octaves * 12))
    
    try:
        C = np.abs(librosa.cqt(
            segment, sr=sr,
            fmin=fmin,
            n_bins=n_bins,
            bins_per_octave=12
        ))
    except Exception:
        return None, 0.0
    
    if C.size == 0:
        return None, 0.0
    
    pitch_profile = C.mean(axis=1)
    
    if pitch_profile.max() < 0.001:
        return None, 0.0
    
    peak_bin = np.argmax(pitch_profile)
    base_midi = librosa.hz_to_midi(fmin)
    midi_num = base_midi + peak_bin
    
    # Confidence based on peak prominence
    profile_mean = pitch_profile.mean()
    if profile_mean > 0:
        confidence = pitch_profile[peak_bin] / profile_mean
        confidence = np.clip(confidence / 3.0, 0.0, 1.0)
    else:
        confidence = 0.0
    
    return midi_num, confidence


def estimate_pitch_pyin(y: np.ndarray, sr: int, time: float,
                        window_sec: float = 0.15,
                        fmin: float = DEFAULT_FMIN,
                        fmax: float = DEFAULT_FMAX) -> Tuple[Optional[float], float]:
    """Estimate pitch using pYIN algorithm.
    
    More accurate but slower than CQT method.
    """
    center_sample = int(time * sr)
    half_window = int(window_sec * sr / 2)
    start = max(0, center_sample - half_window)
    end = min(len(y), center_sample + half_window)
    
    segment = y[start:end]
    if len(segment) < 1024:
        return None, 0.0
    
    try:
        f0, voiced_flag, voiced_prob = librosa.pyin(
            segment, fmin=fmin, fmax=fmax, sr=sr, frame_length=1024
        )
        
        valid_mask = ~np.isnan(f0) & (voiced_prob > 0.5)
        if not valid_mask.any():
            return None, 0.0
        
        weights = voiced_prob[valid_mask]
        freqs = f0[valid_mask]
        
        avg_freq = np.average(freqs, weights=weights)
        avg_conf = np.average(voiced_prob[valid_mask])
        
        midi_num = librosa.hz_to_midi(avg_freq)
        return midi_num, avg_conf
        
    except Exception:
        return None, 0.0


def estimate_pitch_hybrid(y: np.ndarray, sr: int, time: float,
                          fmin: float = DEFAULT_FMIN,
                          fmax: float = DEFAULT_FMAX,
                          prev_midi: Optional[float] = None) -> Tuple[Optional[float], float, str]:
    """Hybrid pitch estimation combining CQT and pYIN.
    
    Uses CQT for speed with pYIN verification for higher accuracy.
    Includes octave error correction based on context.
    
    Args:
        y: Audio signal
        sr: Sample rate
        time: Time in seconds
        fmin: Minimum frequency
        fmax: Maximum frequency
        prev_midi: Previous note's MIDI number (for octave correction)
        
    Returns:
        Tuple of (midi_number, confidence, method_used)
    """
    # First, try CQT (fast)
    cqt_midi, cqt_conf = estimate_pitch_cqt(y, sr, time, fmin=fmin, fmax=fmax)
    
    # If CQT confidence is low, use pYIN
    if cqt_midi is None or cqt_conf < 0.4:
        pyin_midi, pyin_conf = estimate_pitch_pyin(y, sr, time, fmin=fmin, fmax=fmax)
        
        if pyin_midi is not None and pyin_conf > cqt_conf:
            midi_num, confidence, method = pyin_midi, pyin_conf, 'pyin'
        else:
            midi_num, confidence, method = cqt_midi, cqt_conf, 'cqt'
    else:
        # High-confidence CQT result, but verify with pYIN if suspicious jump
        if prev_midi is not None and abs(cqt_midi - prev_midi) > 11:  # Possible octave error
            pyin_midi, pyin_conf = estimate_pitch_pyin(y, sr, time, fmin=fmin, fmax=fmax)
            
            if pyin_midi is not None:
                # Check which result is more consistent with previous note
                cqt_jump = abs(cqt_midi - prev_midi)
                pyin_jump = abs(pyin_midi - prev_midi)
                
                if pyin_jump < cqt_jump and pyin_conf > 0.5:
                    midi_num, confidence, method = pyin_midi, pyin_conf, 'pyin_corrected'
                else:
                    midi_num, confidence, method = cqt_midi, cqt_conf, 'cqt'
            else:
                midi_num, confidence, method = cqt_midi, cqt_conf, 'cqt'
        else:
            midi_num, confidence, method = cqt_midi, cqt_conf, 'cqt'
    
    # Octave error correction: common issue in piano transcription
    if midi_num is not None and prev_midi is not None:
        midi_num = correct_octave_error(midi_num, prev_midi, fmin, fmax)
    
    return midi_num, confidence, method


def correct_octave_error(midi_num: float, prev_midi: float,
                         fmin: float, fmax: float) -> float:
    """Correct potential octave errors based on melodic context.
    
    Jazz melodies typically move in steps and small intervals.
    Large jumps (>12 semitones) are often octave errors.
    """
    if prev_midi is None:
        return midi_num
    
    interval = midi_num - prev_midi
    
    # If jump is more than an octave, check if octave-shifted version is closer
    if abs(interval) > 12:
        # Try shifting up or down an octave
        candidates = [
            midi_num,
            midi_num - 12,
            midi_num + 12
        ]
        
        # Filter to valid range
        min_midi = hz_to_midi(fmin)
        max_midi = hz_to_midi(fmax)
        valid_candidates = [m for m in candidates if min_midi <= m <= max_midi]
        
        if valid_candidates:
            # Choose the one closest to previous note
            best = min(valid_candidates, key=lambda x: abs(x - prev_midi))
            return best
    
    return midi_num


def filter_duplicate_onsets(notes: List[Dict], min_gap: float = 0.08) -> List[Dict]:
    """Filter out duplicate/too-close onsets.
    
    Sometimes onset detection picks up the same note multiple times.
    """
    if len(notes) <= 1:
        return notes
    
    filtered = [notes[0]]
    
    for note in notes[1:]:
        prev = filtered[-1]
        gap = note['time'] - prev['time']
        
        # If very close and same pitch class, likely duplicate
        if gap < min_gap:
            prev_pc = int(round(prev['midi'])) % 12 if prev['midi'] else -1
            curr_pc = int(round(note['midi'])) % 12 if note['midi'] else -2
            
            if prev_pc == curr_pc:
                # Keep the one with higher confidence
                if note['confidence'] > prev['confidence']:
                    filtered[-1] = note
                continue
        
        filtered.append(note)
    
    return filtered


def group_notes_into_phrases(notes: List[Dict], max_gap: float = 0.5,
                             min_phrase_notes: int = 2) -> List[List[Dict]]:
    """Group consecutive notes into phrases.
    
    Args:
        notes: List of note dictionaries
        max_gap: Maximum time gap within a phrase
        min_phrase_notes: Minimum notes for a valid phrase
        
    Returns:
        List of phrases (each phrase is a list of notes)
    """
    if not notes:
        return []
    
    phrases = []
    current_phrase = [notes[0]]
    
    for i in range(1, len(notes)):
        gap = notes[i]['time'] - notes[i-1]['time']
        if gap > max_gap:
            if len(current_phrase) >= min_phrase_notes:
                phrases.append(current_phrase)
            current_phrase = []
        current_phrase.append(notes[i])
    
    if len(current_phrase) >= min_phrase_notes:
        phrases.append(current_phrase)
    
    return phrases


def analyze_phrase_characteristics(phrase: List[Dict]) -> Dict[str, Any]:
    """Analyze melodic characteristics of a phrase."""
    if not phrase:
        return {}
    
    midis = [n['midi'] for n in phrase if n['midi'] is not None]
    if not midis:
        return {}
    
    # Calculate intervals
    intervals = [midis[i+1] - midis[i] for i in range(len(midis)-1)]
    
    # Melodic direction
    ascending = sum(1 for i in intervals if i > 0)
    descending = sum(1 for i in intervals if i < 0)
    
    if ascending > descending * 1.5:
        direction = "ascending"
    elif descending > ascending * 1.5:
        direction = "descending"
    else:
        direction = "mixed"
    
    # Range
    range_semitones = max(midis) - min(midis)
    
    # Average interval size
    avg_interval = np.mean(np.abs(intervals)) if intervals else 0
    
    # Step vs leap ratio (step = 1-2 semitones)
    steps = sum(1 for i in intervals if abs(i) <= 2)
    leaps = len(intervals) - steps
    
    return {
        'direction': direction,
        'range_semitones': range_semitones,
        'avg_interval': avg_interval,
        'step_ratio': steps / len(intervals) if intervals else 0,
        'leap_ratio': leaps / len(intervals) if intervals else 0,
        'lowest': midi_to_note_name(min(midis)),
        'highest': midi_to_note_name(max(midis)),
    }


def get_interval_name(semitones: int) -> str:
    """Get interval name from semitone distance."""
    interval_names = {
        0: "unison", 1: "m2", 2: "M2", 3: "m3", 4: "M3",
        5: "P4", 6: "tritone", 7: "P5", 8: "m6", 9: "M6",
        10: "m7", 11: "M7", 12: "P8"
    }
    
    direction = "↑" if semitones > 0 else "↓" if semitones < 0 else "="
    abs_semitones = abs(semitones)
    
    if abs_semitones > 12:
        octaves = abs_semitones // 12
        remainder = abs_semitones % 12
        name = f"{octaves}oct+{interval_names.get(remainder, f'{remainder}st')}"
    else:
        name = interval_names.get(abs_semitones, f"{abs_semitones}st")
    
    return f"{direction}{name}"


def analyze_melody(audio_path: str, output_dir: Optional[str] = None,
                   use_pyin: bool = False, use_hybrid: bool = True,
                   min_confidence: float = 0.3,
                   fmin: float = DEFAULT_FMIN, fmax: float = DEFAULT_FMAX,
                   sensitivity: str = 'normal') -> Tuple[List[Dict], List[List[Dict]]]:
    """Main melody analysis pipeline.
    
    Args:
        audio_path: Path to audio file
        output_dir: Output directory (optional)
        use_pyin: Use pYIN only (slower but sometimes more accurate)
        use_hybrid: Use hybrid CQT/pYIN with octave correction (recommended)
        min_confidence: Minimum confidence threshold
        fmin: Minimum frequency in Hz
        fmax: Maximum frequency in Hz
        sensitivity: Onset detection sensitivity
        
    Returns:
        Tuple of (notes_list, phrases_list)
    """
    # Validate input
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    
    print(f"Loading: {audio_path}")
    
    try:
        y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    except Exception as e:
        raise MelodyAnalysisError(f"Failed to load audio: {e}")
    
    validate_audio(y, sr)
    
    duration = len(y) / sr
    print(f"Duration: {duration:.2f}s, Sample rate: {sr}")
    
    fmin_note = midi_to_note_name(librosa.hz_to_midi(fmin))
    fmax_note = midi_to_note_name(librosa.hz_to_midi(fmax))
    print(f"Melody range: {fmin_note} to {fmax_note} ({fmin:.0f}-{fmax:.0f} Hz)")
    print(f"Onset sensitivity: {sensitivity}")
    
    method_name = "hybrid" if use_hybrid else ("pYIN" if use_pyin else "CQT")
    print(f"Pitch method: {method_name}")
    
    print("Detecting melody onsets...")
    onsets, onset_env = detect_melody_onsets(y, sr, fmin=fmin, fmax=fmax, sensitivity=sensitivity)
    print(f"Found {len(onsets)} potential melody notes")
    
    if len(onsets) == 0:
        print("Warning: No onsets detected")
        return [], []
    
    print("Estimating pitches...")
    notes = []
    prev_midi = None
    
    for onset_time in onsets:
        if use_hybrid:
            midi, confidence, method = estimate_pitch_hybrid(
                y, sr, onset_time, fmin=fmin, fmax=fmax, prev_midi=prev_midi
            )
        elif use_pyin:
            midi, confidence = estimate_pitch_pyin(y, sr, onset_time, fmin=fmin, fmax=fmax)
            method = 'pyin'
        else:
            midi, confidence = estimate_pitch_cqt(y, sr, onset_time, fmin=fmin, fmax=fmax)
            method = 'cqt'
        
        if midi is not None and confidence >= min_confidence:
            note_name = midi_to_note_name(midi)
            notes.append({
                'time': onset_time,
                'midi': midi,
                'note': note_name,
                'confidence': confidence,
                'method': method
            })
            print(f"  {onset_time:6.2f}s: {note_name:4s} (MIDI {midi:.0f}) [{confidence*100:.0f}%] {method}")
            prev_midi = midi
    
    # Filter duplicates
    notes = filter_duplicate_onsets(notes)
    
    print(f"\nDetected {len(notes)} melody notes (after filtering)")
    
    phrases = group_notes_into_phrases(notes, max_gap=0.5)
    print(f"Grouped into {len(phrases)} phrases")
    
    # Write output
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Simple output
        melody_path = output_dir / "sample_melody.txt"
        with open(melody_path, 'w') as f:
            f.write("# Jazz Piano Melody Analysis\n")
            f.write(f"# Register: {fmin_note}-{fmax_note} ({fmin:.0f}-{fmax:.0f} Hz)\n")
            f.write(f"# Method: {method_name}\n")
            f.write(f"# Sensitivity: {sensitivity}\n")
            f.write(f"# Source: {audio_path.name}\n\n")
            
            if not notes:
                f.write("No melody notes detected.\n")
            else:
                f.write("## Note Sequence\n")
                for n in notes:
                    f.write(f"{n['time']:6.2f}s  {n['note']:4s}  ({n['confidence']*100:.0f}%)\n")
                
                f.write("\n## Phrases\n")
                for i, phrase in enumerate(phrases):
                    phrase_notes = " ".join([n['note'] for n in phrase])
                    start = phrase[0]['time']
                    end = phrase[-1]['time']
                    f.write(f"Phrase {i+1} [{start:.2f}s - {end:.2f}s]: {phrase_notes}\n")
        
        print(f"\nSaved: {melody_path}")
        
        # Detailed output
        detail_path = output_dir / "sample_melody_detailed.txt"
        with open(detail_path, 'w') as f:
            f.write("# Jazz Piano Melody - Detailed Analysis\n")
            f.write(f"# Source: {audio_path.name}\n")
            f.write("# =====================================\n\n")
            
            if not notes:
                f.write("No melody notes detected.\n")
            else:
                f.write("## All Notes (with intervals)\n")
                prev_midi_out = None
                for n in notes:
                    interval_str = ""
                    if prev_midi_out is not None:
                        interval = int(round(n['midi'] - prev_midi_out))
                        interval_str = f"  {get_interval_name(interval)}"
                    
                    f.write(f"{n['time']:6.2f}s  {n['note']:4s}  MIDI:{n['midi']:5.1f}  "
                           f"conf:{n['confidence']*100:3.0f}%  [{n['method']}]{interval_str}\n")
                    prev_midi_out = n['midi']
                
                f.write("\n## Phrase Analysis\n")
                for i, phrase in enumerate(phrases):
                    f.write(f"\n### Phrase {i+1}\n")
                    start = phrase[0]['time']
                    end = phrase[-1]['time']
                    phrase_duration = end - start
                    f.write(f"Time: {start:.2f}s - {end:.2f}s ({phrase_duration:.2f}s)\n")
                    f.write(f"Notes: {len(phrase)}\n")
                    
                    notes_str = " - ".join([n['note'] for n in phrase])
                    f.write(f"Sequence: {notes_str}\n")
                    
                    # Phrase characteristics
                    chars = analyze_phrase_characteristics(phrase)
                    if chars:
                        f.write(f"Range: {chars['lowest']} to {chars['highest']} "
                               f"({chars['range_semitones']:.0f} semitones)\n")
                        f.write(f"Direction: {chars['direction']}\n")
                        f.write(f"Avg interval: {chars['avg_interval']:.1f} semitones\n")
                        f.write(f"Step/Leap: {chars['step_ratio']*100:.0f}% steps, "
                               f"{chars['leap_ratio']*100:.0f}% leaps\n")
        
        print(f"Saved: {detail_path}")
    
    return notes, phrases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze jazz piano melody")
    parser.add_argument("audio", help="Path to audio file")
    parser.add_argument("-o", "--output", default="output",
                       help="Output directory (default: output)")
    parser.add_argument("--pyin", action="store_true", 
                       help="Use pYIN only for pitch estimation")
    parser.add_argument("--no-hybrid", action="store_true",
                       help="Disable hybrid pitch estimation (use CQT only)")
    parser.add_argument("--min-confidence", type=float, default=0.3,
                       help="Minimum confidence threshold (default: 0.3)")
    parser.add_argument("--fmin", type=float, default=DEFAULT_FMIN,
                       help=f"Minimum frequency in Hz (default: C3 = {DEFAULT_FMIN})")
    parser.add_argument("--fmax", type=float, default=DEFAULT_FMAX,
                       help=f"Maximum frequency in Hz (default: C6 = {DEFAULT_FMAX})")
    parser.add_argument("--sensitivity", choices=['low', 'normal', 'high'], default='normal',
                       help="Onset detection sensitivity (default: normal)")
    
    args = parser.parse_args()
    
    use_hybrid = not args.no_hybrid and not args.pyin
    
    try:
        analyze_melody(
            args.audio, args.output,
            use_pyin=args.pyin,
            use_hybrid=use_hybrid,
            min_confidence=args.min_confidence,
            fmin=args.fmin, fmax=args.fmax,
            sensitivity=args.sensitivity
        )
    except FileNotFoundError as e:
        print(f"Error: {e}")
        exit(1)
    except MelodyAnalysisError as e:
        print(f"Analysis error: {e}")
        exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}")
        exit(1)
