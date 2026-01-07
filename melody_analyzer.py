#!/usr/bin/env python3
"""
Jazz Piano Melody Analyzer - Extracts melody from upper register.
Default range: C3-C6 (~131-1047Hz).
"""

import numpy as np
import librosa
import argparse
from pathlib import Path


NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def midi_to_note_name(midi_num):
    """Convert MIDI number to note name with octave."""
    if midi_num is None or np.isnan(midi_num):
        return "?"
    midi_int = int(round(midi_num))
    note = NOTE_NAMES[midi_int % 12]
    octave = (midi_int // 12) - 1
    return f"{note}{octave}"


def detect_melody_onsets(y, sr, fmin=130.81, fmax=1046.5, sensitivity='normal'):
    """Detect note onsets in melody register."""
    onset_env = librosa.onset.onset_strength(
        y=y, sr=sr,
        fmin=fmin,
        fmax=fmax,
        aggregate=np.median
    )
    
    # Adjust parameters based on sensitivity
    if sensitivity == 'high':
        delta = 0.03
        wait = 1
    elif sensitivity == 'low':
        delta = 0.08
        wait = 3
    else:  # normal
        delta = 0.05
        wait = 2
    
    onsets = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        units='time',
        backtrack=True,
        delta=delta,
        wait=wait
    )
    
    return onsets, onset_env


def estimate_pitch_cqt(y, sr, time, window_sec=0.06, fmin=130.81, fmax=1046.5):
    """Estimate pitch using CQT peak detection."""
    center_sample = int(time * sr)
    half_window = int(window_sec * sr / 2)
    start = max(0, center_sample - half_window)
    end = min(len(y), center_sample + half_window)
    
    segment = y[start:end]
    if len(segment) < 256:
        return None, 0.0
    
    n_octaves = np.log2(fmax / fmin)
    n_bins = int(n_octaves * 12)
    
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
    
    confidence = pitch_profile[peak_bin] / (pitch_profile.mean() + 1e-10)
    confidence = min(confidence / 3.0, 1.0)
    
    return midi_num, confidence


def estimate_pitch_pyin(y, sr, time, window_sec=0.15, fmin=130.81, fmax=1046.5):
    """Alternative pitch estimation using pYIN."""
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


def group_notes_into_phrases(notes, max_gap=0.5):
    """Group consecutive notes into phrases."""
    if not notes:
        return []
    
    phrases = []
    current_phrase = [notes[0]]
    
    for i in range(1, len(notes)):
        gap = notes[i]['time'] - notes[i-1]['time']
        if gap > max_gap:
            phrases.append(current_phrase)
            current_phrase = []
        current_phrase.append(notes[i])
    
    if current_phrase:
        phrases.append(current_phrase)
    
    return phrases


def analyze_melody(audio_path, output_dir=None, use_pyin=False, min_confidence=0.3,
                  fmin=130.81, fmax=1046.5, sensitivity='normal'):
    """Main melody analysis pipeline."""
    print(f"Loading: {audio_path}")
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    duration = len(y) / sr
    print(f"Duration: {duration:.2f}s, Sample rate: {sr}")
    
    fmin_note = midi_to_note_name(librosa.hz_to_midi(fmin))
    fmax_note = midi_to_note_name(librosa.hz_to_midi(fmax))
    print(f"Melody range: {fmin_note} to {fmax_note} ({fmin:.0f}-{fmax:.0f} Hz)")
    print(f"Onset sensitivity: {sensitivity}")
    
    print("Detecting melody onsets...")
    onsets, onset_env = detect_melody_onsets(y, sr, fmin=fmin, fmax=fmax, sensitivity=sensitivity)
    print(f"Found {len(onsets)} potential melody notes")
    
    print("Estimating pitches...")
    pitch_method = estimate_pitch_pyin if use_pyin else estimate_pitch_cqt
    
    notes = []
    for onset_time in onsets:
        midi, confidence = pitch_method(y, sr, onset_time, fmin=fmin, fmax=fmax)
        
        if midi is not None and confidence >= min_confidence:
            note_name = midi_to_note_name(midi)
            notes.append({
                'time': onset_time,
                'midi': midi,
                'note': note_name,
                'confidence': confidence
            })
            print(f"  {onset_time:6.2f}s: {note_name:4s} (MIDI {midi:.0f}) [{confidence*100:.0f}%]")
    
    print(f"\nDetected {len(notes)} melody notes")
    
    phrases = group_notes_into_phrases(notes, max_gap=0.5)
    print(f"Grouped into {len(phrases)} phrases")
    
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        melody_path = output_dir / "sample_melody.txt"
        with open(melody_path, 'w') as f:
            f.write("# Jazz Piano Melody Analysis\n")
            f.write(f"# Register: {fmin_note}-{fmax_note} ({fmin:.0f}-{fmax:.0f} Hz)\n")
            f.write(f"# Method: {'pYIN' if use_pyin else 'CQT peak'}\n")
            f.write(f"# Sensitivity: {sensitivity}\n\n")
            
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
        
        detail_path = output_dir / "sample_melody_detailed.txt"
        with open(detail_path, 'w') as f:
            f.write("# Jazz Piano Melody - Detailed Analysis\n")
            f.write("# =====================================\n\n")
            
            f.write("## All Notes (with intervals)\n")
            prev_midi = None
            for n in notes:
                interval_str = ""
                if prev_midi is not None:
                    interval = int(round(n['midi'] - prev_midi))
                    interval_names = {
                        0: "unison", 1: "m2", 2: "M2", 3: "m3", 4: "M3",
                        5: "P4", 6: "tritone", 7: "P5", 8: "m6", 9: "M6",
                        10: "m7", 11: "M7", 12: "octave"
                    }
                    abs_interval = abs(interval)
                    direction = "↑" if interval > 0 else "↓" if interval < 0 else "="
                    name = interval_names.get(abs_interval % 12, f"{abs_interval} st")
                    interval_str = f"  {direction}{name}"
                
                f.write(f"{n['time']:6.2f}s  {n['note']:4s}  MIDI:{n['midi']:5.1f}  "
                       f"conf:{n['confidence']*100:3.0f}%{interval_str}\n")
                prev_midi = n['midi']
            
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
                
                midis = [n['midi'] for n in phrase]
                lowest = min(midis)
                highest = max(midis)
                f.write(f"Range: {midi_to_note_name(lowest)} to {midi_to_note_name(highest)} "
                       f"({highest-lowest:.0f} semitones)\n")
        
        print(f"Saved: {detail_path}")
    
    return notes, phrases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze jazz piano melody")
    parser.add_argument("audio", help="Path to audio file")
    parser.add_argument("-o", "--output", default="output")
    parser.add_argument("--pyin", action="store_true", 
                       help="Use pYIN for pitch estimation (slower but more accurate)")
    parser.add_argument("--min-confidence", type=float, default=0.3)
    parser.add_argument("--fmin", type=float, default=130.81,
                       help="Minimum frequency in Hz (default: C3 = 130.81)")
    parser.add_argument("--fmax", type=float, default=1046.5,
                       help="Maximum frequency in Hz (default: C6 = 1046.5)")
    parser.add_argument("--sensitivity", choices=['low', 'normal', 'high'], default='normal',
                       help="Onset detection sensitivity (default: normal)")
    
    args = parser.parse_args()
    analyze_melody(args.audio, args.output, use_pyin=args.pyin, 
                  min_confidence=args.min_confidence,
                  fmin=args.fmin, fmax=args.fmax, sensitivity=args.sensitivity)
