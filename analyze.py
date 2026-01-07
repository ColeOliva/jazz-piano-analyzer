#!/usr/bin/env python3
"""
Main analysis script for jazz piano chord/melody separation.

Approach:
1. Separate stable (sustained chords) from transient (melody) components
2. Extract bass note to constrain chord root detection
3. Filter out melody notes from chord analysis
4. Detect harmonic change points using multiple methods
5. Match each chord segment against jazz chord templates
6. Output chord chart with timestamps
"""

import argparse
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from chord_templates import (CHORD_TEMPLATES, match_chord, match_chord_weighted, 
                             NOTE_NAMES, get_chord_root_pc)


def load_audio(path: str, sr: int = 22050) -> tuple:
    """Load audio file."""
    y, sr = librosa.load(path, sr=sr, mono=True)
    return y, sr


def separate_stable_transient(y: np.ndarray, sr: int) -> tuple:
    """
    Separate audio into stable (chord) and transient (melody) components.
    
    Uses harmonic-percussive separation followed by additional
    temporal stability analysis.
    """
    # First pass: harmonic-percussive separation
    y_harmonic, y_percussive = librosa.effects.hpss(y, margin=3.0)
    
    # Compute spectrogram of harmonic component
    D = librosa.stft(y_harmonic)
    S = np.abs(D)
    
    # Compute frame-to-frame difference
    S_diff = np.diff(S, axis=1, prepend=S[:, :1])
    S_diff = np.abs(S_diff)
    
    # Stable components have low frame-to-frame variance
    stability = 1.0 / (np.mean(S_diff, axis=0) + 1e-8)
    stability = stability / np.max(stability)
    
    return y_harmonic, y_percussive, stability


# =============================================================================
# BASS NOTE EXTRACTION (Refinement #1)
# =============================================================================

def extract_bass_note(y: np.ndarray, sr: int, 
                      start: float, end: float) -> int:
    """
    Extract the bass note (lowest prominent pitch) from a segment.
    
    Returns:
        Bass pitch class (0-11) or None if unclear
    """
    start_sample = int(start * sr)
    end_sample = int(end * sr)
    y_segment = y[start_sample:end_sample]
    
    if len(y_segment) < sr * 0.1:
        return None
    
    # Compute chroma only in bass register (E1 to E3, ~41Hz to 165Hz)
    chroma_bass = librosa.feature.chroma_cqt(
        y=y_segment, sr=sr,
        fmin=librosa.note_to_hz('E1'),
        n_octaves=2,  # Just 2 octaves in bass range
        hop_length=512
    )
    
    # Average over time
    bass_chroma = np.mean(chroma_bass, axis=1)
    
    # Find the strongest pitch class in bass
    if np.max(bass_chroma) > 0.1:  # Threshold for significant bass
        bass_note = np.argmax(bass_chroma)
        return bass_note
    
    return None


def extract_bass_line(y: np.ndarray, sr: int, hop_length: int = 512) -> np.ndarray:
    """
    Extract bass pitch class over time for the whole audio.
    
    Returns:
        Array of bass pitch classes per frame
    """
    chroma_bass = librosa.feature.chroma_cqt(
        y=y, sr=sr,
        fmin=librosa.note_to_hz('E1'),
        n_octaves=2,
        hop_length=hop_length
    )
    
    # Get dominant bass pitch per frame
    bass_line = np.argmax(chroma_bass, axis=0)
    
    # Set to -1 where bass is too quiet
    bass_strength = np.max(chroma_bass, axis=0)
    bass_line[bass_strength < 0.1] = -1
    
    return bass_line


# =============================================================================
# MELODY FILTERING (Refinement #2)
# =============================================================================

def extract_melody_notes(y: np.ndarray, sr: int,
                         start: float, end: float) -> list:
    """
    Identify likely melody notes (top voice, transient) in a segment.
    
    Returns:
        List of pitch classes that are likely melody (to exclude from chord analysis)
    """
    start_sample = int(start * sr)
    end_sample = int(end * sr)
    y_segment = y[start_sample:end_sample]
    
    if len(y_segment) < sr * 0.1:
        return []
    
    # Compute chroma in upper register (C4 and above, ~262Hz+)
    chroma_high = librosa.feature.chroma_cqt(
        y=y_segment, sr=sr,
        fmin=librosa.note_to_hz('C4'),
        n_octaves=3,
        hop_length=512
    )
    
    # Detect onsets in this segment
    onset_env = librosa.onset.onset_strength(y=y_segment, sr=sr)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, 
                                         backtrack=False, units='frames')
    
    if len(onsets) < 2:
        return []  # Not much melodic activity
    
    # High onset density + high register = likely melody
    # Find pitch classes that are active mainly during onset moments
    melody_pcs = []
    
    # Compare chroma at onset frames vs sustained frames
    onset_frames = onsets[onsets < chroma_high.shape[1]]
    if len(onset_frames) > 0:
        chroma_at_onsets = np.mean(chroma_high[:, onset_frames], axis=1)
        chroma_sustained = np.mean(chroma_high, axis=1)
        
        # Melody notes spike at onsets relative to sustained
        for pc in range(12):
            if chroma_sustained[pc] > 0.05:  # Active in this register
                onset_ratio = chroma_at_onsets[pc] / (chroma_sustained[pc] + 1e-8)
                if onset_ratio > 1.3:  # More prominent at onsets
                    melody_pcs.append(pc)
    
    return melody_pcs


def get_melody_mask(y: np.ndarray, sr: int, hop_length: int = 512) -> np.ndarray:
    """
    Create a frame-by-frame mask of likely melody activity.
    
    Returns:
        Boolean array where True = high melodic activity
    """
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    
    # Smooth and normalize
    onset_smooth = median_filter(onset_env, size=3)
    onset_norm = onset_smooth / (np.max(onset_smooth) + 1e-8)
    
    # High onset strength = melodic activity
    melody_mask = onset_norm > 0.3
    
    return melody_mask


# =============================================================================
# IMPROVED BOUNDARY DETECTION (Refinement #3)
# =============================================================================

def detect_chord_boundaries(y: np.ndarray, sr: int, 
                            min_segment_sec: float = 0.5,
                            use_beats: bool = True) -> np.ndarray:
    """
    Detect where chords change using multiple cues:
    - Chroma novelty
    - Bass register onset strength  
    - Beat alignment (optional)
    
    Args:
        y: Audio signal
        sr: Sample rate
        min_segment_sec: Minimum segment length in seconds
        use_beats: Whether to quantize to beat grid
        
    Returns:
        Array of boundary times in seconds
    """
    hop_length = 512
    
    # 1. Chroma novelty (harmonic changes)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
    chroma_diff = np.diff(chroma, axis=1, prepend=chroma[:, :1])
    chroma_novelty = np.sum(np.abs(chroma_diff), axis=0)
    chroma_novelty = chroma_novelty / (np.max(chroma_novelty) + 1e-8)
    
    # 2. Bass onset strength (chord roots often change with bass)
    # Low-pass filter to isolate bass
    y_bass = librosa.effects.preemphasis(y, coef=-0.97)  # Boost low freqs
    onset_bass = librosa.onset.onset_strength(
        y=y_bass, sr=sr, hop_length=hop_length,
        fmax=300  # Only look at low frequencies
    )
    onset_bass = onset_bass / (np.max(onset_bass) + 1e-8)
    
    # Pad to same length as chroma_novelty
    min_len = min(len(chroma_novelty), len(onset_bass))
    chroma_novelty = chroma_novelty[:min_len]
    onset_bass = onset_bass[:min_len]
    
    # 3. Combine novelty signals
    combined_novelty = 0.6 * chroma_novelty + 0.4 * onset_bass
    combined_novelty = median_filter(combined_novelty, size=5)
    
    # 4. Find peaks
    min_frames = int(min_segment_sec * sr / hop_length)
    peaks, _ = find_peaks(combined_novelty, height=0.25, distance=min_frames)
    
    # Convert to times
    times = librosa.frames_to_time(peaks, sr=sr, hop_length=hop_length)
    
    # 5. Optionally snap to beat grid
    if use_beats:
        try:
            tempo, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length)
            beat_times = librosa.frames_to_time(beats, sr=sr, hop_length=hop_length)
            
            # Snap each boundary to nearest beat
            snapped_times = []
            for t in times:
                if len(beat_times) > 0:
                    nearest_beat = beat_times[np.argmin(np.abs(beat_times - t))]
                    # Only snap if within 0.2 seconds
                    if abs(nearest_beat - t) < 0.2:
                        snapped_times.append(nearest_beat)
                    else:
                        snapped_times.append(t)
                else:
                    snapped_times.append(t)
            times = np.array(snapped_times)
        except:
            pass  # Beat tracking failed, use raw times
    
    # Add start and end
    duration = len(y) / sr
    times = np.unique(np.concatenate([[0], times, [duration]]))
    
    return times


# =============================================================================
# IMPROVED CHORD ANALYSIS (Refinement #4 - Confidence)
# =============================================================================

def analyze_chord_segment(y: np.ndarray, sr: int, 
                          start: float, end: float,
                          use_bass: bool = True,
                          filter_melody: bool = True) -> tuple:
    """
    Analyze a segment and identify the chord with improved accuracy.
    
    Uses bass note extraction and melody filtering.
    
    Returns:
        (chord_name, confidence, chroma_vector, bass_note)
    """
    start_sample = int(start * sr)
    end_sample = int(end * sr)
    y_segment = y[start_sample:end_sample]
    
    if len(y_segment) < sr * 0.1:
        return ("N/C", 0.0, np.zeros(12), None)
    
    # 1. Extract bass note
    bass_note = None
    if use_bass:
        bass_note = extract_bass_note(y, sr, start, end)
    
    # 2. Extract melody notes to filter
    melody_notes = []
    if filter_melody:
        melody_notes = extract_melody_notes(y, sr, start, end)
    
    # 3. Compute chroma for chord detection (mid range, less affected by melody)
    chroma = librosa.feature.chroma_cqt(y=y_segment, sr=sr)
    chroma_avg = np.mean(chroma, axis=1)
    
    # 4. Suppress melody notes in chroma (reduce, don't eliminate)
    chroma_filtered = chroma_avg.copy()
    for pc in melody_notes:
        chroma_filtered[pc] *= 0.5
    
    # Normalize
    chroma_filtered = chroma_filtered / (np.max(chroma_filtered) + 1e-8)
    
    # 5. Match using weighted algorithm with bass constraint
    matches = match_chord_weighted(
        chroma_filtered, 
        CHORD_TEMPLATES,
        bass_note=bass_note,
        melody_notes=melody_notes,
        top_n=5
    )
    
    if matches:
        best_chord, confidence = matches[0]
        # Normalize confidence to 0-1 range
        confidence = min(1.0, confidence / 1.5)
        return (best_chord, confidence, chroma_avg, bass_note)
    else:
        return ("N/C", 0.0, chroma_avg, bass_note)


def simplify_chord_sequence(chords: list, min_confidence: float = 0.4) -> list:
    """
    Post-process chord sequence:
    - Remove low-confidence detections
    - Merge consecutive identical chords
    - Simplify enharmonics
    """
    simplified = []
    
    for chord_info in chords:
        if len(chord_info) == 5:
            start, end, chord, confidence, bass = chord_info
        else:
            start, end, chord, confidence = chord_info
            bass = None
        
        # Skip very low confidence
        if confidence < min_confidence:
            chord = "?"
        
        # Merge with previous if same chord
        if simplified and simplified[-1][2] == chord:
            # Extend previous segment
            prev = simplified[-1]
            simplified[-1] = (prev[0], end, chord, 
                            max(prev[3], confidence))
        else:
            simplified.append((start, end, chord, confidence))
    
    return simplified


# =============================================================================
# VISUALIZATION
# =============================================================================

def visualize_analysis(y: np.ndarray, sr: int, 
                       chords: list, output_path: str,
                       bass_line: np.ndarray = None):
    """Create visualization of the analysis."""
    n_plots = 5 if bass_line is not None else 4
    fig, axes = plt.subplots(n_plots, 1, figsize=(14, 2.5 * n_plots), sharex=True)
    
    times = np.arange(len(y)) / sr
    hop_length = 512
    
    # Waveform
    axes[0].plot(times, y, linewidth=0.5)
    axes[0].set_ylabel('Amplitude')
    axes[0].set_title('Waveform')
    
    # Spectrogram
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='log', ax=axes[1])
    axes[1].set_title('Spectrogram')
    
    # Chromagram
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    librosa.display.specshow(chroma, sr=sr, x_axis='time', y_axis='chroma', ax=axes[2])
    axes[2].set_title('Chromagram')
    
    # Bass line (if provided)
    if bass_line is not None:
        bass_times = librosa.frames_to_time(np.arange(len(bass_line)), sr=sr, hop_length=hop_length)
        axes[3].scatter(bass_times, bass_line, s=1, alpha=0.5)
        axes[3].set_ylabel('Bass PC')
        axes[3].set_yticks(range(12))
        axes[3].set_yticklabels(NOTE_NAMES)
        axes[3].set_title('Detected Bass Notes')
        axes[3].set_ylim(-0.5, 11.5)
        chord_ax = axes[4]
    else:
        chord_ax = axes[3]
    
    # Chord annotations
    chord_ax.set_xlim(0, len(y) / sr)
    chord_ax.set_ylim(0, 1)
    
    colors = plt.cm.Set3(np.linspace(0, 1, 12))
    
    for i, (start, end, chord, conf) in enumerate(chords):
        # Color based on root note
        if chord not in ["?", "N/C"] and len(chord) > 0:
            root_pc = get_chord_root_pc(chord)
            color = colors[root_pc] if root_pc is not None else 'gray'
        else:
            color = 'gray'
        
        chord_ax.axvspan(start, end, alpha=0.7, color=color)
        
        # Show confidence as text opacity
        alpha = 0.5 + 0.5 * conf
        chord_ax.text((start + end) / 2, 0.5, chord,
                    ha='center', va='center', fontsize=10, fontweight='bold',
                    alpha=alpha)
    
    chord_ax.set_ylabel('Chords')
    chord_ax.set_xlabel('Time (s)')
    chord_ax.set_title('Detected Chords')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved visualization to {output_path}")


def format_time(seconds: float) -> str:
    """Format seconds as MM:SS.ms"""
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins}:{secs:05.2f}"


def save_chord_chart(chords: list, output_path: str):
    """Save chord chart to text file."""
    with open(output_path, 'w') as f:
        f.write("# Jazz Piano Chord Analysis\n")
        f.write("# Format: [start - end] chord (confidence)\n\n")
        
        for start, end, chord, confidence in chords:
            conf_str = f"{confidence:.0%}" if confidence > 0 else "?"
            f.write(f"[{format_time(start)} - {format_time(end)}] "
                   f"{chord:12s} ({conf_str})\n")
    
    print(f"Saved chord chart to {output_path}")


# =============================================================================
# MAIN ANALYSIS
# =============================================================================

def analyze(audio_path: str, output_dir: str, 
            min_segment: float = 0.5,
            min_confidence: float = 0.4,
            use_beats: bool = True):
    """
    Main analysis function with all refinements.
    
    Args:
        audio_path: Path to audio file
        output_dir: Directory for output files
        min_segment: Minimum chord segment length in seconds
        min_confidence: Minimum confidence threshold for chord display
        use_beats: Snap boundaries to beat grid
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading {audio_path}...")
    y, sr = load_audio(audio_path)
    duration = len(y) / sr
    print(f"Duration: {duration:.2f}s, Sample rate: {sr}")
    
    print("\nSeparating stable/transient components...")
    y_harmonic, y_percussive, stability = separate_stable_transient(y, sr)
    
    print("\nExtracting bass line...")
    bass_line = extract_bass_line(y, sr)
    
    print("\nDetecting chord boundaries...")
    boundaries = detect_chord_boundaries(y_harmonic, sr, min_segment, use_beats)
    print(f"Found {len(boundaries) - 1} segments")
    
    print("\nAnalyzing chords (with bass detection and melody filtering)...")
    chords = []
    for i in range(len(boundaries) - 1):
        start, end = boundaries[i], boundaries[i + 1]
        chord, confidence, chroma, bass = analyze_chord_segment(
            y_harmonic, sr, start, end,
            use_bass=True,
            filter_melody=True
        )
        chords.append((start, end, chord, confidence, bass))
        bass_str = NOTE_NAMES[bass] if bass is not None else "?"
        print(f"  [{format_time(start)} - {format_time(end)}] {chord:12s} "
              f"(conf={confidence:.0%}, bass={bass_str})")
    
    print("\nSimplifying chord sequence...")
    chords_simplified = simplify_chord_sequence(chords, min_confidence)
    
    # Save outputs
    base_name = Path(audio_path).stem
    
    save_chord_chart(chords_simplified, output_dir / f"{base_name}_chords.txt")
    visualize_analysis(y, sr, chords_simplified, 
                       output_dir / f"{base_name}_analysis.png",
                       bass_line=bass_line)
    
    print("\n" + "="*50)
    print("CHORD CHART")
    print("="*50)
    for start, end, chord, conf in chords_simplified:
        print(f"  {format_time(start)} - {format_time(end)}: {chord}")
    
    return chords_simplified


def main():
    parser = argparse.ArgumentParser(description="Analyze jazz piano chords")
    parser.add_argument("audio", help="Path to audio file")
    parser.add_argument("--output", "-o", default="output", help="Output directory")
    parser.add_argument("--min-segment", type=float, default=0.5,
                       help="Minimum segment length in seconds")
    parser.add_argument("--min-confidence", type=float, default=0.4,
                       help="Minimum confidence threshold")
    parser.add_argument("--no-beats", action="store_true",
                       help="Don't snap boundaries to beat grid")
    
    args = parser.parse_args()
    analyze(args.audio, args.output, args.min_segment, args.min_confidence,
            use_beats=not args.no_beats)


if __name__ == "__main__":
    main()
