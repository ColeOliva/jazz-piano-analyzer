#!/usr/bin/env python3
"""
Main analysis script for jazz piano chord/melody separation.

Approach:
1. Separate stable (sustained chords) from transient (melody) components
2. Detect harmonic change points (where chords change)
3. Match each chord segment against jazz chord templates
4. Output chord chart with timestamps
"""

import argparse
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from chord_templates import CHORD_TEMPLATES, match_chord, NOTE_NAMES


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
    # Harmonic = sustained tones, Percussive = attacks
    y_harmonic, y_percussive = librosa.effects.hpss(y, margin=3.0)
    
    # The harmonic component contains both chords AND sustained melody notes
    # We need to further separate by temporal stability
    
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


def detect_chord_boundaries(y: np.ndarray, sr: int, 
                            min_segment_sec: float = 0.5) -> np.ndarray:
    """
    Detect where chords change using harmonic novelty.
    
    Args:
        y: Audio signal
        sr: Sample rate
        min_segment_sec: Minimum segment length in seconds
        
    Returns:
        Array of boundary times in seconds
    """
    # Compute chroma
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=512)
    
    # Compute self-similarity matrix
    # When chroma changes significantly, we have a chord boundary
    
    # Frame-to-frame chroma difference
    chroma_diff = np.diff(chroma, axis=1)
    novelty = np.sum(np.abs(chroma_diff), axis=0)
    
    # Smooth the novelty curve
    novelty = median_filter(novelty, size=5)
    
    # Normalize
    novelty = novelty / (np.max(novelty) + 1e-8)
    
    # Find peaks (chord changes)
    hop_length = 512
    min_samples = int(min_segment_sec * sr / hop_length)
    
    peaks, properties = find_peaks(novelty, 
                                   height=0.3,  # Threshold
                                   distance=min_samples)
    
    # Convert to times
    times = librosa.frames_to_time(peaks, sr=sr, hop_length=512)
    
    # Add start and end
    duration = len(y) / sr
    times = np.concatenate([[0], times, [duration]])
    
    return times


def analyze_chord_segment(y: np.ndarray, sr: int, 
                          start: float, end: float) -> tuple:
    """
    Analyze a segment and identify the chord.
    
    Returns:
        (chord_name, confidence, chroma_vector)
    """
    # Extract segment
    start_sample = int(start * sr)
    end_sample = int(end * sr)
    y_segment = y[start_sample:end_sample]
    
    if len(y_segment) < sr * 0.1:  # Too short
        return ("N/C", 0.0, np.zeros(12))
    
    # Compute average chroma for segment
    chroma = librosa.feature.chroma_cqt(y=y_segment, sr=sr)
    
    # Average over time (chord should be stable within segment)
    chroma_avg = np.mean(chroma, axis=1)
    
    # Normalize
    chroma_avg = chroma_avg / (np.max(chroma_avg) + 1e-8)
    
    # Match against templates
    matches = match_chord(chroma_avg, CHORD_TEMPLATES, top_n=5)
    
    if matches:
        best_chord, confidence = matches[0]
        return (best_chord, confidence, chroma_avg)
    else:
        return ("N/C", 0.0, chroma_avg)


def simplify_chord_sequence(chords: list, min_confidence: float = 0.6) -> list:
    """
    Post-process chord sequence:
    - Remove low-confidence detections
    - Merge consecutive identical chords
    - Apply music theory constraints
    """
    simplified = []
    
    for chord_info in chords:
        start, end, chord, confidence = chord_info
        
        # Skip low confidence
        if confidence < min_confidence:
            chord = "?"
        
        # Merge with previous if same chord
        if simplified and simplified[-1][2] == chord:
            # Extend previous segment
            simplified[-1] = (simplified[-1][0], end, chord, 
                            max(simplified[-1][3], confidence))
        else:
            simplified.append((start, end, chord, confidence))
    
    return simplified


def visualize_analysis(y: np.ndarray, sr: int, 
                       chords: list, output_path: str):
    """Create visualization of the analysis."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    
    times = np.arange(len(y)) / sr
    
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
    
    # Chord annotations
    axes[3].set_xlim(0, len(y) / sr)
    axes[3].set_ylim(0, 1)
    
    colors = plt.cm.Set3(np.linspace(0, 1, 12))
    
    for i, (start, end, chord, conf) in enumerate(chords):
        # Color based on root note
        if chord not in ["?", "N/C"] and len(chord) > 0:
            root = chord[0]
            if len(chord) > 1 and chord[1] in '#b':
                root = chord[:2]
            root_idx = NOTE_NAMES.index(root) if root in NOTE_NAMES else 0
            color = colors[root_idx]
        else:
            color = 'gray'
        
        axes[3].axvspan(start, end, alpha=0.7, color=color)
        axes[3].text((start + end) / 2, 0.5, chord,
                    ha='center', va='center', fontsize=10, fontweight='bold')
    
    axes[3].set_ylabel('Chords')
    axes[3].set_xlabel('Time (s)')
    axes[3].set_title('Detected Chords')
    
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


def analyze(audio_path: str, output_dir: str, 
            min_segment: float = 0.5,
            min_confidence: float = 0.5):
    """
    Main analysis function.
    
    Args:
        audio_path: Path to audio file
        output_dir: Directory for output files
        min_segment: Minimum chord segment length in seconds
        min_confidence: Minimum confidence threshold for chord display
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading {audio_path}...")
    y, sr = load_audio(audio_path)
    duration = len(y) / sr
    print(f"Duration: {duration:.2f}s, Sample rate: {sr}")
    
    print("\nSeparating stable/transient components...")
    y_harmonic, y_percussive, stability = separate_stable_transient(y, sr)
    
    print("\nDetecting chord boundaries...")
    boundaries = detect_chord_boundaries(y_harmonic, sr, min_segment)
    print(f"Found {len(boundaries) - 1} segments")
    
    print("\nAnalyzing chords...")
    chords = []
    for i in range(len(boundaries) - 1):
        start, end = boundaries[i], boundaries[i + 1]
        chord, confidence, chroma = analyze_chord_segment(y_harmonic, sr, start, end)
        chords.append((start, end, chord, confidence))
        print(f"  [{format_time(start)} - {format_time(end)}] {chord} ({confidence:.0%})")
    
    print("\nSimplifying chord sequence...")
    chords_simplified = simplify_chord_sequence(chords, min_confidence)
    
    # Save outputs
    base_name = Path(audio_path).stem
    
    save_chord_chart(chords_simplified, output_dir / f"{base_name}_chords.txt")
    visualize_analysis(y, sr, chords_simplified, output_dir / f"{base_name}_analysis.png")
    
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
    parser.add_argument("--min-confidence", type=float, default=0.5,
                       help="Minimum confidence threshold")
    
    args = parser.parse_args()
    analyze(args.audio, args.output, args.min_segment, args.min_confidence)


if __name__ == "__main__":
    main()
