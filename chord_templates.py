#!/usr/bin/env python3
"""
Jazz chord templates for matching against chroma features.

Each chord is defined by its pitch classes (0=C, 1=C#, ..., 11=B)
relative to the root. We then generate all 12 transpositions.
"""

import numpy as np

# Chord quality templates (intervals from root)
# Using pitch class sets where root = 0
CHORD_QUALITIES = {
    # Triads
    "maj": [0, 4, 7],
    "min": [0, 3, 7],
    "dim": [0, 3, 6],
    "aug": [0, 4, 8],
    
    # Seventh chords
    "maj7": [0, 4, 7, 11],
    "7": [0, 4, 7, 10],        # Dominant 7
    "min7": [0, 3, 7, 10],
    "min7b5": [0, 3, 6, 10],   # Half-diminished
    "dim7": [0, 3, 6, 9],
    "minMaj7": [0, 3, 7, 11],
    
    # Extended chords (jazz voicings)
    "maj9": [0, 4, 7, 11, 2],
    "9": [0, 4, 7, 10, 2],
    "min9": [0, 3, 7, 10, 2],
    "maj11": [0, 4, 7, 11, 2, 5],
    "11": [0, 4, 7, 10, 2, 5],
    "min11": [0, 3, 7, 10, 2, 5],
    "maj13": [0, 4, 7, 11, 2, 9],
    "13": [0, 4, 7, 10, 2, 9],
    "min13": [0, 3, 7, 10, 2, 9],
    
    # Altered dominants (common in jazz)
    "7b9": [0, 4, 7, 10, 1],
    "7#9": [0, 4, 7, 10, 3],
    "7#11": [0, 4, 7, 10, 6],
    "7alt": [0, 4, 6, 10, 1, 3],  # b5, b9, #9
    "7b13": [0, 4, 7, 10, 8],
    
    # Suspended
    "sus4": [0, 5, 7],
    "sus2": [0, 2, 7],
    "7sus4": [0, 5, 7, 10],
    
    # Add chords
    "add9": [0, 4, 7, 2],
    "minAdd9": [0, 3, 7, 2],
    "6": [0, 4, 7, 9],
    "min6": [0, 3, 7, 9],
    "6/9": [0, 4, 7, 9, 2],
}

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
NOTE_NAMES_FLAT = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B']


def intervals_to_chroma(intervals: list) -> np.ndarray:
    """Convert interval list to 12-dimensional chroma vector."""
    chroma = np.zeros(12)
    for interval in intervals:
        chroma[interval % 12] = 1.0
    return chroma


def generate_all_chord_templates() -> dict:
    """
    Generate chroma templates for all chords in all keys.
    
    Returns:
        dict: {chord_name: chroma_vector} for all chords
    """
    templates = {}
    
    for quality_name, intervals in CHORD_QUALITIES.items():
        base_chroma = intervals_to_chroma(intervals)
        
        # Generate all 12 transpositions
        for root in range(12):
            # Roll the chroma vector to transpose
            transposed = np.roll(base_chroma, root)
            chord_name = f"{NOTE_NAMES[root]}{quality_name}"
            templates[chord_name] = transposed
            
            # Also add flat name versions for certain roots
            if root in [1, 3, 6, 8, 10]:  # C#, D#, F#, G#, A#
                flat_name = f"{NOTE_NAMES_FLAT[root]}{quality_name}"
                templates[flat_name] = transposed
    
    return templates


def match_chord(chroma: np.ndarray, templates: dict, top_n: int = 3,
                bass_note: int = None, bass_weight: float = 2.0) -> list:
    """
    Match an observed chroma vector against chord templates.
    
    Args:
        chroma: 12-dimensional chroma vector (normalized)
        templates: dict of chord templates
        top_n: number of top matches to return
        bass_note: detected bass pitch class (0-11), used to constrain root
        bass_weight: how much to boost chords matching bass note
        
    Returns:
        list of (chord_name, similarity_score) tuples
    """
    # Normalize input chroma
    chroma_norm = chroma / (np.linalg.norm(chroma) + 1e-8)
    
    scores = []
    for name, template in templates.items():
        # Skip flat duplicates for cleaner output
        if 'b' in name and name[1] == 'b':  # e.g., "Dbmaj7"
            continue
            
        template_norm = template / (np.linalg.norm(template) + 1e-8)
        
        # Cosine similarity
        similarity = np.dot(chroma_norm, template_norm)
        
        # Bass note bonus: if detected bass matches chord root, boost score
        if bass_note is not None:
            chord_root = get_chord_root_pc(name)
            if chord_root == bass_note:
                similarity *= bass_weight
            elif chord_root is not None:
                # Penalize non-matching roots slightly
                similarity *= 0.7
        
        scores.append((name, similarity))
    
    # Sort by similarity descending
    scores.sort(key=lambda x: x[1], reverse=True)
    
    return scores[:top_n]


def match_chord_weighted(chroma: np.ndarray, templates: dict, 
                         bass_note: int = None, 
                         melody_notes: list = None,
                         top_n: int = 3) -> list:
    """
    Advanced chord matching with penalty for unexpected notes.
    
    Penalizes extra notes (likely melody bleed) less than missing expected notes.
    """
    chroma_norm = chroma / (np.max(chroma) + 1e-8)
    
    scores = []
    for name, template in templates.items():
        if 'b' in name and name[1] == 'b':
            continue
        
        # Calculate match score
        # How much of the template is present in observed
        expected_present = np.sum(template * chroma_norm)
        expected_total = np.sum(template)
        coverage = expected_present / (expected_total + 1e-8)
        
        # How much extra stuff is in observed but not template
        unexpected = chroma_norm * (1 - template)
        
        # Filter out known melody notes from "unexpected"
        if melody_notes:
            for note_pc in melody_notes:
                unexpected[note_pc] = 0
        
        extra_penalty = np.sum(unexpected) * 0.3
        
        score = coverage - extra_penalty
        
        # Bass bonus
        if bass_note is not None:
            chord_root = get_chord_root_pc(name)
            if chord_root == bass_note:
                score += 0.3
        
        scores.append((name, max(0, score)))
    
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_n]


def get_chord_root_pc(chord_name: str) -> int:
    """Extract root pitch class from chord name."""
    if not chord_name or chord_name in ["?", "N/C"]:
        return None
    
    if len(chord_name) > 1 and chord_name[1] in '#b':
        root = chord_name[:2]
    else:
        root = chord_name[0]
    
    if root in NOTE_NAMES:
        return NOTE_NAMES.index(root)
    elif root in NOTE_NAMES_FLAT:
        return NOTE_NAMES_FLAT.index(root)
    return None


def get_chord_notes(chord_name: str) -> list:
    """Get the actual note names for a chord."""
    # Parse chord name
    if len(chord_name) > 1 and chord_name[1] in '#b':
        root = chord_name[:2]
        quality = chord_name[2:]
    else:
        root = chord_name[0]
        quality = chord_name[1:]
    
    # Find root index
    if root in NOTE_NAMES:
        root_idx = NOTE_NAMES.index(root)
    else:
        root_idx = NOTE_NAMES_FLAT.index(root)
    
    # Get intervals
    if quality in CHORD_QUALITIES:
        intervals = CHORD_QUALITIES[quality]
    else:
        return [root]  # Unknown quality, just return root
    
    # Generate note names
    notes = []
    for interval in intervals:
        note_idx = (root_idx + interval) % 12
        notes.append(NOTE_NAMES[note_idx])
    
    return notes


# Pre-generate templates
CHORD_TEMPLATES = generate_all_chord_templates()


if __name__ == "__main__":
    # Test
    print("Available chord qualities:", list(CHORD_QUALITIES.keys()))
    print(f"\nTotal templates generated: {len(CHORD_TEMPLATES)}")
    
    # Test matching
    test_chroma = intervals_to_chroma([0, 4, 7, 11])  # Cmaj7
    matches = match_chord(test_chroma, CHORD_TEMPLATES)
    print(f"\nTest Cmaj7 chroma matches: {matches}")
