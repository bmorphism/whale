"""
Feature extraction module for whale vocalization analysis.

This module implements functionality for extracting relevant features
from whale vocalizations with a focus on sperm whale click patterns.
"""

import numpy as np
import librosa
import scipy
from typing import Dict, List, Tuple, Optional, Union
from sklearn.preprocessing import StandardScaler

def extract_temporal_features(
    audio: np.ndarray,
    sr: int,
    frame_length: int = 1024,
    hop_length: int = 512
) -> Dict[str, np.ndarray]:
    """
    Extract temporal features from audio data.
    
    Args:
        audio: Audio data array
        sr: Sample rate
        frame_length: Frame length for feature extraction
        hop_length: Hop length for feature extraction
        
    Returns:
        Dictionary with temporal features
    """
    features = {}
    
    # RMS energy
    features['rms'] = librosa.feature.rms(
        y=audio, frame_length=frame_length, hop_length=hop_length
    )[0]
    
    # Zero crossing rate
    features['zcr'] = librosa.feature.zero_crossing_rate(
        y=audio, frame_length=frame_length, hop_length=hop_length
    )[0]
    
    # Temporal centroid
    if len(audio) > 0:
        t = np.arange(len(audio)) / sr
        features['temporal_centroid'] = np.sum(t * np.abs(audio)) / np.sum(np.abs(audio))
    else:
        features['temporal_centroid'] = 0.0
    
    return features

def extract_spectral_features(
    audio: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_length: int = 512
) -> Dict[str, np.ndarray]:
    """
    Extract spectral features from audio data.
    
    Args:
        audio: Audio data array
        sr: Sample rate
        n_fft: FFT window size
        hop_length: Hop length for STFT
        
    Returns:
        Dictionary with spectral features
    """
    features = {}
    
    # Compute STFT
    stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
    stft_mag = np.abs(stft)
    
    # Spectral centroid
    features['spectral_centroid'] = librosa.feature.spectral_centroid(
        S=stft_mag, sr=sr
    )[0]
    
    # Spectral bandwidth
    features['spectral_bandwidth'] = librosa.feature.spectral_bandwidth(
        S=stft_mag, sr=sr
    )[0]
    
    # Spectral contrast
    features['spectral_contrast'] = librosa.feature.spectral_contrast(
        S=stft_mag, sr=sr
    )
    
    # Spectral flatness
    features['spectral_flatness'] = librosa.feature.spectral_flatness(
        S=stft_mag
    )[0]
    
    # MFCCs
    features['mfcc'] = librosa.feature.mfcc(
        y=audio, sr=sr, n_mfcc=13, n_fft=n_fft, hop_length=hop_length
    )
    
    return features

def extract_coda_features(
    ici_pattern: np.ndarray,
) -> Dict[str, float]:
    """
    Extract specific features related to coda structure.
    
    Args:
        ici_pattern: Inter-Click Interval pattern in seconds
        
    Returns:
        Dictionary with coda-specific features
    """
    features = {}
    
    if len(ici_pattern) == 0:
        return {
            'coda_length': 0.0,
            'mean_ici': 0.0,
            'std_ici': 0.0,
            'min_ici': 0.0,
            'max_ici': 0.0,
            'ici_range': 0.0,
            'ici_coefficient_variation': 0.0,
            'rhythm_feature': 0.0
        }
    
    # Total coda duration
    features['coda_length'] = np.sum(ici_pattern)
    
    # Basic statistics of ICIs
    features['mean_ici'] = np.mean(ici_pattern)
    features['std_ici'] = np.std(ici_pattern)
    features['min_ici'] = np.min(ici_pattern)
    features['max_ici'] = np.max(ici_pattern)
    features['ici_range'] = features['max_ici'] - features['min_ici']
    
    # Coefficient of variation (measure of ICI regularity)
    if features['mean_ici'] > 0:
        features['ici_coefficient_variation'] = features['std_ici'] / features['mean_ici']
    else:
        features['ici_coefficient_variation'] = 0.0
    
    # Rhythm feature (normalized ICIs to extract pattern regardless of tempo)
    # This is important for recognizing rhythm types as described in CETI research
    if features['coda_length'] > 0:
        normalized_icis = ici_pattern / features['coda_length']
        features['rhythm_feature'] = np.std(normalized_icis)
    else:
        features['rhythm_feature'] = 0.0
    
    return features

def extract_rubato_features(
    coda_sequence: List[np.ndarray]
) -> Dict[str, float]:
    """
    Extract features related to rubato (tempo variation across sequence).
    
    Args:
        coda_sequence: List of ICI patterns for consecutive codas
        
    Returns:
        Dictionary with rubato-related features
    """
    features = {}
    
    if len(coda_sequence) < 2:
        return {
            'rubato_trend': 0.0,
            'rubato_strength': 0.0,
            'tempo_variation': 0.0
        }
    
    # Extract coda lengths
    coda_lengths = np.array([np.sum(ici) for ici in coda_sequence if len(ici) > 0])
    
    if len(coda_lengths) < 2:
        return {
            'rubato_trend': 0.0,
            'rubato_strength': 0.0,
            'tempo_variation': 0.0
        }
    
    # Calculate trend (linear regression slope)
    x = np.arange(len(coda_lengths))
    slope, _, _, _, _ = scipy.stats.linregress(x, coda_lengths)
    features['rubato_trend'] = slope
    
    # Rubato strength (normalized change in tempo)
    if np.mean(coda_lengths) > 0:
        features['rubato_strength'] = np.abs(slope) / np.mean(coda_lengths)
    else:
        features['rubato_strength'] = 0.0
    
    # Overall tempo variation
    features['tempo_variation'] = np.std(coda_lengths) / np.mean(coda_lengths) if np.mean(coda_lengths) > 0 else 0.0
    
    return features

def extract_combinatorial_features(
    ici_pattern: np.ndarray,
    reference_patterns: Optional[Dict[str, np.ndarray]] = None
) -> Dict[str, float]:
    """
    Extract features related to combinatorial structure of codas.
    
    Args:
        ici_pattern: Inter-Click Interval pattern in seconds
        reference_patterns: Dictionary of reference patterns for comparison
        
    Returns:
        Dictionary with combinatorial features
    """
    features = {}
    
    if len(ici_pattern) == 0:
        return {
            'pattern_distinctiveness': 0.0,
            'best_match_pattern': 'none',
            'best_match_similarity': 0.0
        }
    
    # Normalize pattern to make it tempo-invariant (described in recent CETI research)
    normalized_pattern = ici_pattern / np.sum(ici_pattern) if np.sum(ici_pattern) > 0 else ici_pattern
    
    # Calculate pattern distinctiveness
    features['pattern_distinctiveness'] = np.std(normalized_pattern)
    
    # Compare with reference patterns if provided
    if reference_patterns is not None and len(reference_patterns) > 0:
        best_match = 'none'
        best_similarity = 0.0
        
        for pattern_name, ref_pattern in reference_patterns.items():
            # Normalize reference pattern
            normalized_ref = ref_pattern / np.sum(ref_pattern) if np.sum(ref_pattern) > 0 else ref_pattern
            
            # If patterns have different lengths, use DTW distance
            if len(normalized_pattern) != len(normalized_ref):
                distance, _ = librosa.sequence.dtw(normalized_pattern[:, np.newaxis], 
                                               normalized_ref[:, np.newaxis])
                similarity = 1.0 / (1.0 + distance[-1, -1])
            else:
                # Otherwise use Euclidean distance
                distance = np.sqrt(np.sum((normalized_pattern - normalized_ref) ** 2))
                similarity = 1.0 / (1.0 + distance)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = pattern_name
        
        features['best_match_pattern'] = best_match
        features['best_match_similarity'] = best_similarity
    
    return features