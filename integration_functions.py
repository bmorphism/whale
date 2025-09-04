#!/usr/bin/env python3
# Functions for Coda-detector and Omniglot Integration
# Implementation of core integration functionality

import numpy as np
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt

def compare_coda_patterns(reference_ici, test_ici, method="mhd"):
    """
    Compare two coda patterns using selected distance metric
    with normalization for tempo invariance.
    
    Args:
        reference_ici: Array of Inter-Click Intervals (ICIs) from reference pattern
        test_ici: Array of ICIs from test pattern
        method: Distance metric to use ("mhd", "weak2cat", or "enhanced")
        
    Returns:
        Similarity score (higher is more similar)
    """
    # Normalize patterns to make them tempo-invariant
    reference_ici_norm = reference_ici / np.sum(reference_ici)
    test_ici_norm = test_ici / np.sum(test_ici)
    
    if method == "mhd":
        # Apply Modified Hausdorff Distance for pattern comparison
        distance = modified_hausdorff_dist_1d(reference_ici_norm, test_ici_norm)
    elif method == "weak2cat":
        # Apply weak 2-category inspired distance
        distance = weak_2cat_distance(reference_ici_norm, test_ici_norm)
    elif method == "enhanced":
        # Apply enhanced distance with triangle inequality guarantees
        distance = enhanced_distance(reference_ici_norm, test_ici_norm)
    else:
        raise ValueError(f"Unknown distance method: {method}")
    
    # Convert distance to similarity (higher is more similar)
    similarity = 1 / (1 + distance)
    return similarity

def modified_hausdorff_dist_1d(A, B):
    """
    Calculate Modified Hausdorff Distance for 1D patterns.
    This distance metric is adapted from Omniglot's approach.
    
    Args:
        A: First pattern (normalized)
        B: Second pattern (normalized)
        
    Returns:
        MHD distance value (lower is more similar)
    """
    # Reshape as column vectors for distance calculation
    A = np.reshape(A, (-1, 1))
    B = np.reshape(B, (-1, 1))
    
    # Calculate pairwise distances
    D = cdist(A, B)
    
    # Calculate minimum distances
    min_dist_A = np.min(D, axis=1)
    min_dist_B = np.min(D, axis=0)
    
    # Modified Hausdorff Distance
    mean_A = np.mean(min_dist_A)
    mean_B = np.mean(min_dist_B)
    mhd = max(mean_A, mean_B)
    
    return mhd

def weak_2cat_distance(A, B):
    """
    Calculate a distance metric inspired by weak 2-category composition laws.
    This provides stronger triangle inequality guarantees and improved
    discrimination between similar patterns.
    
    Args:
        A: First pattern (normalized)
        B: Second pattern (normalized)
        
    Returns:
        Distance value (lower is more similar)
    """
    # Ensure patterns are of the same length by padding the shorter one
    max_len = max(len(A), len(B))
    A_padded = np.pad(A, (0, max_len - len(A)), 'constant')
    B_padded = np.pad(B, (0, max_len - len(B)), 'constant')
    
    # Calculate the pattern signatures (higher-order features)
    A_sig = pattern_signature(A_padded)
    B_sig = pattern_signature(B_padded)
    
    # Calculate Euclidean distance between pattern signatures
    sig_dist = np.sqrt(np.sum((A_sig - B_sig)**2))
    
    # Calculate first-order direct distance
    direct_dist = np.sqrt(np.sum((A_padded - B_padded)**2))
    
    # Calculate 2-categorical distance that satisfies triangle inequality
    # Weight higher-order features more heavily for better discrimination
    distance = 0.7 * sig_dist + 0.3 * direct_dist
    
    return distance

def pattern_signature(pattern):
    """
    Compute a higher-order signature of a pattern that captures
    its structural features. This is inspired by category-theoretic
    approaches to pattern analysis.
    
    Args:
        pattern: Normalized pattern array
        
    Returns:
        Signature vector capturing higher-order features
    """
    n = len(pattern)
    if n <= 1:
        return np.array([0, 0, 0])
    
    # Calculate relative differences (first derivatives)
    diffs = np.diff(pattern)
    
    # Calculate second derivatives
    second_diffs = np.diff(diffs) if len(diffs) > 1 else np.array([0])
    
    # Calculate transitional features
    transitions = np.sign(diffs) * np.abs(diffs)
    
    # Calculate rhythm signature features
    rhythm_complexity = np.var(pattern)
    rhythm_trend = np.mean(transitions)
    rhythm_acceleration = np.mean(second_diffs)
    
    # Calculate pattern symmetry
    half_point = n // 2
    pattern_first_half = pattern[:half_point]
    pattern_second_half = pattern[-half_point:][::-1]  # Reversed second half
    if len(pattern_first_half) > 0 and len(pattern_second_half) > 0:
        symmetry = np.corrcoef(pattern_first_half, pattern_second_half)[0, 1]
        # Handle NaN values that can occur with constant patterns
        if np.isnan(symmetry):
            symmetry = 1.0 if np.allclose(pattern_first_half, pattern_second_half) else 0.0
    else:
        symmetry = 0.0
    
    # Return signature vector with key pattern characteristics
    signature = np.array([
        rhythm_complexity,  # Variance of intervals
        rhythm_trend,       # Overall increasing/decreasing trend
        rhythm_acceleration,  # Change in interval differences
        symmetry,           # Pattern symmetry
        np.max(pattern),    # Maximum interval (proportional)
        np.min(pattern)     # Minimum interval (proportional)
    ])
    
    return signature

def enhanced_distance(A, B, alpha=0.6, beta=0.4):
    """
    Enhanced distance metric that combines weak 2-categorical properties
    with animal communication-specific features.
    
    This implements a metric that respects the triangle inequality while
    being specifically tuned for temporal patterns in animal vocalizations.
    
    Args:
        A: First pattern (normalized)
        B: Second pattern (normalized)
        alpha: Weight for pattern signature comparison
        beta: Weight for temporal structure comparison
        
    Returns:
        Distance value (lower is more similar)
    """
    # Calculate weak 2-categorical distance
    w2c_dist = weak_2cat_distance(A, B)
    
    # Calculate a rhythm-specific distance
    rhythm_dist = rhythm_distance(A, B)
    
    # Combine distances with appropriate weights
    # This maintains triangle inequality while adding domain-specific knowledge
    distance = alpha * w2c_dist + beta * rhythm_dist
    
    return distance

def rhythm_distance(A, B):
    """
    Calculate a distance metric specifically designed for rhythm patterns
    in animal vocalizations.
    
    Args:
        A: First pattern (normalized)
        B: Second pattern (normalized)
        
    Returns:
        Distance value for rhythm comparison
    """
    # Ensure arrays have the same length
    max_len = max(len(A), len(B))
    A_padded = np.pad(A, (0, max_len - len(A)), 'constant')
    B_padded = np.pad(B, (0, max_len - len(B)), 'constant')
    
    # Extract rhythm structure: intervals between peaks
    A_struct = extract_rhythm_structure(A_padded)
    B_struct = extract_rhythm_structure(B_padded)
    
    # Calculate structural distance
    struct_dist = np.sqrt(np.sum((A_struct - B_struct)**2))
    
    return struct_dist

def extract_rhythm_structure(pattern):
    """
    Extract structural features of a rhythm pattern that are
    specifically relevant to animal communication.
    
    Args:
        pattern: Normalized pattern array
        
    Returns:
        Structural feature vector
    """
    # Calculate rhythm change points (where the pattern changes direction)
    changes = np.diff(np.sign(np.diff(np.pad(pattern, (1, 1), 'edge'))))
    change_points = np.nonzero(changes)[0]
    
    # Calculate statistical features of pattern structure
    n_changes = len(change_points)
    regularity = 1.0 / (1.0 + np.std(np.diff(change_points))) if n_changes > 1 else 0
    
    # Calculate rhythm type features
    increasing = np.sum(np.diff(pattern) > 0) / max(1, len(pattern) - 1)
    decreasing = np.sum(np.diff(pattern) < 0) / max(1, len(pattern) - 1)
    alternating = np.abs(np.sum(np.diff(np.sign(np.diff(pattern))))) / max(1, len(pattern) - 2)
    
    # Return structural feature vector
    return np.array([
        n_changes / max(1, len(pattern)),  # Normalized number of direction changes
        regularity,                         # Regularity of change points
        increasing,                         # Proportion of increasing intervals
        decreasing,                         # Proportion of decreasing intervals
        alternating,                        # Measure of alternating pattern
    ])

def one_shot_classify_coda(test_coda, reference_codas):
    """
    Classify a coda pattern using one-shot learning approach from Omniglot.
    
    Args:
        test_coda: ICI pattern to classify
        reference_codas: List of dictionary objects with 'label' and 'ici' keys
        
    Returns:
        Dictionary with classification result including best match label and score
    """
    best_score = 0
    best_match = {'label': 'unknown', 'score': 0}
    
    for coda in reference_codas:
        score = compare_coda_patterns(coda['ici'], test_coda)
        if score > best_score:
            best_score = score
            best_match = {'label': coda['label'], 'score': score}
    
    return best_match

def add_noise_to_pattern(pattern, noise_level):
    """
    Add random noise to a pattern for testing robustness.
    
    Args:
        pattern: ICI pattern
        noise_level: Amount of noise to add (0.0-1.0)
        
    Returns:
        Noisy pattern
    """
    noise = (np.random.rand(len(pattern)) - 0.5) * 2 * noise_level
    noisy_pattern = pattern * (1 + noise)
    
    # Ensure all values are positive
    noisy_pattern = np.maximum(noisy_pattern, 0.01)
    return noisy_pattern

def stretch_pattern(pattern, stretch_factor):
    """
    Stretch or compress a pattern by a factor for testing tempo invariance.
    
    Args:
        pattern: ICI pattern
        stretch_factor: Factor to stretch pattern (e.g., 0.8, 1.2)
        
    Returns:
        Stretched pattern
    """
    return pattern * stretch_factor

def visualize_coda_patterns(reference_codas):
    """
    Visualize coda patterns for comparison.
    
    Args:
        reference_codas: List of dictionary objects with 'label' and 'ici' keys
    """
    plt.figure(figsize=(12, 8))
    
    for i, coda in enumerate(reference_codas):
        # Compute cumulative sum to get click timing
        click_times = np.cumsum(np.concatenate(([0], coda['ici'])))
        
        # Plot pattern
        plt.subplot(len(reference_codas), 1, i+1)
        plt.stem(click_times, np.ones_like(click_times), basefmt=' ', 
                 label=coda['label'], linefmt='C{}:-'.format(i), 
                 markerfmt='C{}o'.format(i))
        plt.ylabel(coda['label'])
        plt.yticks([])
        
        if i == len(reference_codas)-1:
            plt.xlabel('Time (s)')
        
    plt.suptitle('Coda Pattern Visualization')
    plt.tight_layout()
    plt.savefig('coda_patterns.png')
    
def compute_similarity_matrix(reference_codas):
    """
    Compute and visualize similarity matrix between reference patterns.
    
    Args:
        reference_codas: List of dictionary objects with 'label' and 'ici' keys
        
    Returns:
        Similarity matrix
    """
    n = len(reference_codas)
    similarity_matrix = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            similarity = compare_coda_patterns(
                reference_codas[i]['ici'], 
                reference_codas[j]['ici']
            )
            similarity_matrix[i, j] = similarity
    
    # Visualize the matrix
    plt.figure(figsize=(10, 8))
    plt.imshow(similarity_matrix, cmap='viridis', interpolation='nearest')
    plt.colorbar(label='Similarity')
    
    # Add labels
    labels = [coda['label'] for coda in reference_codas]
    plt.xticks(range(n), labels, rotation=45)
    plt.yticks(range(n), labels)
    
    plt.title('Coda Pattern Similarity Matrix')
    plt.tight_layout()
    plt.savefig('similarity_matrix.png')
    
    return similarity_matrix

def integrate_with_coda_detector(audio_file, reference_codas, detection_params=None):
    """
    Integration function connecting Coda-detector's click detection
    with Omniglot's one-shot classification.
    
    This is a placeholder implementation - in a real integration,
    this would call into the Coda-detector's MATLAB functions via
    an API or subprocess call.
    
    Args:
        audio_file: Path to whale audio recording
        reference_codas: List of dictionary objects with 'label' and 'ici' keys
        detection_params: Parameters for the detector (optional)
        
    Returns:
        List of detected and classified codas
    """
    # Placeholder for actual integration
    # In real implementation, this would:
    # 1. Call Coda-detector's transient detection
    # 2. Extract click patterns and ICIs
    # 3. Apply one-shot classification to each detected pattern
    
    print(f"Integration function would process {audio_file}")
    print(f"Using {len(reference_codas)} reference patterns")
    
    # Return placeholder results
    detected_codas = [
        {
            'start_time': 1.2,
            'click_times': [1.2, 1.4, 1.6, 1.8],
            'ici_pattern': np.array([0.2, 0.2, 0.2]),
            'classification': 'Regular',
            'confidence': 0.95
        },
        {
            'start_time': 3.5,
            'click_times': [3.5, 3.6, 3.8, 4.1],
            'ici_pattern': np.array([0.1, 0.2, 0.3]),
            'classification': 'Progressive',
            'confidence': 0.87
        }
    ]
    
    return detected_codas

# Example usage
if __name__ == "__main__":
    print("Coda-detector and Omniglot integration functions")
    print("Import this module to use the integration functions")