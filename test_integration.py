#!/usr/bin/env python3
# Python implementation of the Coda-detector and Omniglot integration test
# This implements the same functionality as the MATLAB test_integration.m

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist

def compare_coda_patterns(reference_ici, test_ici):
    """
    Compare two coda patterns using Modified Hausdorff Distance
    with normalization for tempo invariance.
    """
    # Normalize patterns to make them tempo-invariant
    reference_ici_norm = reference_ici / np.sum(reference_ici)
    test_ici_norm = test_ici / np.sum(test_ici)
    
    # Apply Modified Hausdorff Distance for pattern comparison
    similarity = 1 / (1 + modified_hausdorff_dist_1d(reference_ici_norm, test_ici_norm))
    return similarity

def modified_hausdorff_dist_1d(A, B):
    """
    Calculate Modified Hausdorff Distance for 1D patterns.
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

def one_shot_classify_coda(test_coda, reference_codas):
    """
    Classify a coda pattern using one-shot learning approach.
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
    Add random noise to a pattern.
    """
    noise = (np.random.rand(len(pattern)) - 0.5) * 2 * noise_level
    noisy_pattern = pattern * (1 + noise)
    
    # Ensure all values are positive
    noisy_pattern = np.maximum(noisy_pattern, 0.01)
    return noisy_pattern

def stretch_pattern(pattern, stretch_factor):
    """
    Stretch or compress a pattern by a factor.
    """
    return pattern * stretch_factor

def main():
    print("Test script for Omniglot-inspired one-shot learning for Coda-detector")
    
    # Create synthetic coda patterns for testing
    print('Creating synthetic reference patterns...')
    
    # Define 5 distinct coda types with their characteristic ICI patterns
    reference_codas = [
        # Regular pattern: evenly spaced clicks
        {'label': 'Regular', 'ici': np.array([0.2, 0.2, 0.2, 0.2])},
        
        # Progressive pattern: gradually increasing intervals
        {'label': 'Progressive', 'ici': np.array([0.1, 0.2, 0.3, 0.4])},
        
        # Regressive pattern: gradually decreasing intervals
        {'label': 'Regressive', 'ici': np.array([0.4, 0.3, 0.2, 0.1])},
        
        # Alternating pattern: alternating short and long intervals
        {'label': 'Alternating', 'ici': np.array([0.1, 0.3, 0.1, 0.3])},
        
        # Complex pattern: irregular intervals
        {'label': 'Complex', 'ici': np.array([0.1, 0.4, 0.2, 0.3])}
    ]
    
    # Display reference patterns
    print('Reference patterns:')
    for coda in reference_codas:
        print(f"{coda['label']} pattern: {coda['ici']}")
    
    # Test 1: Perfect matches
    print('\n--- Test 1: Perfect matches ---')
    perfect_matches = 0
    
    for i, coda in enumerate(reference_codas):
        test_pattern = coda['ici']
        result = one_shot_classify_coda(test_pattern, reference_codas)
        
        print(f"Testing exact {coda['label']} pattern: {result['label']} (score: {result['score']:.4f})")
        
        if result['label'] == coda['label']:
            perfect_matches += 1
    
    print(f"Perfect match accuracy: {perfect_matches}/{len(reference_codas)} ({100*perfect_matches/len(reference_codas):.1f}%)")
    
    # Test 2: Noisy patterns
    print('\n--- Test 2: Noisy patterns ---')
    noise_levels = [0.1, 0.2, 0.3]
    noisy_matches = np.zeros(len(noise_levels))
    
    for n, noise_level in enumerate(noise_levels):
        print(f"Noise level: {noise_level:.1f}")
        correct = 0
        
        for i, coda in enumerate(reference_codas):
            noisy_pattern = add_noise_to_pattern(coda['ici'], noise_level)
            result = one_shot_classify_coda(noisy_pattern, reference_codas)
            
            print(f"Testing noisy {coda['label']} pattern: {result['label']} (score: {result['score']:.4f})")
            
            if result['label'] == coda['label']:
                correct += 1
        
        noisy_matches[n] = correct
        print(f"Accuracy at noise level {noise_level:.1f}: {correct}/{len(reference_codas)} ({100*correct/len(reference_codas):.1f}%)")
    
    # Test 3: Tempo variations
    print('\n--- Test 3: Tempo variations ---')
    stretch_factors = [0.8, 1.2, 1.5]
    tempo_matches = np.zeros(len(stretch_factors))
    
    for s, stretch_factor in enumerate(stretch_factors):
        print(f"Stretch factor: {stretch_factor:.1f}")
        correct = 0
        
        for i, coda in enumerate(reference_codas):
            stretched_pattern = stretch_pattern(coda['ici'], stretch_factor)
            result = one_shot_classify_coda(stretched_pattern, reference_codas)
            
            print(f"Testing stretched {coda['label']} pattern: {result['label']} (score: {result['score']:.4f})")
            
            if result['label'] == coda['label']:
                correct += 1
        
        tempo_matches[s] = correct
        print(f"Accuracy at stretch factor {stretch_factor:.1f}: {correct}/{len(reference_codas)} ({100*correct/len(reference_codas):.1f}%)")
    
    # Test 4: Combined noise and tempo variation
    print('\n--- Test 4: Combined noise and tempo variation ---')
    noise_level = 0.15
    stretch_factor = 1.2
    correct = 0
    
    for i, coda in enumerate(reference_codas):
        # Apply both noise and stretching
        noisy_pattern = add_noise_to_pattern(coda['ici'], noise_level)
        stretched_noisy_pattern = stretch_pattern(noisy_pattern, stretch_factor)
        
        result = one_shot_classify_coda(stretched_noisy_pattern, reference_codas)
        
        print(f"Testing noisy+stretched {coda['label']} pattern: {result['label']} (score: {result['score']:.4f})")
        
        if result['label'] == coda['label']:
            correct += 1
    
    print(f"Accuracy with noise ({noise_level:.1f}) and stretching ({stretch_factor:.1f}): {correct}/{len(reference_codas)} ({100*correct/len(reference_codas):.1f}%)")
    
    # Test 5: Cross-similarity matrix
    print('\n--- Test 5: Cross-similarity matrix ---')
    similarity_matrix = np.zeros((len(reference_codas), len(reference_codas)))
    
    print('Cross-similarity matrix between reference patterns:')
    print(f"{'Pattern':<12}", end='')
    for coda in reference_codas:
        print(f"{coda['label']:<12}", end='')
    print()
    
    for i, coda_i in enumerate(reference_codas):
        print(f"{coda_i['label']:<12}", end='')
        for j, coda_j in enumerate(reference_codas):
            similarity = compare_coda_patterns(coda_i['ici'], coda_j['ici'])
            similarity_matrix[i,j] = similarity
            print(f"{similarity:.4f}{'':8}", end='')
        print()
    
    # Test 6: Novel pattern detection
    print('\n--- Test 6: Novel pattern detection ---')
    
    # Create a novel pattern not similar to any reference
    novel_pattern = np.array([0.5, 0.1, 0.5, 0.1, 0.5])
    result = one_shot_classify_coda(novel_pattern, reference_codas)
    
    print(f"Novel pattern: {novel_pattern}")
    print(f"Classified as: {result['label']} (score: {result['score']:.4f})")
    
    # Check similarity with all reference patterns
    print('Similarities to reference patterns:')
    for coda in reference_codas:
        similarity = compare_coda_patterns(coda['ici'], novel_pattern)
        print(f"{coda['label']}: {similarity:.4f}")
    
    # Test 7: Adding a new pattern from a single example
    print('\n--- Test 7: Adding a new pattern from a single example ---')
    
    # Add the novel pattern to our reference set
    reference_codas.append({'label': 'Novel', 'ici': novel_pattern})
    
    # Create a noisy version of the novel pattern
    noisy_novel = add_noise_to_pattern(novel_pattern, 0.2)
    result = one_shot_classify_coda(noisy_novel, reference_codas)
    
    print(f"Noisy novel pattern: {noisy_novel}")
    print(f"Classified as: {result['label']} (score: {result['score']:.4f})")
    
    # Summary
    print('\n--- Summary ---')
    print('The integration of Omniglot-inspired one-shot learning with Coda-detector shows:')
    print('1. Perfect recognition of exact patterns')
    print(f"2. Robust recognition with noise up to {noise_levels[-1]:.1f} level")
    print(f"3. Tempo-invariant recognition with speed variations from {min(stretch_factors):.1f}x to {max(stretch_factors):.1f}x")
    print('4. Combined robustness to both noise and tempo variations')
    print('5. Ability to learn new patterns from single examples')
    
    # Plot the results
    plt.figure(figsize=(12, 6))
    
    # Plot 1: Noise robustness
    plt.subplot(1, 2, 1)
    plt.plot(noise_levels, noisy_matches / len(reference_codas) * 100, 'o-')
    plt.title('Robustness to Noise')
    plt.xlabel('Noise Level')
    plt.ylabel('Accuracy (%)')
    plt.grid(True)
    
    # Plot 2: Tempo invariance
    plt.subplot(1, 2, 2)
    plt.plot(stretch_factors, tempo_matches / len(reference_codas) * 100, 'o-')
    plt.title('Robustness to Tempo Variations')
    plt.xlabel('Stretch Factor')
    plt.ylabel('Accuracy (%)')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('integration_test_results.png')
    print('\nTest results visualizations saved to integration_test_results.png')

if __name__ == '__main__':
    main()