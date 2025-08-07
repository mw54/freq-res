#!/usr/bin/env python3
"""
Frequency Response Analysis Utility

Analyzes in-situ speaker frequency response by comparing original and recorded audio clips.
Uses global sequence alignment to handle timing mismatches and provides multiple visualization methods.
"""

import argparse
import audio
import align
import analyze


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Frequency Response Analysis Utility")
    
    # Required arguments
    parser.add_argument("--response", "-s", type=str, required=True, 
                       help="Path to response (recorded) audio clip")
    parser.add_argument("--reference", "-f", type=str, required=True,
                       help="Path to reference (original) audio clip") 
    parser.add_argument("--output", "-o", type=str, required=True,
                       help="Output directory for generated plots")
    
    # Audio processing parameters
    parser.add_argument("--spectral-resolution", "-p", type=float, default=2.0,
                       help="Spectral resolution in Hz (default: 2.0)")
    parser.add_argument("--temporal-resolution", "-t", type=float, default=0.1,
                       help="Temporal resolution in seconds (default: 0.1)")
    parser.add_argument("--maximum-frequency", "-a", type=float, default=20000,
                       help="Maximum analysis frequency in Hz (default: 20000)")
    parser.add_argument("--minimum-frequency", "-i", type=float, default=20,
                       help="Minimum analysis frequency in Hz (default: 20)")
    parser.add_argument("--num-bins", "-b", type=int, default=256,
                       help="Number of logarithmic frequency bins (default: 100)")
    
    # Alignment parameters  
    parser.add_argument("--alignment-sensitivity", "-n", type=float, default=1.0,
                       help="Alignment sensitivity factor (default: 1.0)")
    parser.add_argument("--gap-penalty", "-g", type=float, default=-1.0,
                       help="Gap penalty for alignment (default: -1.0)")
    
    # Analysis parameters
    parser.add_argument("--outlier-percentile", "-l", type=float, default=0.025,
                       help="Percentile for outlier clipping (default: 0.025)")
    parser.add_argument("--aggregation-method", "-r", type=str, default="median",
                       choices=['mean', 'median', 'min', 'max', 'rms'],
                       help="Method for aggregating frequency response (default: median)")
    
    return parser.parse_args()


def process_audio(args):
    """Process audio files into spectral-temporal tokens."""
    print("Processing audio files...")
    
    # Initialize audio processing components
    transformer = audio.Transformer(
        spec_res=args.spectral_resolution,
        temp_res=args.temporal_resolution, 
        max_freq=args.maximum_frequency
    )
    tokenizer = audio.Tokenizer(
        min_freq=args.minimum_frequency,
        max_freq=args.maximum_frequency, 
        num_bins=args.num_bins
    )
    
    # Process response (recorded) audio
    response_spec, (fig, axes) = transformer(args.response, visualize=True)
    fig.set_size_inches(10, 5)
    fig.savefig(f"{args.output}/response_audio.png", dpi=300, bbox_inches='tight')
    
    # Process reference (original) audio  
    reference_spec, (fig, axes) = transformer(args.reference, visualize=True)
    fig.set_size_inches(10, 5)
    fig.savefig(f"{args.output}/reference_audio.png", dpi=300, bbox_inches='tight')
    
    # Convert spectrograms to tokens
    response_tokens, (fig, ax) = tokenizer(response_spec, transformer.freqs, visualize=True)
    fig.set_size_inches(10, 5)
    fig.savefig(f"{args.output}/response_tokens.png", dpi=300, bbox_inches='tight')
    
    reference_tokens, (fig, ax) = tokenizer(reference_spec, transformer.freqs, visualize=True)
    fig.set_size_inches(10, 5)
    fig.savefig(f"{args.output}/reference_tokens.png", dpi=300, bbox_inches='tight')
    
    return response_tokens, reference_tokens, tokenizer.freqs


def perform_alignment(response_tokens, reference_tokens, args):
    """Align response and reference token sequences."""
    print("Performing sequence alignment...")
    
    # Initialize and run alignment
    aligner = align.NeedlemanWunsch(
        response=response_tokens,
        reference=reference_tokens, 
        sensitivity=args.alignment_sensitivity,
        gap=args.gap_penalty
    )
    aligner.align()
    
    # Visualize alignment of clips
    fig, ax = aligner.visualize()
    fig.set_size_inches(10, 5)
    fig.savefig(f"{args.output}/alignment.png", dpi=300, bbox_inches='tight')

    
    # Extract aligned indices and select corresponding tokens
    indices = aligner.backtrack()  # Only matched pairs
    aligned_response = response_tokens[indices[:, 0]]
    aligned_reference = reference_tokens[indices[:, 1]]
    
    print(f"Aligned {len(indices)} token pairs")
    return aligned_response, aligned_reference


def analyze_frequency_response(response_tokens, reference_tokens, frequencies, args):
    """Analyze and visualize frequency response."""
    print("Analyzing frequency response...")
    
    # Initialize analyzer
    analyzer = analyze.FrequencyResponse(
        response=response_tokens,
        reference=reference_tokens,
        frequencies=frequencies,
        outlier_percentile=args.outlier_percentile
    )
    
    # Generate visualizations
    print("Generating frequency response curve...")
    fig, ax = analyzer.curve(args.aggregation_method)
    fig.set_size_inches(10, 5)
    fig.savefig(f"{args.output}/curve.png", dpi=300, bbox_inches='tight')

    print("Generating density plot...")
    fig, ax = analyzer.density()
    fig.set_size_inches(10, 5)
    fig.savefig(f"{args.output}/density.png", dpi=300, bbox_inches='tight')

    print("Generating scatter plot...")
    fig, ax = analyzer.scatter()
    fig.set_size_inches(10, 5)
    fig.savefig(f"{args.output}/scatter.png", dpi=300, bbox_inches='tight')

    return analyzer


def main():
    """Main analysis pipeline."""
    args = parse_arguments()
    
    print("Starting frequency response analysis...")
    print(f"Response: {args.response}")
    print(f"Reference: {args.reference}")
    print(f"Output directory: {args.output}")
    
    # Process audio files
    response_tokens, reference_tokens, frequencies = process_audio(args)
    
    # Align token sequences
    aligned_response, aligned_reference = perform_alignment(response_tokens, reference_tokens, args)
    
    # Analyze frequency response
    analyzer = analyze_frequency_response(aligned_response, aligned_reference, frequencies, args)
    
    print("Analysis complete! Check output directory for results.")


if __name__ == "__main__":
    main()
