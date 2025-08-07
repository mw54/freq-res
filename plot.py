"""
Plotting utility functions for audio analysis visualization.

This module provides standardized plotting functions for different stages
of the frequency response analysis pipeline, from raw waveforms to 
alignment visualizations.
"""

import torch
import matplotlib.pyplot as plt
import librosa

def waveform(waveform: torch.Tensor, sample_rate: float, ax: plt.Axes):
    """
    Plot audio waveform in time domain.
    
    Creates a standard time-domain plot showing amplitude variations
    over time. Useful for verifying audio loading and identifying
    obvious issues like clipping or silence.
    
    Args:
        waveform: 1D audio tensor [samples]
        sample_rate: Audio sample rate in Hz
        ax: Matplotlib axes object to plot on
    """
    # Create time axis in seconds
    time_axis = torch.arange(0, waveform.size(0)) / sample_rate
    ax.plot(time_axis, waveform, linewidth=1)
    ax.grid(True)
    ax.margins(0)  # Remove default padding
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Waveform")

def spectrogram(spectrogram: torch.Tensor, frequencies: torch.Tensor, temp_res: float, ax: plt.Axes):
    """
    Plot power spectrogram as time-frequency heatmap.
    
    Visualizes the spectral content evolution over time using a color-coded
    intensity map. Frequencies are on y-axis, time on x-axis, with power
    represented by color intensity in dB scale.
    
    Args:
        spectrogram: 2D spectrogram tensor [freq_bins, time_frames]  
        frequencies: Frequency values for y-axis [freq_bins]
        temp_res: Temporal resolution (time per frame) in seconds
        ax: Matplotlib axes object to plot on
    """
    # Define plot extent: [x_min, x_max, y_min, y_max]
    extent = [0, spectrogram.size(1) * temp_res, frequencies.min(), frequencies.max()]
    
    # Convert power to dB and plot as image
    ax.imshow(librosa.power_to_db(spectrogram), cmap="Blues", origin="lower", 
              aspect="auto", interpolation="bilinear", extent=extent)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("Spectrogram")

def tokens(tokens: torch.Tensor, ax: plt.Axes):
    """
    Visualize spectral-temporal tokens as feature matrix.
    
    Shows the tokenized representation used for sequence alignment.
    Each row represents a frequency bin, each column a time step,
    with log-scaled intensity values indicating spectral energy.
    
    Args:
        tokens: 2D token matrix [time_steps, freq_features]
        ax: Matplotlib axes object to plot on
    """
    # Transpose to get frequency on y-axis, time on x-axis
    # Use log10 scaling for better visualization of dynamic range
    im = ax.imshow(torch.log10(tokens.T), cmap="Blues", origin="lower", 
                   aspect="auto", interpolation="nearest")
    
    # Add colorbar to show log scale mapping
    plt.colorbar(im, label=r"$\log_{10}(x)$")
    ax.set_xlabel("Length")
    ax.set_ylabel("Features")
    ax.set_title("Tokens")

def power(power: torch.Tensor, colors: list[str], title: str, ax: plt.Axes):
    """
    Plot power profile with color-coded alignment information.
    
    Creates a bar chart showing total spectral power over time, with
    bars colored to indicate alignment status (blue for matches, 
    grey for gaps). Used to visualize sequence alignment quality.
    
    Args:
        power: 1D tensor of power values [time_steps]
        colors: List of color strings for each bar (same length as power)
        title: Plot title string
        ax: Matplotlib axes object to plot on
    """
    # Create discrete time step axis
    token_axis = torch.arange(0, power.size(0))
    
    # Use log scale for power to handle wide dynamic range
    ax.set_yscale("log")
    
    # Create bar chart with custom colors
    # zorder=2 ensures bars appear above grid lines
    ax.bar(token_axis, power, color=colors, width=1.0, zorder=2)
    
    # Add grid behind bars (zorder=1)
    ax.grid(True, zorder=1)
    ax.margins(0)  # Remove default padding
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Power")
    ax.set_title(title)
