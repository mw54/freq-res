import torch
import torchaudio
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import plot

class Transformer:
    """Audio spectrogram transformer with configurable resolution parameters."""
    
    def __init__(self, spec_res: float = 2.0, temp_res: float = 0.1, max_freq: float = 20000):
        """
        Initialize transformer with spectral and temporal resolution.
        
        Args:
            spec_res: Spectral resolution in Hz
            temp_res: Temporal resolution in seconds  
            max_freq: Maximum frequency in Hz
        """
        self.temp_res = temp_res
        self.spec_res = spec_res
        self.sample_rate = max_freq * 2
        
        # Precompute frequency bins
        self.freqs = torch.arange(0, max_freq + 1, spec_res, dtype=torch.float)
        
        # Initialize spectrogram transform with optimized parameters
        self.transformer = torchaudio.transforms.Spectrogram(
            n_fft=int(2 * max_freq / spec_res),
            win_length=int(2 * temp_res * self.sample_rate),
            hop_length=int(temp_res * self.sample_rate),
            power=2.0  # Power spectrogram by default
        )

    def __call__(self, path: str, visualize: bool = False) -> (tuple[torch.Tensor, tuple[plt.Figure, plt.Axes]] | torch.Tensor):
        """
        Transform audio file to spectrogram.
        
        Args:
            path: Path to audio file
            visualize: If True, return plots alongside spectrogram
            
        Returns:
            Spectrogram tensor, or (spectrogram, (fig, axes)) if visualize=True
        """
        # Load audio
        waveform, sample_rate = torchaudio.load(path)
        
        # Convert to mono
        waveform = waveform.mean(dim=0)
        
        # Resample the waveform
        resampler = torchaudio.transforms.Resample(
            orig_freq=sample_rate, 
            new_freq=self.sample_rate
        )
        waveform = resampler(waveform)
        
        # Compute spectrogram
        spectrogram = self.transformer(waveform)
        
        if visualize:
            fig, axes = plt.subplots(2, 1)
            plot.waveform(waveform, self.sample_rate, axes[0])
            plot.spectrogram(spectrogram, self.freqs, self.temp_res, axes[1])
            fig.tight_layout()
            return spectrogram, (fig, axes)
        else:
            return spectrogram


class Tokenizer:
    """Logarithmically-spaced frequency tokenizer for spectrograms."""
    
    def __init__(self, min_freq: float, max_freq: float, num_bins: int):
        """
        Initialize tokenizer with logarithmic frequency binning.
        
        Args:
            min_freq: Minimum frequency in Hz
            max_freq: Maximum frequency in Hz
            num_bins: Number of frequency bins
        """
        assert min_freq > 0, "Minimum frequency must be positive for log spacing"
        assert max_freq > min_freq, "Maximum frequency must exceed minimum"
        assert num_bins > 1, "Number of bins must be greater than 1"
        
        # Precompute logarithmic frequency bins
        self.freqs = torch.logspace(
            torch.log10(torch.tensor(min_freq, dtype=torch.float)),
            torch.log10(torch.tensor(max_freq, dtype=torch.float)),
            num_bins,
            dtype=torch.float
        )
    
    def __call__(self, spectrogram: torch.Tensor, frequencies: torch.Tensor, visualize: bool = False) -> (tuple[torch.Tensor, tuple[plt.Figure, plt.Axes]] | torch.Tensor):
        """
        Tokenize spectrogram using logarithmic frequency binning.
        
        Args:
            spectrogram: Input spectrogram tensor (freq x time)
            frequencies: Frequency values corresponding to spectrogram bins
            visualize: If True, return plots alongside tokens
            
        Returns:
            Token tensor, or (tokens, (fig, ax)) if visualize=True
        """
        assert spectrogram.ndim == 2, "Spectrogram must be 2D (freq x time)"
        assert frequencies.size(0) == spectrogram.size(0), "Frequency dimension mismatch"
        
        # Interpolate to logarithmic frequency scale
        # Note: interp1d expects (n_samples, n_features) so we transpose
        interpolator = interp1d(
            frequencies, 
            spectrogram.T, 
            kind='cubic'
        )
        
        # Apply interpolation and convert back to tensor
        tokens = torch.tensor(
            interpolator(torch.clamp(self.freqs, frequencies.min(), frequencies.max())), 
            dtype=torch.float
        )
        
        if visualize:
            fig, ax = plt.subplots(1, 1)
            plot.tokens(tokens, ax)
            fig.tight_layout()
            return tokens, (fig, ax)
        else:
            return tokens


# Example usage
if __name__ == "__main__":
    # Initialize transformer and tokenizer
    transformer = Transformer()
    tokenizer = Tokenizer(min_freq=20, max_freq=2000, num_bins=100)

    # Transform to spectrogram
    spectrogram = transformer("audio.wav")
    print(f"Spectrogram shape: {spectrogram.shape}")
    
    # Tokenize
    tokens = tokenizer(spectrogram, transformer.freqs)  
    print(f"Token shape: {tokens.shape}")
