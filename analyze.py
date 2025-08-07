import torch
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
from scipy.interpolate import interp1d

class FrequencyResponse:
    """
    Frequency response analyzer for aligned spectral tokens.
    
    Computes gain (response/reference) in dB and provides various visualization methods
    including density plots, scatter plots, and frequency-specific analysis.
    """
    
    def __init__(self, response: torch.Tensor, reference: torch.Tensor, frequencies: torch.Tensor, outlier_percentile: float = 0.025, eps: float = 1e-9):
        """
        Initialize frequency response analyzer.
        
        Args:
            response: Recorded audio tokens [time_steps, num_frequencies]
            reference: Original audio tokens [time_steps, num_frequencies]  
            frequencies: Frequency values in Hz [num_frequencies]
            outlier_percentile: Percentile for outlier clipping (0.025 = clip 2.5% extremes)
            eps: Small value to avoid division by zero and log(0)
        """
        assert response.ndim == reference.ndim == 2, "Response and reference must be 2D tensors"
        assert frequencies.ndim == 1, "Frequencies must be 1D tensor"
        assert response.size(0) == reference.size(0), "Response and reference must have same number of time steps"
        assert response.size(1) == reference.size(1) == frequencies.size(0), "Frequency dimension mismatch"
        assert 0 <= outlier_percentile < 0.5, "Outlier percentile must be in [0, 0.5)"
        
        self.response = response
        self.reference = reference
        self.frequencies = frequencies

        self.num_step = response.size(0)  # Number of time steps
        self.num_freq = response.size(1)  # Number of frequency bins
        
        # Compute gain in dB: 10 * log10(response/reference)
        # Using librosa's power_to_db for consistent dB conversion
        self.gain = torch.tensor(librosa.power_to_db((response + eps) / (reference + eps)), dtype=torch.float)

        # Clip outliers to improve visualization robustness
        # Remove extreme values that could be due to noise or alignment errors
        lower = torch.quantile(self.gain, outlier_percentile, dim=0)  # Lower bound per frequency
        upper = torch.quantile(self.gain, 1 - outlier_percentile, dim=0)  # Upper bound per frequency
        self.gain = torch.clamp(self.gain, lower, upper)

    def _aggregate(self, method: str) -> torch.Tensor:
        """
        Aggregate gain values across time steps using specified method.
        
        Args:
            method: Aggregation method ('mean', 'median', 'min', 'max', 'rms')
            
        Returns:
            Aggregated gain values [num_frequencies]
        """
        match method:
            case 'mean':
                y = self.gain.mean(dim=0)
            case 'median':
                y = self.gain.median(dim=0).values  # Fixed: .median() returns (values, indices)
            case 'min':
                y = self.gain.min(dim=0).values  # Fixed: .min() returns (values, indices)
            case 'max':
                y = self.gain.max(dim=0).values  # Fixed: .max() returns (values, indices)
            case 'rms':
                y = torch.mean(self.gain**2, dim=0).sqrt()
            case _:
                raise NotImplementedError(f"Aggregation method '{method}' is not implemented")
        return y

    def curve(self, aggr_method: str = "mean") -> tuple[plt.Figure, plt.Axes]:
        """
        Plot traditional frequency response curve using specified aggregation.
        
        Args:
            aggr_method: Method to aggregate across time steps
            
        Returns:
            (figure, axes) tuple for the plot
        """
        x = self.frequencies
        y = self._aggregate(aggr_method)
        
        fig, ax = plt.subplots(1, 1)
        ax.set_xscale("log")
        ax.grid(True)
        sns.lineplot(x=x, y=y, ax=ax)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("SPL Gain (dB)")
        ax.set_title("Frequency Response Curve")
        fig.tight_layout()

        return fig, ax

    def density(self) -> tuple[plt.Figure, plt.Axes]:
        """
        Create density plot showing frequency response distribution.
        
        Darker blue regions indicate more consistent measurements at that frequency-gain combination.
        This reveals both the typical response and its variability across time.
        
        Returns:
            (figure, axes) tuple for the density plot
        """
        # Flatten data: repeat frequencies for each time step
        x = torch.stack([self.frequencies] * self.num_step).flatten()
        y = self.gain.flatten()

        fig, ax = plt.subplots(1, 1)
        ax.set_xscale("log")
        ax.grid(True, zorder=1)  # Grid behind density plot
        sns.kdeplot(x=x, y=y, cmap="Blues", fill=True, levels=10, alpha=0.8, zorder=2, ax=ax)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("SPL Gain (dB)")
        ax.set_title("Frequency Response Density")
        fig.tight_layout()

        return fig, ax
    
    def scatter(self) -> tuple[plt.Figure, plt.Axes]:
        """
        Create scatter plot of all frequency-gain measurements.
        
        Shows raw data points without density smoothing. Useful for identifying
        outliers and sparse regions.
        
        Returns:
            (figure, axes) tuple for the scatter plot
        """
        # Flatten data: repeat frequencies for each time step  
        x = torch.stack([self.frequencies] * self.num_step).flatten()
        y = self.gain.flatten()

        fig, ax = plt.subplots(1, 1)
        ax.set_xscale("log")
        ax.grid(True)
        sns.scatterplot(x=x, y=y, s=4, ax=ax)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("SPL Gain (dB)")
        ax.set_title("Frequency Response Scatter")
        fig.tight_layout()

        return fig, ax
        
    def frequency(self, freq: float) -> tuple[plt.Figure, plt.Axes]:
        """
        Analyze linearity at a specific frequency by plotting response vs reference levels.
        
        Creates a log-log scatter plot of reference power vs response power at the given frequency.
        Perfect linear behavior would show a straight line with slope = 1.
        
        Args:
            freq: Target frequency in Hz (will be interpolated if not exactly in frequency grid)
            
        Returns:
            (figure, axes) tuple for the linearity analysis plot
        """
        # Interpolate to get values at the exact requested frequency
        # Note: interpolates across frequency dimension for each time step
        res_int = interp1d(
            self.frequencies, 
            self.response.T,
            kind='cubic',
            axis=0  # Interpolate along frequency axis
        )
        ref_int = interp1d(
            self.frequencies, 
            self.reference.T,
            kind='cubic',
            axis=0  # Interpolate along frequency axis
        )
        
        # Get interpolated values at target frequency
        x = ref_int(freq)  # Reference power values across time [num_step]
        y = res_int(freq)  # Response power values across time [num_step]

        fig, ax = plt.subplots(1, 1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True)
        sns.scatterplot(x=x, y=y, s=4, ax=ax)
        
        # Add perfect linear response line (y = x) for reference
        min_val = min(float(x.min()), float(y.min()))
        max_val = max(float(x.max()), float(y.max()))
        ax.plot([min_val, max_val], [min_val, max_val], linestyle='dashed', color="grey", alpha=0.2, label='Perfect Linear Response')
        ax.legend()
        
        ax.set_xlabel("Reference Power")
        ax.set_ylabel("Response Power")
        ax.set_title(f"Linearity Analysis at {freq:.1f} Hz")
        fig.tight_layout()

        return fig, ax
