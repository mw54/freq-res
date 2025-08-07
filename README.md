# In-Situ Speaker Frequency Response Analyzer

A minimal tool for measuring speaker frequency response in real listening environments without specialized equipment or controlled acoustic conditions.

## Highlights

- **No specialized equipment required** - Just play music and record with your phone/microphone
- **Real-world conditions** - Measure your speakers in your actual listening room
- **Handles timing mismatches** - Robust to recording delays, pauses, and interruptions  
- **Multiple visualizations** - Traditional curves, density plots, and linearity analysis
- **Open source and free** - No expensive acoustic measurement tools needed

## How It Works

### Core Principle

Traditional frequency response measurement requires:
1. Controlled acoustic environment (anechoic chamber)
2. Calibrated microphones and amplifiers  
3. Perfect timing synchronization
4. Specialized test signals

Our approach eliminates these requirements by using **global sequence alignment** from bioinformatics:

```
Original Audio → [Spectral Tokens] ──┐
                                     ├─→ Alignment → Frequency Response
Recorded Audio → [Spectral Tokens] ──┘
```

### Spectral-Temporal Alignment

1. **Tokenization**: Convert audio to spectral-temporal "tokens" (time-frequency bins)
2. **Alignment**: Use Needleman-Wunsch algorithm to match corresponding segments
3. **Analysis**: Compare aligned segments to compute frequency response

This handles real-world challenges:
- **Timing drift**: Recording doesn't start/stop perfectly with playback
- **Room acoustics**: Reflections and reverb modify the signal
- **Equipment variations**: Different playback/recording sample rates
- **Interruptions**: Pauses, dropouts, or background noise

### Technical Details

- **Fisher-transformed cosine similarity** for robust spectral matching
- **Logarithmic frequency binning** matching human auditory perception  
- **Outlier clipping** to handle alignment errors and noise
- **Multiple aggregation methods** (mean, median, RMS) for robust analysis

## Installation

### Requirements

- Python 3.8+
- PyTorch
- torchaudio  
- matplotlib
- seaborn
- librosa
- scipy

### Setup

```bash
# Clone the repository
git clone https://github.com/mw54/freq-res.git
cd freq-res

# Install dependencies
pip install torch torchaudio matplotlib seaborn librosa scipy

# Test installation
python main.py --help
```

## Usage

### Basic Usage

1. **Play music** through your speaker system
2. **Record simultaneously** using your phone/microphone in the listening position
3. **Run analysis**:

```bash
python main.py \
    --reference original_song.wav \
    --response recorded_song.wav \
    --output results/
```

### Recording Tips

- **Use full-range music** - Classical, jazz, or well-produced pop work well
- **Record 30-60 seconds** - Longer provides more data, but isn't necessary
- **Position microphone** at your normal listening position
- **Minimize background noise** - But perfect silence isn't required
- **Any file format** - MP3, WAV, FLAC all work

### Advanced Options

```bash
python main.py \
    --reference original.wav \
    --response recorded.wav \
    --output results/ \
    --temporal-resolution 0.05 \      # 50ms time bins (default: 100ms)
    --spectral-resolution 2.0 \       # 2Hz frequency resolution (default: 2Hz)  
    --minimum-frequency 20 \          # Analysis range start (default: 20Hz)
    --maximum-frequency 20000 \       # Analysis range end (default: 20kHz)
    --num-bins 200 \                  # Frequency bins (default: 256)
    --aggregation-method median       # How to combine measurements (default: median)
```

### Parameter Guide

| Parameter               | Description               | Typical Values |
| ----------------------- | ------------------------- | -------------- |
| `temporal-resolution`   | Time window size          | 0.05-0.2s      |
| `spectral-resolution`   | Frequency precision       | 1-10 Hz        |
| `minimum-frequency`     | Low frequency limit       | 20-50 Hz       |
| `maximum-frequency`     | High frequency limit      | 10-20 kHz      |
| `num-bins`              | Frequency analysis points | 50-500         |
| `alignment-sensitivity` | Matching strictness       | 0.5-2.0        |

## Understanding Results

The analysis generates several visualizations:

### 1. Frequency Response Curve (`curve.png`)
Traditional frequency response showing gain vs frequency. Shows overall tonal balance of your system.

### 2. Response Density Plot (`density.png`) 
**Most informative visualization** - Shows measurement consistency:
- **Dark blue regions**: Consistent, reliable measurements
- **Light blue regions**: Variable or sparse data  
- **White regions**: No reliable measurements

### 3. Scatter Plot (`scatter.png`)
Raw measurement points without smoothing. Useful for identifying problem frequencies.

### 4. Audio Processing (`response_audio.png`, `reference_audio.png`)
Waveforms and spectrograms of input files for verification.

### 5. Token Visualization (`response_tokens.png`, `reference_tokens.png`)  
Spectral-temporal tokens used for alignment.

### 6. Alignment Visualization (`alignment.png`)
Shows how well the algorithm matched the audio segments.

## Example Workflow

1. **Choose test music**:
   ```
   # Good choices: orchestral music, well-recorded vocals, pink noise
   # Avoid: heavily compressed music, pure tones, silence
   ```

2. **Set up recording**:
   ```
   # Place microphone at listening position
   # Start recording app on phone
   # Play music through speakers  
   # Record 30-60 seconds
   # Stop both simultaneously (timing doesn't need to be perfect)
   ```

3. **Run analysis**:
   ```bash
   python main.py \
       --reference downloaded_song.flac \
       --response phone_recording.m4a \
       --output my_speakers/
   ```

4. **Interpret results**:
   - Check `density.png` for overall response and reliability
   - Look for peaks/dips in `curve.png` 
   - Verify good alignment in `alignment.png`

## Troubleshooting

### Poor Alignment
- **Symptoms**: Noisy frequency response, sparse density plot
- **Solutions**: 
  - Use longer recordings
  - Reduce background noise
  - Try different music (more spectral content)
  - Adjust `alignment-sensitivity`

### Limited Frequency Range  
- **Symptoms**: White regions in density plot
- **Solutions**:
  - Use music with more frequency content
  - Check speaker placement and room acoustics
  - Verify microphone frequency response

### Inconsistent Results
- **Symptoms**: Very wide scatter, light density regions
- **Solutions**:
  - Improve recording signal-to-noise ratio
  - Use multiple recordings and compare
  - Adjust `outlier-percentile` parameter

## License

MIT License - Feel free to use, modify, and distribute.
