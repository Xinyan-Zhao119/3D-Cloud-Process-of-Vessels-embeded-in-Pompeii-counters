import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from tkinter import Tk, filedialog

def analyze_fft():
    root = Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Select cylindrical body CSV file",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    if not file_path:
        print("No file selected.")
        return

    file_name = os.path.splitext(os.path.basename(file_path))[0]
    out_dir = os.path.dirname(file_path)

    data = pd.read_csv(file_path, skiprows=1, header=None, names=['Z', 'Distance'])
    z = data['Z'].to_numpy()
    d = data['Distance'].to_numpy()
    if len(d) < 4:
        print("Not enough samples.")
        return

    N = len(d)
    dz = float(z[1] - z[0])
    fft_vals = np.fft.fft(d)
    fft_freq = np.fft.fftfreq(N, d=dz)
    fft_amp = np.abs(fft_vals) / N

    pos = fft_freq > 0
    freqs = fft_freq[pos]
    amps = fft_amp[pos]

    dominant_freq = freqs[np.argmax(amps)]
    period = 1.0 / dominant_freq if dominant_freq != 0 else np.inf

    plt.figure(figsize=(20, 6))
    markerline, stemlines, baseline = plt.stem(freqs, amps, linefmt='b-', markerfmt='bo', basefmt=' ')
    plt.setp(markerline, markersize=2)

    plt.axvline(dominant_freq, linestyle='--', color='red',
                label=f"Dominant f ≈ {dominant_freq:.4f} (T ≈ {period:.1f})")
    plt.title(f"Fourier Spectrum — {file_name}")
    plt.xlabel("Frequency (1/height)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    save_path = os.path.join(out_dir, f"{file_name}_spectrum.jpeg")
    plt.savefig(save_path, dpi=300, format='jpeg')
    plt.show()

    print(f"\n=== File: {file_name} ===")
    print(f"Dominant frequency = {dominant_freq:.6f} (1/height units)")
    print(f"Corresponding period ≈ {period:.3f} height units")
    print(f"Saved figure: {save_path}")

if __name__ == "__main__":
    analyze_fft()
