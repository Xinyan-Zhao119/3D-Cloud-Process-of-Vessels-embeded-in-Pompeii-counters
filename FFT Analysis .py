import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from tkinter import Tk, filedialog

# ====== Config ======
NORMALIZE = True       
SMOOTH_DIV = 50        

def moving_average(x, w):
    w = max(5, int(w))
    if w % 2 == 0:
        w += 1
    kernel = np.ones(w, dtype=float) / w
    return np.convolve(x, kernel, mode='same')

def try_savgol(y, win, poly=3):
    try:
        from scipy.signal import savgol_filter
        win = int(win)
        if win % 2 == 0:
            win += 1
        win = max(win, poly + 2 if (poly + 2) % 2 == 1 else poly + 3)
        return savgol_filter(y, window_length=win, polyorder=poly), True
    except Exception:
        return moving_average(y, win), False

def compute_spectrum(z, d):
    N = len(d)
    dz = float(z[1] - z[0])
    F = np.fft.fft(d)
    freqs_all = np.fft.fftfreq(N, d=dz)
    amps_all = np.abs(F) / N
    pos = freqs_all > 0
    freqs = freqs_all[pos]
    amps  = amps_all[pos]
    if len(amps) == 0:
        return np.array([]), np.array([]), np.nan, np.inf
    dom_f = freqs[np.argmax(amps)]
    period = 1.0/dom_f if dom_f != 0 else np.inf
    return freqs, amps, dom_f, period

def analyze_fft_multi():

    root = Tk()
    root.withdraw()
    file_paths = filedialog.askopenfilenames(
        title="Select one or more cylindrical body CSV files",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    if not file_paths:
        print("No file selected.")
        return


    out_dir = os.path.dirname(file_paths[0])

    plt.figure(figsize=(22, 7))
    used_sg_any = False
    legends = []

    for path in file_paths:
        file_name = os.path.splitext(os.path.basename(path))[0]

        df = pd.read_csv(path, skiprows=1, header=None, names=['Z', 'Distance'])
        z = df['Z'].to_numpy()
        d = df['Distance'].to_numpy()
        if len(d) < 4:
            print(f"Skip {file_name}: not enough samples.")
            continue


        freqs, amps, dom_f, period = compute_spectrum(z, d)
        if len(freqs) == 0:
            print(f"Skip {file_name}: empty spectrum.")
            continue

        win = max(5, len(amps)//SMOOTH_DIV)
        smooth, used_sg = try_savgol(amps, win, poly=3)
        used_sg_any = used_sg or used_sg_any


        if NORMALIZE:
            maxv = np.max(smooth)
            if maxv > 0:
                smooth = smooth / maxv

        plt.plot(freqs, smooth, linewidth=1,
                 label=f"{file_name}  (f≈{dom_f:.4f}, T≈{period:.1f})")

        legends.append(file_name)


    plt.title("Fourier Spectrum — Smoothed Curves (overlay)")
    plt.xlabel("Frequency (1/height)")
    plt.ylabel("Amplitude" + (" (normalized)" if NORMALIZE else ""))
    if NORMALIZE:
        plt.ylim(0, 1.05)
    plt.grid(True)
    plt.legend(loc="best", fontsize=9)
    plt.tight_layout()


    out_name = "combined_spectrum_smooth_norm.png" if NORMALIZE else "combined_spectrum_smooth.png"
    save_path = os.path.join(out_dir, out_name)
    plt.savefig(save_path, dpi=300)
    plt.show()

    # 控制台摘要
    print("\n=== Combined figure saved ===")
    print(save_path)
    print("(Smoothing: {}.)".format("Savitzky–Golay" if used_sg_any else "Moving Average"))
    print("Files included:")
    for p in file_paths:
        print(" -", os.path.basename(p))

if __name__ == "__main__":
    analyze_fft_multi()
