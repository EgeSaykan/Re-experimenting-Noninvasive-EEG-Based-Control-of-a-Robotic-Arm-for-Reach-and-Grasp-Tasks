import scipy.io as sio
import numpy as np
import spectrum  # pip install spectrum --break-system-packages

# ---------------------------------------------------------
# 1. Load
# ---------------------------------------------------------
mat = sio.loadmat(
    "data/1D_PreRun/LR/S1_LR_20150227.mat",
    simplify_cells=True
)

fs = 100.0  # from Experiment_Parm['SamplingFrequency']
signal = mat["output_data"]                      # (n_samples, 10)
ch_names = list(mat["Experiment_Parm"]["Channels"])
states = mat["Experimental_states"]

target_code = states["TargetCode"]
result_code = states["ResultCode"]
feedback    = states["Feedback"]

# ---------------------------------------------------------
# 2. Small Laplacian re-referencing for C3 / C4
# ---------------------------------------------------------
def idx(ch):
    return ch_names.index(ch)

c3_lap = signal[:, idx("C3")] - signal[:, [idx("FC3"), idx("CP3"), idx("C1"), idx("C5")]].mean(axis=1)
c4_lap = signal[:, idx("C4")] - signal[:, [idx("FC4"), idx("CP4"), idx("C2"), idx("C6")]].mean(axis=1)

# ---------------------------------------------------------
# 3. 16th-order AR model, 400 ms window -> upper mu (10-14 Hz) power
# ---------------------------------------------------------
def ar_mu_power(chan_signal, fs, order=16, window_ms=400, band=(10, 14), step=1):
    win_len = int(fs * window_ms / 1000)   # 40 samples at 100 Hz
    n = len(chan_signal)
    power = np.full(n, np.nan)

    freqs = np.linspace(0, fs / 2, 256)
    band_mask = (freqs >= band[0]) & (freqs <= band[1])

    for end in range(win_len, n, step):
        seg = chan_signal[end - win_len:end]
        seg = seg - seg.mean()
        try:
            ar, rho, _ = spectrum.aryule(seg, order)
            psd = spectrum.arma2psd(A=ar, rho=rho, NFFT=512, T=1 / fs)
            psd = psd[:256]
            power[end - 1] = np.mean(psd[band_mask])
        except Exception:
            power[end - 1] = np.nan

    return power

# step=1 is slow (200k windows); use step=4 (~40ms, typical BCI2000 update block) to make this fast
c3_mu = ar_mu_power(c3_lap, fs, step=4)
c4_mu = ar_mu_power(c4_lap, fs, step=4)

# The online control signal, per the paper, is (roughly) the linear combination of
# left vs. right hemisphere mu power -> cursor velocity. For 1D LR control this is
# typically c4_mu - c3_mu (right-hemisphere ERD moves cursor one way, left the other).
control_signal = c4_mu - c3_mu