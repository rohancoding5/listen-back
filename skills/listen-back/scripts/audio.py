import shutil
import subprocess
import sys

import numpy as np

RATE = 16000
HOP = 0.01


def stop(message, code=3):
    print(message, file=sys.stderr)
    raise SystemExit(code)


def load(path, rate=RATE):
    if not shutil.which("ffmpeg"):
        stop("This needs ffmpeg. Install it from https://ffmpeg.org, then try again.")
    run = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"],
        capture_output=True,
    )
    sound = np.frombuffer(run.stdout, np.float32).astype(np.float64)
    if run.returncode or not len(sound):
        reason = run.stderr.decode(errors="replace").strip().splitlines()
        stop(f"Could not read any sound from {path}." + (f" {reason[-1]}" if reason else ""))
    return sound


def save(path, sound, rate=RATE):
    data = np.clip(sound, -1, 1).astype("<f4").tobytes()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(rate), "-ac", "1", "-i", "-", str(path)],
        input=data,
        check=True,
        timeout=120,
    )


def loudness(path):
    run = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
        errors="replace",
    )
    found = {}
    for line in run.stderr.split("Summary:")[-1].splitlines():
        key, _, value = line.strip().partition(":")
        if key in ("I", "Peak"):
            try:
                found[key] = float(value.split()[0])
            except (IndexError, ValueError):
                pass
    return found.get("I"), found.get("Peak")


def frames(sound, size, rate=RATE):
    width, step = int(size * rate), int(HOP * rate)
    padded = np.pad(sound, (width // 2, width))
    count = len(sound) // step + 1
    return np.lib.stride_tricks.sliding_window_view(padded, width)[: count * step : step]


def level(sound):
    return 10 * np.log10(np.mean(frames(sound, 0.02) ** 2, axis=1) + 1e-10)


def pitch(sound, low=65, high=450):
    width = int(0.045 * RATE)
    window = np.hanning(width)
    size = 4096
    shape = np.fft.irfft(np.abs(np.fft.rfft(window, size)) ** 2, size)[:width]
    lags = np.arange(int(RATE / high), min(int(RATE / low), width - 1))
    views = frames(sound, 0.045)
    options, scores = [], []
    for start in range(0, len(views), 2000):
        block = views[start : start + 2000]
        block = (block - block.mean(1, keepdims=True)) * window
        power = np.fft.irfft(np.abs(np.fft.rfft(block, size, axis=1)) ** 2, size, axis=1)[:, :width]
        shown = power / (power[:, :1] + 1e-9) / (shape / shape[0] + 1e-3)
        area = shown[:, lags]
        peak = (area > shown[:, lags - 1]) & (area >= shown[:, lags + 1])
        value = np.where(peak, area - 0.03 * np.log2(lags / lags[0]), -1)
        best = np.argsort(-value, axis=1)[:, :5]
        options.append(12 * np.log2(RATE / lags[best]))
        scores.append(np.take_along_axis(value, best, 1))
    tones, scores = np.vstack(options), np.vstack(scores)
    loud = level(sound)
    floor = np.percentile(loud, 95) - 30
    voiced = (scores[:, 0] > 0.5) & (loud[: len(scores)] > floor)
    result = np.full(len(tones), np.nan)
    edges = np.flatnonzero(np.diff(np.r_[0, voiced.astype(int), 0]))
    for first, last in zip(edges[::2], edges[1::2]):
        cost = -scores[first]
        back = []
        for i in range(first + 1, last):
            move = np.abs(tones[i][:, None] - tones[i - 1][None, :])
            total = cost[None, :] + 0.035 * move
            back.append(total.argmin(1))
            cost = total.min(1) - scores[i]
        k = int(cost.argmin())
        for i in range(last - 1, first - 1, -1):
            result[i] = tones[i, k]
            if i > first:
                k = back[i - first - 1][k]
    return result
