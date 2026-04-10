"""Generate a simple beep alarm.wav in the data/ folder."""
import os
import struct
import math

OUTPUT_PATH = "data/alarm.wav"
SAMPLE_RATE = 44100
DURATION = 1.0      # seconds
FREQUENCY = 880.0   # Hz (A5 — loud, attention-grabbing)
AMPLITUDE = 0.8


def generate_alarm() -> None:
    os.makedirs("data", exist_ok=True)

    num_samples = int(SAMPLE_RATE * DURATION)
    samples = []
    for i in range(num_samples):
        t = i / SAMPLE_RATE
        # Simple sine wave
        value = AMPLITUDE * math.sin(2 * math.pi * FREQUENCY * t)
        # Convert to 16-bit signed int
        samples.append(int(value * 32767))

    # WAV header
    data_size = num_samples * 2  # 2 bytes per sample (16-bit)
    with open(OUTPUT_PATH, "wb") as f:
        # RIFF header
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + data_size))
        f.write(b"WAVE")
        # fmt chunk
        f.write(b"fmt ")
        f.write(struct.pack("<I", 16))          # chunk size
        f.write(struct.pack("<H", 1))           # PCM format
        f.write(struct.pack("<H", 1))           # mono
        f.write(struct.pack("<I", SAMPLE_RATE))
        f.write(struct.pack("<I", SAMPLE_RATE * 2))  # byte rate
        f.write(struct.pack("<H", 2))           # block align
        f.write(struct.pack("<H", 16))          # bits per sample
        # data chunk
        f.write(b"data")
        f.write(struct.pack("<I", data_size))
        for s in samples:
            f.write(struct.pack("<h", s))

    print(f"Generated alarm sound at '{OUTPUT_PATH}'")


if __name__ == "__main__":
    generate_alarm()
