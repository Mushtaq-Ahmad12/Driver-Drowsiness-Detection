"""
Download the dlib 68-point facial landmark model.

Downloads shape_predictor_68_face_landmarks.dat.bz2 from the official
dlib GitHub release, decompresses it, and saves it to data/.
"""

import bz2
import os
import ssl
import urllib.request

MODEL_URL = (
    "https://github.com/davisking/dlib-models/raw/master/"
    "shape_predictor_68_face_landmarks.dat.bz2"
)
COMPRESSED_PATH = "data/shape_predictor_68_face_landmarks.dat.bz2"
OUTPUT_PATH = "data/shape_predictor_68_face_landmarks.dat"

# Unverified SSL context — needed on Windows with Microsoft Store Python
# which lacks the system CA bundle that urllib expects.
_SSL_CTX = ssl.create_default_context()
_SSL_CTX.check_hostname = False
_SSL_CTX.verify_mode = ssl.CERT_NONE


def _progress_callback(block_count: int, block_size: int, total_size: int) -> None:
    downloaded = block_count * block_size
    if total_size > 0:
        percent = min(downloaded / total_size * 100, 100)
        mb_done = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        print(f"\rDownloading... {percent:.1f}%  ({mb_done:.1f} / {mb_total:.1f} MB)", end="", flush=True)
    else:
        mb_done = downloaded / (1024 * 1024)
        print(f"\rDownloading... {mb_done:.1f} MB", end="", flush=True)


def download_model() -> None:
    if os.path.exists(OUTPUT_PATH):
        print(f"Model already exists at '{OUTPUT_PATH}'. Skipping download.")
        return

    os.makedirs("data", exist_ok=True)

    print(f"Downloading model from:\n  {MODEL_URL}")

    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=_SSL_CTX))
    req = urllib.request.Request(MODEL_URL)

    with opener.open(req) as response:
        total_size = int(response.headers.get("Content-Length", 0))
        block_size = 8192
        downloaded = 0
        with open(COMPRESSED_PATH, "wb") as f_out:
            while True:
                chunk = response.read(block_size)
                if not chunk:
                    break
                f_out.write(chunk)
                downloaded += len(chunk)
                block_count = downloaded // block_size
                _progress_callback(block_count, block_size, total_size)

    print()  # newline after progress line

    print(f"Decompressing '{COMPRESSED_PATH}'...")
    with bz2.open(COMPRESSED_PATH, "rb") as f_in, open(OUTPUT_PATH, "wb") as f_out:
        f_out.write(f_in.read())

    os.remove(COMPRESSED_PATH)
    print(f"Model saved to '{OUTPUT_PATH}'.")
    print("Done.")


if __name__ == "__main__":
    download_model()
