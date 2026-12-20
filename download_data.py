"""Download the data and trained models that are too large for git.

Usage (from the repository root):
    python download_data.py                    # everything
    python download_data.py models.zip         # only the listed archives
    python download_data.py --rebuild-reduced  # also rebuild the SVD-reduced TF-IDF matrices

Each archive from the GitHub release is checked against its SHA-256 and unzipped in the
repository root (the archives already contain their data/, outputs/ and results/ paths).
Archives whose files are already present are skipped.
"""
import hashlib
import os
import pickle
import shutil
import ssl
import sys
import tempfile
import urllib.request
import zipfile

try:  # certifi's CA bundle avoids missing-root errors in some Windows Python installs
    import certifi

    SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CONTEXT = ssl.create_default_context()

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE_URL = "https://github.com/Shalin056/HybridSwarm_TextClassification/releases/download/v2.0/"

ASSETS = {
    "data_raw_AG_news.zip": "b2d5f24dfaca2b79675cd1727cb51bf5437915f9d1412b4ea2d45be0f348098f",
    "data_processed_core.zip": "18104cedee16001219ee9334541aa8e31d3f23c4cef51a926bb718b9dbe39f0d",
    "data_processed_tfidf_full.zip": "8523d0b3a47d27703c90734394ddd7df7bd133d9e8f19b4334d1b1245c295885",
    "models.zip": "570aa58ba00675568361d03a2a2d5adc334205d2de41e6836c34b97cb695303f",
    "feature_selection_data.zip": "042cceb1977a5dea54cf2a70ccc6de9f92d7a2a333511cbed2e1ea88aa91819b",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name, expected_sha):
    url = BASE_URL + name
    fd, tmp = tempfile.mkstemp(suffix=".zip")
    os.close(fd)
    try:
        for attempt in range(1, 4):
            print(f"Downloading {name} (attempt {attempt}) ...", flush=True)
            try:
                with urllib.request.urlopen(url, context=SSL_CONTEXT) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
            except OSError as e:
                print(f"  failed: {e}")
                continue
            if sha256(tmp) == expected_sha:
                break
            print("  checksum mismatch, retrying")
        else:
            raise SystemExit(f"Could not download {name}")
        with zipfile.ZipFile(tmp) as z:
            for info in z.infolist():
                target = os.path.join(ROOT, *info.filename.split("/"))
                if os.path.exists(target) and os.path.getsize(target) == info.file_size:
                    continue
                print(f"  extracting {info.filename}")
                z.extract(info, ROOT)
    finally:
        os.remove(tmp)


def already_present(name):
    # One representative file per archive: if it exists, the archive is skipped.
    markers = {
        "data_raw_AG_news.zip": "data/raw/AG_news/train.csv",
        "data_processed_core.zip": "data/processed/svd_model.pkl",
        "data_processed_tfidf_full.zip": "data/processed/train_tfidf.pkl",
        "models.zip": "outputs/models/gwo_lstm.keras",
        "feature_selection_data.zip": "results/selected_features.pkl",
    }
    return os.path.exists(os.path.join(ROOT, markers[name]))


def rebuild_reduced():
    """Recreate train/test_tfidf_reduced.pkl from svd_model.pkl and the full TF-IDF matrices.

    Needs roughly 7 GB of free RAM for the training matrix. The test matrix comes out
    identical to the original; the train matrix matches up to tiny floating-point
    differences because the original was produced with fit_transform.
    """
    proc = os.path.join(ROOT, "data", "processed")
    with open(os.path.join(proc, "svd_model.pkl"), "rb") as f:
        svd = pickle.load(f)
    for split in ("test", "train"):
        out = os.path.join(proc, f"{split}_tfidf_reduced.pkl")
        if os.path.exists(out):
            print(f"{split}_tfidf_reduced.pkl already present")
            continue
        print(f"Rebuilding {split}_tfidf_reduced.pkl ...", flush=True)
        with open(os.path.join(proc, f"{split}_tfidf.pkl"), "rb") as f:
            tfidf = pickle.load(f)
        reduced = svd.transform(tfidf)
        del tfidf
        with open(out, "wb") as f:
            pickle.dump(reduced, f)


def main(argv):
    rebuild = "--rebuild-reduced" in argv
    names = [a for a in argv if not a.startswith("--")] or list(ASSETS)
    for name in names:
        if name not in ASSETS:
            raise SystemExit(f"Unknown archive {name}. Choose from: {', '.join(ASSETS)}")
        if already_present(name):
            print(f"{name}: already present, skipping")
            continue
        download(name, ASSETS[name])
    if rebuild:
        rebuild_reduced()
    print("Done.")


if __name__ == "__main__":
    main(sys.argv[1:])
