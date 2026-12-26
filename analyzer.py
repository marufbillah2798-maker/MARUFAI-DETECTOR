import json, subprocess
import cv2, numpy as np, onnxruntime as ort
from PIL import Image, ImageOps, ExifTags

Image.MAX_IMAGE_PIXELS = 40_000_000
U = "UNKNOWN"
MODEL = "CommunityForensics-DeepfakeDet-ViT (int8)"
session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
faces = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def score(img):
    img = img.convert("RGB")
    s = 440 / min(img.size)
    img = img.resize((max(384, round(img.width * s)), max(384, round(img.height * s))))
    l, t = (img.width - 384) // 2, (img.height - 384) // 2
    a = np.asarray(img.crop((l, t, l + 384, t + 384)), np.float32) / 255
    a = (a - [0.4815, 0.4578, 0.4082]) / [0.2686, 0.2613, 0.2758]
    x = a.transpose(2, 0, 1)[None].astype(np.float32)
    logit = float(session.run(None, {"pixel_values": x})[0][0, 0])
    return round(100 / (1 + np.exp(-logit)), 1)

def face_score(img):
    """AI score of the largest face region. Not a deepfake verdict."""
    g = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    found = faces.detectMultiScale(g, 1.1, 6, minSize=(80, 80))
    if len(found) == 0:
        return None
    x, y, w, h = max(found, key=lambda f: f[2] * f[3])
    return score(img.crop((x, y, x + w, y + h)))

def c2pa(path):
    try:
        from c2pa import Reader
        with Reader(path) as r:
            d = json.loads(r.json())
        m = d.get("manifests", {}).get(d.get("active_manifest"), {})
        info = m.get("claim_generator_info") or [{}]
        return {"status": "FOUND", "validation": d.get("validation_state", U),
                "generator": info[0].get("name") or m.get("claim_generator", U),
                "declares_ai": "trainedAlgorithmicMedia" in json.dumps(m)}
    except Exception as e:
        status = "NOT FOUND" if "ManifestNotFound" in str(e) else U
        return {"status": status, "validation": U, "generator": U, "declares_ai": False}

def verdict(p):
    return "LIKELY_AI" if p >= 70 else "LIKELY_REAL" if p <= 30 else "INCONCLUSIVE"

def photo(path):
    raw = Image.open(path)
    if raw.format not in ("JPEG", "PNG", "WEBP"):
        raise ValueError("Unsupported image")
    ex = raw.getexif()
    sub, gps = ex.get_ifd(0x8769), ex.get_ifd(0x8825)
    tags = {ExifTags.TAGS.get(k, str(k)): v for k, v in {**dict(ex), **sub}.items()}
    get = lambda k: str(tags.get(k) or U)[:100]
    def coord(v, ref):
        d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
        return round(-d if ref in ("S", "W") else d, 6)
    try:
        location = f"{coord(gps[2], gps[1])}, {coord(gps[4], gps[3])}"
    except Exception:
        location = U
    img = ImageOps.exif_transpose(raw)
    p, c = score(img), c2pa(path)
    return {"type": "photo", "assessment": verdict(p), "ai_score": p,
            "face_region_score": face_score(img) or U,
            "camera_make": get("Make"), "camera_model": get("Model"),
            "captured": get("DateTimeOriginal"), "iso": get("ISOSpeedRatings"),
            "aperture": get("FNumber"), "shutter_seconds": get("ExposureTime"),
            "software": get("Software"), "gps": location, "c2pa": c}

def video(path):
    try:
        out = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json",
              "-show_format", path], capture_output=True, timeout=30).stdout
        tags = json.loads(out).get("format", {}).get("tags", {})
    except Exception:
        tags = {}
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frames = []
    for i in np.linspace(0, max(total - 1, 0), 8).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if not ok:
            continue
        img = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        frames.append({"second": round(float(i / fps), 1) if fps else U,
                       "ai_score": score(img), "face_score": face_score(img)})
    cap.release()
    if not frames:
        raise ValueError("Cannot read video")
    p = round(float(np.median([f["ai_score"] for f in frames])), 1)
    g = lambda *k: next((tags[x] for x in k if x in tags), U)
    return {"type": "video", "assessment": verdict(p), "ai_score": p, "frames": frames,
            "captured": g("com.apple.quicktime.creationdate", "creation_time"),
            "camera_make": g("com.apple.quicktime.make", "com.android.manufacturer"),
            "camera_model": g("com.apple.quicktime.model", "com.android.model"),
            "c2pa": c2pa(path)}
