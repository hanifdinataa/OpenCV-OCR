from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import flask
import numpy as np

VENDOR_PATH = Path(__file__).resolve().parent / "vendor"
if str(VENDOR_PATH) not in sys.path:
    sys.path.insert(0, str(VENDOR_PATH))

from rapidocr_onnxruntime import RapidOCR

app = flask.Flask(__name__)
ocr_engine = RapidOCR()

HEADER_TERMS = (
    "informasi nilai gizi",
    "nutrition information",
    "nutrition facts",
    "takaran saji",
    "serving size",
    "jumlah persajian",
    "amount per serving",
    "energi total",
    "total energy",
    "lemak total",
    "total fat",
    "karbohidrat",
    "carbohydrate",
    "gula",
    "sugar",
    "garam",
    "sodium",
    "vitamin",
    "mineral",
)

PRODUCT_STOP_TERMS = (
    "simpan di tempat",
    "store in",
    "dry place",
    "nutrition",
    "informasi",
    "serving",
    "kemasan",
)

DRINK_TERMS = (
    "drink",
    "minuman",
    "teh",
    "kopi",
    "coffee",
    "juice",
    "jus",
    "soda",
    "cola",
    "beverage",
    "isotonik",
    "susu",
    "milk",
    "yogurt",
)

FOOD_TERMS = (
    "food",
    "makanan",
    "snack",
    "biskuit",
    "biscuit",
    "wafer",
    "cookie",
    "cookies",
    "cracker",
    "chips",
    "mie",
    "noodle",
    "roti",
    "bread",
    "coklat",
    "chocolate",
)

BARCODE_LENGTH_SCORE = {
    13: 6,
    12: 5,
    8: 4,
    14: 3,
}


@dataclass
class TextItem:
    text: str
    score: float
    x: int
    y: int
    w: int
    h: int


def warm_up_ocr() -> None:
    try:
        # Warm up model so first real request is not extremely slow.
        dummy = np.full((48, 200, 3), 255, dtype=np.uint8)
        cv2.putText(dummy, "Gula 10 g", (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        ocr_engine(dummy)
    except Exception:
        pass


warm_up_ocr()


def decode_image(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Gambar tidak bisa dibaca.")
    return image


def resize_image(image: np.ndarray, max_side: int) -> np.ndarray:
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image
    ratio = max_side / float(longest)
    return cv2.resize(image, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_AREA)


def score_barcode_digits(digits: str) -> int:
    base = BARCODE_LENGTH_SCORE.get(len(digits), 1)
    if len(digits) >= 12 and digits.startswith("0"):
        base += 1
    return base


def normalize_barcode_candidates(values: Iterable[str]) -> list[str]:
    unique: list[str] = []
    for value in values:
        digits = re.sub(r"\D+", "", value or "")
        if len(digits) < 8 or len(digits) > 14:
            continue
        if digits not in unique:
            unique.append(digits)
    unique.sort(key=lambda item: (score_barcode_digits(item), len(item)), reverse=True)
    return unique


def extract_barcode_candidates_from_text(text: str) -> list[str]:
    if not text.strip():
        return []

    candidates: list[str] = []
    for match in re.finditer(r"[\d\s-]{8,24}", text):
        raw = match.group(0)
        digits = re.sub(r"\D+", "", raw)
        if 8 <= len(digits) <= 14:
            candidates.append(digits)

    compact = re.sub(r"\D+", "", text)
    if 8 <= len(compact) <= 14:
        candidates.append(compact)
    elif len(compact) > 14:
        for size in (13, 12, 8, 14):
            if len(compact) >= size:
                candidates.append(compact[:size])

    return normalize_barcode_candidates(candidates)


def crop_nutrition_panel(image: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 170, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    image_h, image_w = image.shape[:2]
    image_area = image_h * image_w

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < image_area * 0.06:
            continue
        if h < 80 or w < 120:
            continue
        aspect = w / max(h, 1)
        if aspect < 0.5 or aspect > 3.5:
            continue
        fill = area / max(cv2.contourArea(contour), 1)
        score = area - abs(aspect - 1.2) * 50000 - fill * 1000
        if best is None or score > best[0]:
            best = (score, x, y, w, h)

    if best is None:
        return image, None

    _, x, y, w, h = best
    pad_x = int(w * 0.05)
    pad_y = int(h * 0.05)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(image_w, x + w + pad_x)
    y2 = min(image_h, y + h + pad_y)
    return image[y1:y2, x1:x2], (x1, y1, x2, y2)


def crop_region(image: np.ndarray, x_ratio: float, y_ratio: float, w_ratio: float, h_ratio: float) -> np.ndarray:
    height, width = image.shape[:2]
    x1 = max(0, min(width - 1, int(width * x_ratio)))
    y1 = max(0, min(height - 1, int(height * y_ratio)))
    x2 = max(x1 + 1, min(width, int(width * (x_ratio + w_ratio))))
    y2 = max(y1 + 1, min(height, int(height * (y_ratio + h_ratio))))
    return image[y1:y2, x1:x2]


def build_ocr_variants(image: np.ndarray) -> list[np.ndarray]:
    image = resize_image(image, 1000)
    variants = [image]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variants.append(gray)
    variants.append(cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC))
    for threshold in (155, 175):
        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        variants.append(binary)

    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    variants.append(cv2.filter2D(gray, -1, sharpen_kernel))
    return variants


def build_barcode_variants(image: np.ndarray) -> list[np.ndarray]:
    image = resize_image(image, 1800)
    variants: list[np.ndarray] = [image]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variants.append(gray)
    variants.append(cv2.resize(gray, None, fx=1.8, fy=1.8, interpolation=cv2.INTER_CUBIC))

    for threshold in (110, 140, 170):
        _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        variants.append(binary)

    variants.append(cv2.Canny(gray, 80, 180))

    crops = [
        crop_region(image, 0.0, 0.45, 1.0, 0.55),
        crop_region(image, 0.35, 0.45, 0.65, 0.55),
        crop_region(image, 0.0, 0.55, 1.0, 0.45),
    ]
    for crop in crops:
        if crop.size == 0:
            continue
        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        variants.append(crop)
        variants.append(crop_gray)
        variants.append(cv2.resize(crop_gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC))

    return variants


def run_ocr(image: np.ndarray) -> list[TextItem]:
    result, _ = ocr_engine(image)
    if not result:
        return []

    items: list[TextItem] = []
    for entry in result:
        if len(entry) < 3:
            continue
        box, text, score = entry
        if not text:
            continue
        xs = [int(point[0]) for point in box]
        ys = [int(point[1]) for point in box]
        items.append(
            TextItem(
                text=clean_text(text),
                score=float(score),
                x=min(xs),
                y=min(ys),
                w=max(xs) - min(xs),
                h=max(ys) - min(ys),
            )
        )
    return [item for item in items if item.text]


def decode_barcode_from_detector(image: np.ndarray) -> list[str]:
    if not hasattr(cv2, "barcode_BarcodeDetector"):
        return []

    detector = cv2.barcode_BarcodeDetector()
    candidates: list[str] = []

    for variant in build_barcode_variants(image):
        try:
            ok, decoded_info, decoded_type, _ = detector.detectAndDecodeWithType(variant)
        except Exception:
            ok = False
            decoded_info = ()
            decoded_type = ()

        if ok and decoded_info:
            for raw in decoded_info:
                candidates.extend(normalize_barcode_candidates([str(raw)]))
            if candidates:
                return normalize_barcode_candidates(candidates)

        try:
            decoded, _, _ = detector.detectAndDecode(variant)
        except Exception:
            decoded = ""
        if decoded:
            candidates.extend(normalize_barcode_candidates([str(decoded)]))
            if candidates:
                return normalize_barcode_candidates(candidates)

    return normalize_barcode_candidates(candidates)


def group_lines(items: Iterable[TextItem]) -> list[str]:
    sorted_items = sorted(items, key=lambda item: (item.y, item.x))
    lines: list[list[TextItem]] = []

    for item in sorted_items:
        if not lines:
            lines.append([item])
            continue

        last_line = lines[-1]
        average_y = sum(entry.y for entry in last_line) / len(last_line)
        average_h = sum(entry.h for entry in last_line) / len(last_line)
        if abs(item.y - average_y) <= max(16, average_h * 0.7):
            last_line.append(item)
        else:
            lines.append([item])

    rendered = []
    for line in lines:
        text = " ".join(entry.text for entry in sorted(line, key=lambda item: item.x)).strip()
        if text:
            rendered.append(text)
    return rendered


def decode_barcode_with_ocr(image: np.ndarray) -> tuple[list[str], str]:
    best_candidates: list[str] = []
    best_text = ""

    for variant in build_barcode_variants(image):
        items = run_ocr(variant)
        if not items:
            continue
        lines = group_lines(items)
        text = "\n".join(lines).strip()
        candidates = extract_barcode_candidates_from_text(text)
        if candidates and (not best_candidates or score_barcode_digits(candidates[0]) > score_barcode_digits(best_candidates[0])):
            best_candidates = candidates
            best_text = text
        elif not best_text and text:
            best_text = text

    return best_candidates, best_text


def detect_barcode_value(image: np.ndarray) -> tuple[str, str]:
    detector_candidates = decode_barcode_from_detector(image)
    if detector_candidates:
        return detector_candidates[0], ""

    ocr_candidates, ocr_text = decode_barcode_with_ocr(image)
    if ocr_candidates:
        return ocr_candidates[0], ocr_text

    return "", ocr_text


def choose_best_label_text(panel_image: np.ndarray) -> tuple[str, list[str]]:
    best_text = ""
    best_lines: list[str] = []
    best_score = -1.0

    for variant in build_ocr_variants(panel_image):
        items = run_ocr(variant)
        lines = group_lines(items)
        text = "\n".join(lines).strip()
        if not text:
            continue
        score = score_label_text(text)
        if score > best_score:
            best_score = score
            best_text = text
            best_lines = lines
        if best_score >= 62:
            break

    return best_text, best_lines


def score_label_text(text: str) -> float:
    lowered = text.lower()
    score = 0.0
    if "gula" in lowered or "sugar" in lowered:
        score += 25
    if "takaran saji" in lowered or "serving size" in lowered:
        score += 25
    if "informasi nilai gizi" in lowered or "nutrition information" in lowered:
        score += 16
    if re.search(r"\b\d+(?:[.,]\d+)?\s*g\b", lowered):
        score += 20
    if re.search(r"\b\d+(?:[.,]\d+)?\s*kkal\b", lowered):
        score += 10
    score += min(len(text.splitlines()), 12)
    score -= sum(1 for ch in text if ch in "\\[]{}<>") * 1.5
    return score


def detect_product_name(full_image: np.ndarray, panel_bbox: tuple[int, int, int, int] | None) -> str:
    image_h, image_w = full_image.shape[:2]
    top_crop = full_image[: int(image_h * 0.75), :]
    if panel_bbox is not None:
        x1, y1, x2, y2 = panel_bbox
        # Ignore detected nutrition panel region to reduce noisy OCR.
        mask = np.full_like(top_crop, 255)
        mask[max(0, y1):min(top_crop.shape[0], y2), max(0, x1):min(top_crop.shape[1], x2)] = 0
        top_crop = cv2.bitwise_and(top_crop, mask)
    top_crop = resize_image(top_crop, 1200)

    items = run_ocr(top_crop)
    candidates = []
    for item in items:
        lowered = item.text.lower()
        if len(item.text) < 4:
            continue
        if any(term in lowered for term in HEADER_TERMS):
            continue
        if any(term in lowered for term in PRODUCT_STOP_TERMS):
            continue
        if item.w < image_w * 0.10:
            continue
        weight = (item.w * item.h) * max(item.score, 0.1)
        candidates.append((weight, item))

    candidates.sort(key=lambda row: row[0], reverse=True)
    selected = [item.text for _, item in candidates[:3]]
    if not selected:
        return ""

    unique = []
    for text in selected:
        if text not in unique:
            unique.append(text)

    return " ".join(unique[:2]).strip()


def clean_text(text: str) -> str:
    return (
        text.replace("|", "I")
        .replace("§", "g")
        .replace("ﬁ", "fi")
        .replace("ﬂ", "fl")
        .replace("°", "")
        .strip()
    )


def parse_number_token(raw: str | None) -> float | None:
    if raw is None:
        return None
    cleaned = raw.replace(",", ".").strip()
    if not cleaned:
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return None
    if 100 <= value <= 999:
        value = round(value / 10, 1)
    return value


def extract_number(patterns: Iterable[re.Pattern[str]], text: str) -> float | None:
    for pattern in patterns:
        match = pattern.search(text)
        if not match:
            continue
        value = parse_number_token(match.group(1))
        if value is None:
            continue
        return value
    return None


def extract_sugar_from_lines(lines: Iterable[str]) -> float | None:
    direct_patterns = [
        re.compile(r"(?:gula|sugar)[^0-9]{0,28}(\d)\s+(\d)\s*(?:g|gr|gram)\b", re.I),
        re.compile(r"(?:gula|sugar)[^0-9]{0,28}(\d+(?:[.,]\d+)?)\s*(?:g|gr|gram)\b", re.I),
    ]
    split_pattern = re.compile(r"(?:gula|sugar)", re.I)
    numbers_pattern = re.compile(r"\d+(?:[.,]\d+)?")
    integer_pattern = re.compile(r"\d+")

    for line in lines:
        lowered = line.lower()
        if "gula" not in lowered and "sugar" not in lowered:
            continue

        for pattern in direct_patterns:
            match = pattern.search(line)
            if not match:
                continue
            if len(match.groups()) >= 2 and match.group(2) is not None:
                value = parse_number_token(f"{match.group(1)}{match.group(2)}")
            else:
                value = parse_number_token(match.group(1))
            if value is not None and 0 <= value <= 80:
                return value

        parts = split_pattern.split(line, maxsplit=1)
        if len(parts) < 2:
            continue
        segment = parts[1]

        integer_tokens = [token.group(0) for token in integer_pattern.finditer(segment)]
        if len(integer_tokens) >= 2 and integer_tokens[0] == "1" and integer_tokens[1] == "0":
            return 10.0

        for token in numbers_pattern.finditer(segment):
            value = parse_number_token(token.group(0))
            if value is None:
                continue
            if 0 <= value <= 80:
                return value

    return None


def detect_category(product_name: str, label_text: str, net_weight: float | None) -> str:
    corpus = f"{product_name} {label_text}".lower()
    food_score = 1
    drink_score = 0

    for term in FOOD_TERMS:
        if term in corpus:
            food_score += 2
    for term in DRINK_TERMS:
        if term in corpus:
            drink_score += 1

    if re.search(r"(?:takaran saji|serving size)[^0-9]{0,20}\d+(?:[.,]\d+)?\s*ml\b", corpus, re.I):
        drink_score += 4
    if re.search(r"\b\d+(?:[.,]\d+)?\s*ml\b", corpus, re.I):
        drink_score += 1

    if net_weight is not None and net_weight > 0 and net_weight <= 150:
        # Small serving sizes in g are much more common in snack foods.
        food_score += 1

    return "drink" if drink_score >= food_score + 2 else "food"


def parse_label_text(label_text: str, product_name: str, label_lines: list[str] | None = None) -> dict[str, object]:
    lines = [line.strip() for line in (label_lines or label_text.splitlines()) if line.strip()]
    lowered = label_text.lower()
    sugar = extract_sugar_from_lines(lines)
    if sugar is None:
        sugar = extract_number(
            [
                re.compile(r"(?:gula|sugar)[^\n0-9]{0,20}(\d+(?:[.,]\d+)?)\s*(?:g|gr|gram)\b", re.I),
                re.compile(r"(?:gula|sugar)[^\n0-9]{0,20}(\d+(?:[.,]\d+)?)", re.I),
            ],
            label_text,
        )
        if sugar is not None and not (0 <= sugar <= 80):
            sugar = None
    net_weight = extract_number(
        [
            re.compile(r"(?:takaran saji|serving size)[^0-9]{0,12}(\d+(?:[.,]\d+)?)\s*(?:g|ml)", re.I),
            re.compile(r"(?:takaran saji|serving size)[^0-9]{0,12}(\d+(?:[.,]\d+)?)", re.I),
        ],
        label_text,
    )

    category = detect_category(product_name, lowered, net_weight)
    return {
        "name": product_name,
        "category": category,
        "gr_sugar_content": sugar,
        "net_weight": net_weight,
    }


@app.post("/detect-nutrition-label")
def detect_nutrition_label():
    uploaded = flask.request.files.get("image")
    if uploaded is None:
        return flask.jsonify({"success": False, "message": "File image wajib diisi."}), 422

    image_bytes = uploaded.read()
    if not image_bytes:
        return flask.jsonify({"success": False, "message": "File image kosong."}), 422

    try:
        full_image = resize_image(decode_image(image_bytes), 1600)
        panel_image, panel_bbox = crop_nutrition_panel(full_image)
        label_text, label_lines = choose_best_label_text(panel_image)
        product_name = detect_product_name(full_image, panel_bbox)
        parsed = parse_label_text(label_text, product_name, label_lines)
        return flask.jsonify(
            {
                "success": True,
                "message": "Label gizi berhasil dianalisis.",
                "data": {
                    **parsed,
                    "raw_text": label_text,
                    "label_text": label_text,
                    "product_text": product_name,
                },
            }
        )
    except Exception as exc:  # noqa: BLE001
        return flask.jsonify({"success": False, "message": str(exc)}), 500


@app.post("/detect-barcode")
def detect_barcode():
    uploaded = flask.request.files.get("image")
    if uploaded is None:
        return flask.jsonify({"success": False, "message": "File image wajib diisi."}), 422

    image_bytes = uploaded.read()
    if not image_bytes:
        return flask.jsonify({"success": False, "message": "File image kosong."}), 422

    try:
        full_image = resize_image(decode_image(image_bytes), 1800)
        barcode, ocr_text = detect_barcode_value(full_image)
        if barcode == "":
            raise ValueError("Barcode tidak terdeteksi dari gambar.")

        return flask.jsonify(
            {
                "success": True,
                "message": "Barcode berhasil dideteksi.",
                "data": {
                    "barcode": barcode,
                    "raw_text": ocr_text,
                },
            }
        )
    except Exception as exc:  # noqa: BLE001
        return flask.jsonify({"success": False, "message": str(exc)}), 500


@app.get("/health")
def health():
    return flask.jsonify({"success": True, "message": "ok"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5055, debug=False)
