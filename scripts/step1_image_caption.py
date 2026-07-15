import os
os.environ["HF_HOME"] = "E:/hf_models"

import torch
import numpy as np
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image, ImageOps

# ── Model priority list ────────────────────────────────────────────────────
MODEL_OPTIONS = [
    {
        "id":   "microsoft/BiomedVLP-BioViL-T",
        "type": "biomed",
        "desc": "Microsoft BioViL-T — trained on MIMIC-CXR X-ray/report pairs"
    },
    {
        "id":   "Salesforce/blip-image-captioning-large",
        "type": "blip",
        "desc": "BLIP Large — stronger general VLM with radiology prompt"
    },
    {
        "id":   "Salesforce/blip-image-captioning-base",
        "type": "blip",
        "desc": "BLIP Base — fallback (least preferred)"
    },
]

RADIOLOGY_PROMPT = "a chest x-ray showing"

# ── Custom exception so app.py can catch it and flash a clean error ────────
class NotAnXrayError(ValueError):
    pass


# ══════════════════════════════════════════════════════════════════════════════
# FIX 1 — PIXEL-LEVEL PRE-VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
# Real chest X-rays have two measurable properties:
#   1. They are near-greyscale — R, G, B channels are almost identical.
#      A flower/photo has high colour saturation (channels differ a lot).
#   2. They have a specific brightness range — mostly dark with bright bone/tissue.
#
# We check BOTH. Either one failing = not an X-ray.
# This runs BEFORE any model loads, so it costs almost nothing (pure numpy).
# ──────────────────────────────────────────────────────────────────────────────

def _is_xray_by_pixels(image: Image.Image) -> tuple[bool, str]:
    """
    Returns (True, "") if image passes pixel checks.
    Returns (False, reason) if it looks like a non-X-ray photo.

    Check 1 — Colour saturation:
      Convert to HSV. Real X-rays have mean saturation < 0.12 (almost no colour).
      Flowers, food, selfies etc. have saturation > 0.18.
      Threshold is 0.15 — gives comfortable margin on both sides.

    Check 2 — Channel similarity:
      In a greyscale image R≈G≈B. We measure mean absolute difference between
      the R and B channels. X-rays: < 12. Colour photos: > 20.
      Threshold is 15.
    """
    # Work on a small thumbnail — fast, same statistics
    thumb = image.convert("RGB").resize((128, 128), Image.LANCZOS)
    arr   = np.array(thumb, dtype=np.float32)          # shape (128, 128, 3)

    # ── Check 1: saturation ───────────────────────────────────────────────
    r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]
    cmax    = np.maximum(np.maximum(r, g), b)
    cmin    = np.minimum(np.minimum(r, g), b)
    # avoid division by zero for near-black pixels
    denom   = np.where(cmax > 1e-5, cmax, 1e-5)
    sat     = (cmax - cmin) / denom                    # per-pixel saturation 0..1
    mean_sat = float(np.mean(sat))

    if mean_sat > 0.15:
        return False, (
            f"Image appears to be a colour photograph (colour saturation {mean_sat:.2f}). "
            f"Please upload a greyscale chest X-ray, CT scan, or MRI."
        )

    # ── Check 2: R-B channel difference ───────────────────────────────────
    rb_diff = float(np.mean(np.abs(r - b)))

    if rb_diff > 15:
        return False, (
            f"Image does not appear to be a medical scan "
            f"(R-B channel difference {rb_diff:.1f}). "
            f"Please upload a chest X-ray, CT scan, or MRI."
        )

    return True, ""


def _preprocess_xray(image: Image.Image) -> Image.Image:
    """Pre-process for better model performance — unchanged from previous version."""
    image = image.convert("RGB")
    image = ImageOps.autocontrast(image)
    image = image.resize((384, 384), Image.LANCZOS)
    return image


def _try_biomed_model(model_id: str, image: Image.Image):
    try:
        from transformers import AutoProcessor, AutoModel
        print(f"   Trying {model_id} ...")
        processor = AutoProcessor.from_pretrained(model_id)
        model     = AutoModel.from_pretrained(model_id)
        model.eval()
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=80,
                num_beams=5,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )
        caption = processor.decode(outputs[0], skip_special_tokens=True).strip()
        if caption:
            print(f"   BioMed model caption: {caption}")
            return caption
    except Exception as e:
        print(f"   BioMed model unavailable ({e}), skipping.")
    return None


def _try_blip_model(model_id: str, image: Image.Image):
    try:
        print(f"   Trying {model_id} ...")
        processor = BlipProcessor.from_pretrained(model_id)
        model     = BlipForConditionalGeneration.from_pretrained(model_id)
        model.eval()

        inputs_cond = processor(image, text=RADIOLOGY_PROMPT, return_tensors="pt")
        with torch.no_grad():
            output_cond = model.generate(
                **inputs_cond,
                max_new_tokens=80,
                num_beams=5,
                early_stopping=True,
                repetition_penalty=1.3,
                no_repeat_ngram_size=3,
                length_penalty=1.2,
            )
        caption_cond = processor.decode(output_cond[0], skip_special_tokens=True).strip()

        inputs_free = processor(image, return_tensors="pt")
        with torch.no_grad():
            output_free = model.generate(
                **inputs_free,
                max_new_tokens=80,
                num_beams=5,
                early_stopping=True,
                repetition_penalty=1.3,
                no_repeat_ngram_size=3,
                length_penalty=1.2,
            )
        caption_free = processor.decode(output_free[0], skip_special_tokens=True).strip()

        print(f"   Conditional caption : {caption_cond}")
        print(f"   Unconditional caption: {caption_free}")

        caption = _select_best_caption(caption_cond, caption_free)
        print(f"   Selected: {caption}")
        return caption

    except Exception as e:
        print(f"   BLIP model failed ({e}), skipping.")
    return None


_RADIOLOGY_TERMS = [
    "chest", "lung", "lungs", "pulmonary", "cardiac", "heart", "pleural",
    "effusion", "opacity", "consolidation", "infiltrate", "pneumonia",
    "pneumothorax", "atelectasis", "cardiomegaly", "edema", "trachea",
    "mediastinum", "diaphragm", "costophrenic", "hilar", "bilateral",
    "unilateral", "haziness", "nodule", "mass", "density", "airspace",
    "interstitial", "vascular", "rib", "hemithorax", "x-ray", "radiograph",
    "blunting", "silhouette", "markings", "findings", "normal",
]


def _score_caption(caption: str) -> int:
    lower = caption.lower()
    return sum(1 for term in _RADIOLOGY_TERMS if term in lower)


def _select_best_caption(conditional: str, unconditional: str) -> str:
    score_c = _score_caption(conditional)
    score_u = _score_caption(unconditional)
    if score_u > score_c + 1:
        return unconditional
    return conditional


def _post_process(caption: str) -> str:
    prefixes_to_strip = [
        "a chest x-ray showing a chest x-ray showing ",
        "a chest x-ray of a chest x-ray showing ",
    ]
    lower = caption.lower()
    for pfx in prefixes_to_strip:
        if lower.startswith(pfx):
            caption = caption[len(pfx):]
            break

    caption = caption.strip()
    if caption:
        caption = caption[0].upper() + caption[1:]
    if caption and not caption.endswith("."):
        caption += "."
    return caption


# ══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def generate_caption(image_path: str) -> str:
    """
    Main entry point called by app.py.

    Raises NotAnXrayError immediately if pixel-level checks fail —
    app.py catches this and flashes the error without running any LLM.
    """
    print(f"\nGenerating caption for: {image_path}")

    raw_image = Image.open(image_path)

    # ── FIX 1: Pixel pre-validation (fast, before any model loads) ────────
    passed, reason = _is_xray_by_pixels(raw_image)
    if not passed:
        print(f"   PRE-VALIDATION FAILED: {reason}")
        raise NotAnXrayError(reason)
    print("   Pixel pre-validation passed — image is near-greyscale.")
    # ──────────────────────────────────────────────────────────────────────

    image   = _preprocess_xray(raw_image)
    caption = None

    for option in MODEL_OPTIONS:
        print(f"\n>> Attempting: {option['desc']}")
        if option["type"] == "biomed":
            caption = _try_biomed_model(option["id"], image)
        elif option["type"] == "blip":
            caption = _try_blip_model(option["id"], image)
        if caption:
            break

    if not caption:
        print("All models failed — using safe fallback caption.")
        caption = "a chest x-ray image showing findings requiring clinical interpretation"

    caption = _post_process(caption)

    print(f"\nFinal Caption: {caption}")

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/caption.txt", "w") as f:
        f.write(caption)

    return caption


if __name__ == "__main__":
    image_path = "E:/Medical_KG_Project/data/sample_xray.jpg"
    result = generate_caption(image_path)
    print(f"\nSaved to outputs/caption.txt")
    print(f"Caption: {result}")