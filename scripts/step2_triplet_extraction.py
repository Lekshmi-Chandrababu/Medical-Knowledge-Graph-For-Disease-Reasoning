import requests
import os
import json

OPENROUTER_API_KEY = "YOUR_OPENROUTER_API_KEY"   # ← Put your key here


def extract_triplet(caption, report=""):
    combined_text = f"Image Caption: {caption}\nClinical Report: {report}"

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "Medical-KG-Project"
    }

    prompt = f"""You are a medical knowledge extraction AI specialising in chest radiology.

Your task is to extract exactly 5 medical knowledge triplets from the chest X-ray information below.

INFORMATION
{combined_text}

STRICT EXTRACTION RULES

STEP 1 - Identify the DOMINANT FINDING
  Read the caption and report carefully.
  Identify the single most clinically significant abnormality mentioned
  (e.g. "pleural effusion", "consolidation", "pneumothorax", "cardiomegaly").
  If no abnormality is present, use the most prominent anatomical observation.

STEP 2 - Allocate your 5 triplets as follows:
  Triplet 1 - PRIMARY:         The dominant finding itself (what it IS or what it SHOWS)
  Triplet 2 - LOCATION:        Where the dominant finding is located (anatomical site)
  Triplet 3 - EFFECT:          What the dominant finding causes, indicates, or suggests clinically
  Triplet 4 - SECONDARY:       A secondary finding or supporting observation from the report
  Triplet 5 - DIAGNOSIS LINK:  The likely disease or condition the dominant finding points to

STEP 3 - Constraints for every triplet:
  - subject = specific anatomical structure, disease name, or finding (NOT generic like "lung")
  - relation = one of: shows, causes, indicates, has_finding, located_in, suggests, is_consistent_with
  - object   = a precise clinical observation or diagnosis
  - Do NOT use vague fillers like "abnormal finding" or "normal appearance"
  - Do NOT repeat the same subject-object pair
  - If the report says "normal" for a structure, SKIP it - only use normal findings if nothing abnormal exists

OUTPUT FORMAT
Return ONLY a valid JSON array. No explanation, no markdown, no extra text.

[
  {{"subject": "...", "relation": "...", "object": "..."}},
  {{"subject": "...", "relation": "...", "object": "..."}},
  {{"subject": "...", "relation": "...", "object": "..."}},
  {{"subject": "...", "relation": "...", "object": "..."}},
  {{"subject": "...", "relation": "...", "object": "..."}}
]

EXAMPLE - for "moderate right pleural effusion with compressive atelectasis":
[
  {{"subject": "pleural effusion", "relation": "shows", "object": "moderate fluid accumulation"}},
  {{"subject": "pleural effusion", "relation": "located_in", "object": "right hemithorax"}},
  {{"subject": "pleural effusion", "relation": "causes", "object": "compressive atelectasis"}},
  {{"subject": "right lower lobe", "relation": "has_finding", "object": "volume loss"}},
  {{"subject": "pleural effusion", "relation": "suggests", "object": "exudative or transudative process"}}
]
"""

    data = {
        "model": "openai/gpt-3.5-turbo",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a radiology knowledge extraction AI. "
                    "You always return pure JSON arrays with no markdown, "
                    "no explanation, and no extra text. "
                    "You focus on the dominant clinical finding first."
                )
            },
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.2
    }

    response = requests.post(url, headers=headers, json=data)
    result   = response.json()
    raw      = result["choices"][0]["message"]["content"].strip()

    # ── Parse JSON response ────────────────────────────────────────────────
    try:
        clean = raw
        if clean.startswith("```"):
            parts = clean.split("```")
            clean = parts[1] if len(parts) > 1 else parts[0]
            if clean.startswith("json"):
                clean = clean[4:]
        clean = clean.strip()

        triplets = json.loads(clean)

        if not isinstance(triplets, list):
            raise ValueError("Response is not a list")
        for t in triplets:
            if not all(k in t for k in ("subject", "relation", "object")):
                raise ValueError(f"Missing keys in triplet: {t}")

        # Deduplicate - remove repeated subject+object pairs
        seen   = set()
        unique = []
        for t in triplets:
            key = (t["subject"].lower(), t["object"].lower())
            if key not in seen:
                seen.add(key)
                unique.append(t)
        triplets = unique

        # Pad to 5 if deduplication removed entries
        while len(triplets) < 5:
            triplets.append({
                "subject": "chest X-ray",
                "relation": "shows",
                "object": "findings as described above"
            })

        triplets = triplets[:5]

    except Exception as e:
        print(f"Warning: Triplet parse failed ({e}), using fallback")
        triplets = [{"subject": "lung", "relation": "shows", "object": "abnormal finding"}]

    # ── Build display string ───────────────────────────────────────────────
    display_lines = [
        f"({t['subject']}, {t['relation']}, {t['object']})"
        for t in triplets
    ]
    display_str = "\n".join(display_lines)

    print("\nExtracted Triplets:")
    print(display_str)

    # ── Save to outputs/triplet.txt (read by step3_build_graph.py) ─────────
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/triplet.txt", "w") as f:
        f.write(display_str)

    return display_str


# ── Quick test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    caption = "An x-ray of the chest showing blunting of the right costophrenic angle"
    report  = "Moderate right-sided pleural effusion. Left lung is clear. Heart size normal."
    result  = extract_triplet(caption, report)
    print("\nFinal output saved to outputs/triplet.txt")
    print(result)