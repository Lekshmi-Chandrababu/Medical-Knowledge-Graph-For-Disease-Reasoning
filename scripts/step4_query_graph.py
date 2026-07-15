from rdflib import Graph
import requests

OPENROUTER_API_KEY = "YOUR_OPENROUTER_API_KEY"   # ←←← PUT YOUR REAL OPENROUTER KEY HERE

def query_graph():
    g = Graph()
    g.parse("outputs/knowledge_graph.ttl", format="turtle")

    query = """SELECT ?s ?p ?o WHERE { ?s ?p ?o . }"""
    results = list(g.query(query))

    triplets_text = "\n".join([
        f"({str(s).split('/')[-1].replace('_',' ')}, "
        f"{str(p).split('/')[-1].replace('_',' ')}, "
        f"{str(o).split('/')[-1].replace('_',' ')})"
        for s, p, o in results
    ])

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }

    prompt = f"""
You are a medical AI assistant. Based on the following medical knowledge triplets
extracted from a chest X-ray and radiology report, predict the most likely disease.

Triplets:
{triplets_text}

Return your response in EXACTLY this format with no extra text:
Disease: [Disease Name]
Confidence: [a number between 50 and 99]
Explanation: [2-3 sentence explanation]
"""

    data = {
        "model": "openai/gpt-3.5-turbo",
        "messages": [{"role": "user", "content": prompt}]
    }

    response = requests.post(url, headers=headers, json=data)
    raw = response.json()["choices"][0]["message"]["content"].strip()

    disease = "Unknown"
    confidence = 70
    explanation = ""

    for line in raw.split("\n"):
        line = line.strip()
        if line.startswith("Disease:"):
            disease = line.split("Disease:", 1)[1].strip()
        elif line.startswith("Confidence:"):
            try:
                confidence = int(''.join(filter(str.isdigit, line))) 
                confidence = max(50, min(99, confidence))
            except:
                pass
        elif line.startswith("Explanation:"):
            explanation = line.split("Explanation:", 1)[1].strip()

    query_text = f"Disease: {disease}\nConfidence: {confidence}%\nExplanation: {explanation}"

    print(f"✅ Predicted Disease: {disease} ({confidence}%)")
    return disease, query_text, confidence


def llm_compare_progression(prev_triplet, curr_triplet, prev_disease, curr_disease):
    """Compares previous and current visit using LLM"""
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }

    prompt = f"""
You are a senior radiologist. Compare the two visits and tell if the condition Improved, Worsened, or is Stable.

Previous Visit:
Disease: {prev_disease}
Triplets: {prev_triplet}

Current Visit:
Disease: {curr_disease}
Triplets: {curr_triplet}

Return EXACTLY this format:
Progression: [Improved / Worsened / Stable]
Reason: [One clear sentence explaining the change]
"""

    data = {
        "model": "openai/gpt-3.5-turbo",
        "messages": [{"role": "user", "content": prompt}]
    }

    try:
        response = requests.post(url, headers=headers, json=data)
        raw = response.json()["choices"][0]["message"]["content"].strip()

        progression = "Stable"
        reason = "No significant change detected."

        for line in raw.split("\n"):
            if line.startswith("Progression:"):
                val = line.split(":", 1)[1].strip().lower()
                if "worsen" in val:
                    progression = "Worsened"
                elif "improv" in val:
                    progression = "Improved"
            elif line.startswith("Reason:"):
                reason = line.split(":", 1)[1].strip()

        return progression, reason

    except Exception as e:
        return "Stable", f"Comparison failed: {str(e)}"


if __name__ == "__main__":
    disease, text, conf = query_graph()
    print(text)