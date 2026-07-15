from rdflib import Graph, URIRef, Namespace

def build_graph():
    g   = Graph()
    ex  = Namespace("http://example.org/")

    # Read all triplets — one per line, format: (subject, relation, object)
    with open("outputs/triplet.txt", "r") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]

    added = 0
    for line in lines:
        try:
            # Strip outer parentheses and split on comma
            clean = line.replace("(", "").replace(")", "").replace('"', "")
            parts = [p.strip() for p in clean.split(",")]

            if len(parts) != 3:
                print(f"⚠️  Skipping malformed triplet: {line}")
                continue

            subject, relation, obj = parts

            s = URIRef(ex + subject.replace(" ", "_"))
            r = URIRef(ex + relation.replace(" ", "_"))
            o = URIRef(ex + obj.replace(" ", "_"))

            g.add((s, r, o))
            added += 1

        except Exception as e:
            print(f"⚠️  Error parsing triplet '{line}': {e}")
            continue

    # Save graph
    g.serialize(destination="outputs/knowledge_graph.ttl", format="turtle")

    print(f"\n✅ Knowledge Graph created with {added} triplet(s).")
    print("Saved as outputs/knowledge_graph.ttl")


if __name__ == "__main__":
    build_graph()