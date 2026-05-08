from src.fuzzy import compute_fuzzy_features, aggregate_fuzzy_score
import json

s1 = "acme corp"
s2 = "acme corporation"

features = compute_fuzzy_features(s1, s2)
score = aggregate_fuzzy_score(features)

print("Features:", json.dumps(features, indent=2))
print("Aggregated Score:", score)
