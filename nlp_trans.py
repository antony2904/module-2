from transformers import pipeline

classifier = pipeline("sentiment-analysis")
#result = classifier("Oh great, another two-hour flight delay.")
result = classifier("I love learning Artificial Intelligence!")

print(result)
# Output: [{'label': 'NEGATIVE', 'score': 0.99...}]