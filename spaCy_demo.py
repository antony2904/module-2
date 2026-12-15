import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("The runners were changing their studies for better results.")

print([(token.text, token.lemma_) for token in doc if not token.is_punct])
# Output: [('The', 'the'), ('runners', 'runner'), ('were', 'be'), ('changing', 'change'), ...]



nlp = spacy.load("en_core_web_sm")
doc = nlp("Natural language processing is a key part of modern AI.")



filtered = [token.text for token in doc if not token.is_stop and not token.is_punct]
print(filtered)
# Output: ['Natural', 'language', 'processing', 'key', 'modern', 'AI']