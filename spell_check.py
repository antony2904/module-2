from spellchecker import SpellChecker

spell = SpellChecker()

words = ["python", "speling", "mispelled", "algoritm", "recieve"]

spell.word_frequency.load_words(["spacy", "nltk", "fastapi", "aluva"]) 

# Find words not in the dictionary
misspelled = spell.unknown(words)

for word in misspelled:
    print(f"Misspelled: {word}")
    print(f"  Best correction: {spell.correction(word)}")
    print(f"  All candidates:  {spell.candidates(word)}\n")


import re
from spellchecker import SpellChecker

spell = SpellChecker()


def correct_sentence(text):
    tokens = re.findall(r"\w+|[^\w\s]", text)
    corrected_tokens = []

    for token in tokens:
        if token.isalpha():
            fixed = spell.correction(token.lower()) or token
            # Preserve original capitalization if the word was capitalized
            if token[0].isupper():
                fixed = fixed.capitalize()
            corrected_tokens.append(fixed)
        else:
            corrected_tokens.append(token)

    # Rejoin words and attach punctuation cleanly
    result = re.sub(r"\s+([?.!,;:])", r"\1", " ".join(corrected_tokens))
    return result


sentence = "Pythn is a gret langauge for natural langauge procesing!"
print("Original: ", sentence)
print("Corrected:", correct_sentence(sentence))