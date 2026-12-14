from nltk.stem import PorterStemmer, WordNetLemmatizer
import nltk
nltk.download('wordnet')
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

words = ["changing", "studies", "better", "running","travelling","riding","comming"]

print("Stems: ", [stemmer.stem(w) for w in words])
# Output: ['chang', 'studi', 'better', 'run']

# WordNetLemmatizer defaults to pos="n" (noun); pass pos="v" or "a" for verbs/adjectives
print("Lemmas:", [
    lemmatizer.lemmatize("changing", pos="v"),
    lemmatizer.lemmatize("studies", pos="a"),
    lemmatizer.lemmatize("better", pos="a"),
    lemmatizer.lemmatize("running", pos="v"),
    lemmatizer.lemmatize("travelling", pos="v"),
    lemmatizer.lemmatize("riding", pos="a"),
    lemmatizer.lemmatize("comming", pos="v"),



])
# Output: ['change', 'study', 'good', 'run']


