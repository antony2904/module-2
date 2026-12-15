import nltk
nltk.download("vader_lexicon")
from nltk.sentiment import SentimentIntensityAnalyzer

sia = SentimentIntensityAnalyzer()
#scores = sia.polarity_scores("The camera is amazing, though the battery life is disappointing.")
#scores = sia.polarity_scores("The car is nice, though the petrol life is disappointing.")
scores = sia.polarity_scores("I love learning Artificial Intelligence!")


print(scores)
# Output: {'neg': 0.219, 'neu': 0.511, 'pos': 0.270, 'compound': 0.1779}