import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

stop_words = set(stopwords.words("english"))

stop_words.discard("is")
#stop_words.add("faster")
stop_words.update(["faster","running","smarter"])

text = "Natural Language Processing is running faster and getting smarter!"

token = word_tokenize(text)
output = [w for w in token if w not in stop_words]
print(output)

