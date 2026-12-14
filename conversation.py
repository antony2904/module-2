import random
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# Download NLTK data (run once)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


# 1. NLTK Preprocessor
def nltk_clean(text):
  tokens = word_tokenize(text.lower())
  return [
      stemmer.stem(w) for w in tokens if w.isalpha() and w not in stop_words
  ]


# 2. Define Intents (Tag -> Example Patterns & Bot Responses)
intents = {
    "greeting": {
        "patterns": ["hi", "hello", "hey", "good morning", "is anyone there"],
        "responses": [
            "Hello! How can I help you today?",
            "Hi there! What can I do for you?",
        ],
    },
    "hours": {
        "patterns": [
            "what are your hours",
            "when are you open",
            "opening time",
            "working hours",
        ],
        "responses": ["We are open Monday to Saturday, 9 AM to 6 PM."],
    },
    "pricing": {
        "patterns": [
            "how much does it cost",
            "what is the price",
            "pricing details",
            "fees",
        ],
        "responses": [
            "Our basic plan starts at ₹499/month.",
            "Pricing starts at ₹499/month. Need details on a specific plan?",
        ],
    },
    "goodbye": {
        "patterns": ["bye", "goodbye", "see you later", "exit", "quit"],
        "responses": ["Goodbye! Have a great day.", "See you later!"],
    },
}

# 3. Prepare Training Data (X = patterns, y = intent tags)
X_train = []
y_train = []

for tag, data in intents.items():
  for pattern in data["patterns"]:
    X_train.append(pattern)
    y_train.append(tag)

# 4. Build & Train the Pipeline
model = make_pipeline(
    TfidfVectorizer(tokenizer=nltk_clean, token_pattern=None),
    LogisticRegression(),
)
model.fit(X_train, y_train)


# 5. Prediction Function with Confidence Check
def get_response(user_input, threshold=0.35):
  probs = model.predict_proba([user_input])[0]
  max_prob = max(probs)

  if max_prob < threshold:
    return "Sorry, I didn't understand that. Could you rephrase?"

  predicted_tag = model.classes_[probs.argmax()]
  return random.choice(intents[predicted_tag]["responses"])


# 6. Interactive Chat Loop
print("Bot is ready! Type 'quit' to stop.\n")
while True:
  user_msg = input("You: ")
  if user_msg.lower() in ["quit", "exit"]:
    print("Bot: Goodbye!")
    break

  reply = get_response(user_msg)
  print(f"Bot: {reply}")