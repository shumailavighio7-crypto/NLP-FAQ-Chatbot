import json
import nltk
import string

from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import os

print("Current Working Directory:")
print(os.getcwd())

print("\nFiles in this directory:")
print(os.listdir())


# Download tokenizer

import nltk

nltk.download('punkt')
nltk.download('punkt_tab')
# Load FAQs
with open("faq_data.json", "r") as file:
    faqs = json.load(file)

questions = [faq["question"] for faq in faqs]

# Text preprocessing
def preprocess(text):
    text = text.lower()

    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word not in string.punctuation
    ]

    return " ".join(tokens)

processed_questions = [
    preprocess(q)
    for q in questions
]

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer()

faq_vectors = vectorizer.fit_transform(
    processed_questions
)

print("\n===== FAQ Chatbot =====")
print("Type 'exit' to quit.\n")

while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Bot: Goodbye!")
        break

    processed_input = preprocess(
        user_input
    )

    user_vector = vectorizer.transform(
        [processed_input]
    )

    similarity = cosine_similarity(
        user_vector,
        faq_vectors
    )

    best_match_index = similarity.argmax()

    best_score = similarity[0][best_match_index]

    if best_score > 0.2:
        print(
            "Bot:",
            faqs[best_match_index]["answer"]
        )
    else:
        print(
            "Bot: Sorry, I don't understand that question."
        )

