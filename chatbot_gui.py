import json
import nltk
import string
import tkinter as tk

from tkinter import scrolledtext
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')
nltk.download('punkt_tab')

# Load FAQs
with open("faq_data.json", "r", encoding="utf-8") as file:
    faqs = json.load(file)

questions = [faq["question"] for faq in faqs]

def preprocess(text):
    text = text.lower()

    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word not in string.punctuation
    ]

    return " ".join(tokens)

processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(processed_questions)


def get_response():

    user_input = entry.get().strip()

    if user_input == "":
        return

    chat_box.insert(tk.END, f"🧑 You: {user_input}\n\n")

    user_lower = user_input.lower()

    if "hello" in user_lower or "hi" in user_lower:
        response = "👋 Hello! How can I help you today?"

    elif "how are you" in user_lower:
        response = "😊 I am doing great! Thanks for asking."

    elif "your name" in user_lower:
        response = "🤖 I am an NLP FAQ Chatbot."

    elif "thank" in user_lower:
        response = "💖 You're welcome!"

    else:

        processed_input = preprocess(user_input)

        user_vector = vectorizer.transform(
            [processed_input]
        )

        similarity = cosine_similarity(
            user_vector,
            faq_vectors
        )

        best_match = similarity.argmax()

        score = similarity[0][best_match]

        if score > 0.20:
            response = faqs[best_match]["answer"]
        else:
            response = (
                "❌ Sorry! I can answer only questions available in my FAQ database."
            )

    chat_box.insert(
        tk.END,
        f"🤖 Bot: {response}\n\n"
    )

    chat_box.see(tk.END)

    entry.delete(0, tk.END)


# MAIN WINDOW
root = tk.Tk()

root.title("🌸 Smart FAQ Chatbot")
root.geometry("800x650")
root.configure(bg="#F7D6FF")

# HEADER
header = tk.Label(
    root,
    text="🤖 Smart NLP FAQ Chatbot 🌸",
    bg="#C084FC",
    fg="white",
    font=("Arial", 22, "bold"),
    pady=15
)

header.pack(fill=tk.X)

# WELCOME
welcome = tk.Label(
    root,
    text="💬 Ask me anything from the FAQ database!",
    bg="#F7D6FF",
    fg="#6B21A8",
    font=("Arial", 12, "bold")
)

welcome.pack(pady=10)

# FAQ HINTS
hint = tk.Label(
    root,
    text="Try: What is Python? | What is NLP? | Who developed Python?",
    bg="#F7D6FF",
    fg="#9333EA",
    font=("Arial", 10)
)

hint.pack()

# CHAT AREA
chat_box = scrolledtext.ScrolledText(
    root,
    wrap=tk.WORD,
    font=("Calibri", 12),
    bg="white",
    fg="black",
    height=22
)

chat_box.pack(
    padx=15,
    pady=15,
    fill=tk.BOTH,
    expand=True
)

chat_box.insert(
    tk.END,
    "🤖 Welcome! I am your Smart FAQ Chatbot.\n\n"
)

# INPUT FRAME
input_frame = tk.Frame(
    root,
    bg="#F7D6FF"
)

input_frame.pack(
    fill=tk.X,
    padx=10,
    pady=10
)

entry = tk.Entry(
    input_frame,
    font=("Arial", 14),
    bg="white"
)

entry.pack(
    side=tk.LEFT,
    fill=tk.X,
    expand=True,
    padx=(0, 10)
)

send_button = tk.Button(
    input_frame,
    text="🚀 Send",
    command=get_response,
    bg="#EC4899",
    fg="white",
    font=("Arial", 12, "bold"),
    padx=20,
    pady=5,
    relief="flat"
)

send_button.pack(side=tk.RIGHT)

# FOOTER
footer = tk.Label(
    root,
    text="Made with Python + NLP + Tkinter 💜",
    bg="#C084FC",
    fg="white",
    font=("Arial", 10)
)

footer.pack(fill=tk.X)

root.mainloop()