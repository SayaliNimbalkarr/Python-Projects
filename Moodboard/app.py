import streamlit as st
import pandas as pd
import os
import random
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import nltk
from nltk.corpus import stopwords

# Download stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# ------------------------
# Helper functions
# ------------------------
def clean_text(text):
    text = text.lower()
    text = ''.join(ch for ch in text if ch.isalnum() or ch.isspace())
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

# ------------------------
# Load dataset & train model
# ------------------------
df = pd.read_csv("emotion.csv")  # make sure this CSV is in the same folder
df = df.rename(columns={'Text':'text', 'Emotion':'emotion'})
df['clean_text'] = df['text'].astype(str).apply(clean_text)

vectorizer = TfidfVectorizer(max_features=5000)
X_vec = vectorizer.fit_transform(df['clean_text'])
y = df['emotion']

model = LogisticRegression(max_iter=200)
model.fit(X_vec, y)

# ------------------------
# Emotion to image mapping
# ------------------------
emotion_to_folder = {
    'joy': 'images/joy',
    'sadness': 'images/sadness',
    'anger': 'images/anger',
    'fear': 'images/fear',
    'love': 'images/love',
    'surprise': 'images/surprise',
    'neutral': 'images/neutral'
}

def display_moodboard(emotion):
    folder = emotion_to_folder.get(emotion)
    if folder and os.path.exists(folder):
        images = random.sample(os.listdir(folder), min(3, len(os.listdir(folder))))
        for img_name in images:
            img_path = os.path.join(folder, img_name)
            st.image(img_path)
    else:
        st.write(f"No images found for emotion: {emotion}")

# ------------------------
# Streamlit UI
# ------------------------
st.title("🎭 AI Moodboard Generator")
user_input = st.text_area("Type something that reflects your mood:")

if st.button("Generate Moodboard"):
    cleaned = clean_text(user_input)
    vec = vectorizer.transform([cleaned])
    emotion = model.predict(vec)[0]
    st.subheader(f"🧠 Detected Emotion: {emotion.upper()}")
    display_moodboard(emotion)
