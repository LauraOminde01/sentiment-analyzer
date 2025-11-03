import streamlit as st
import pandas as pd
import pickle
import re
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# -----------------------------
# ✅ MUST BE FIRST STREAMLIT COMMAND
# -----------------------------
st.set_page_config(page_title="IMDb Sentiment Analyzer 🎬", page_icon="🎭", layout="wide")

# -----------------------------
# Load model and vectorizer
# -----------------------------
@st.cache_resource
def load_model():
    model = pickle.load(open('sentiment_model.pkl', 'rb'))
    vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
    return model, vectorizer

model, vectorizer = load_model()

# -----------------------------
# Load and prepare data
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("IMDB Dataset.csv")
    return df

df = load_data()

# -----------------------------
# Helper function to clean text
# -----------------------------
def clean_text(text):
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower().strip()
    return text

# -----------------------------
# App Layout
# -----------------------------
st.title("🎬 IMDb Movie Review Sentiment Analyzer")
st.markdown("Analyze movie reviews instantly and visualize audience sentiment trends.")

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to:", ["Sentiment Prediction", "Dataset Insights", "Word Clouds"])

# -----------------------------
# Page 1: Sentiment Prediction
# -----------------------------
if page == "Sentiment Prediction":
    st.subheader("✍️ Enter a Movie Review")
    user_input = st.text_area("Type your review below:")

    if st.button("Analyze Sentiment"):
        if user_input.strip() == "":
            st.warning("Please enter a movie review.")
        else:
            cleaned = clean_text(user_input)
            vec = vectorizer.transform([cleaned])
            pred = model.predict(vec)[0]
            sentiment = "Positive 😊" if pred == 1 else "Negative 😞"

            st.subheader("Prediction Result:")
            st.success(sentiment)

# -----------------------------
# Page 2: Dataset Insights
# -----------------------------
elif page == "Dataset Insights":
    st.subheader("📊 Sentiment Distribution in IMDb Dataset")

    fig, ax = plt.subplots(figsize=(6,4))
    sns.countplot(x='sentiment', data=df, hue='sentiment', palette='coolwarm', legend=False, ax=ax)
    plt.title('Distribution of Sentiments')
    plt.xlabel('Sentiment')
    plt.ylabel('Number of Reviews')
    st.pyplot(fig)

    # Add percentages
    st.write("### Percentage Breakdown")
    sentiment_counts = df['sentiment'].value_counts(normalize=True) * 100
    st.write(sentiment_counts.map("{:.2f}%".format))

# -----------------------------
# Page 3: Word Clouds
# -----------------------------
elif page == "Word Clouds":
    st.subheader("☁️ Word Clouds for Positive and Negative Reviews")

    positive_text = " ".join(df[df['sentiment']=='positive']['review'])
    negative_text = " ".join(df[df['sentiment']=='negative']['review'])

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Positive Reviews**")
        wordcloud_pos = WordCloud(width=800, height=400, background_color='white', colormap='Greens').generate(positive_text)
        fig_pos, ax_pos = plt.subplots()
        ax_pos.imshow(wordcloud_pos, interpolation='bilinear')
        ax_pos.axis('off')
        st.pyplot(fig_pos)

    with col2:
        st.markdown("**Negative Reviews**")
        wordcloud_neg = WordCloud(width=800, height=400, background_color='white', colormap='Reds').generate(negative_text)
        fig_neg, ax_neg = plt.subplots()
        ax_neg.imshow(wordcloud_neg, interpolation='bilinear')
        ax_neg.axis('off')
        st.pyplot(fig_neg)

