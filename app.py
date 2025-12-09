import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from youtube_comment_downloader import YoutubeCommentDownloader
from wordcloud import WordCloud
import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# ------------------ SETTINGS ------------------
st.set_page_config(page_title="YouTube Analyzer", page_icon="🎥", layout="wide")

# ------------------ NLTK -----------------------
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("vader_lexicon")

stop_words = set(stopwords.words("english"))
lemm = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = text.split()
    words = [lemm.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

# ------------------ UI ------------------------
st.title("🎥 YouTube Comment Analyzer Dashboard")
st.write("Enter a YouTube link to extract comments and perform sentiment, wordcloud, and topic modeling.")

url = st.text_input("🔗 Enter YouTube Video URL:")
limit = st.slider("How many comments to scrape?", 200, 2000, 1500, step=100)

if st.button("Analyze"):
    if url.strip() == "":
        st.error("Please enter a valid YouTube link.")
    else:
        st.info("Scraping comments... please wait.")

        # SCRAPING
        downloader = YoutubeCommentDownloader()
        comments = []

        for c in downloader.get_comments_from_url(url, sort_by=0):
            comments.append([c.get("author", ""), c.get("text", "")])
            if len(comments) >= limit:
                break

        df = pd.DataFrame(comments, columns=["author", "comment"])
        st.success(f"Scraped {len(df)} comments!")

        # CLEANING
        df["cleaned"] = df["comment"].apply(clean_text)

        # ------- TABS -------
        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            ["📋 Data Sample", "☁ Word Cloud", "😊 Sentiment", "🔠 Frequent Words", "🧠 Topics"]
        )

        # TAB 1 — DATA
        with tab1:
            st.header("📋 Cleaned Comments")
            st.dataframe(df.head())

        # TAB 2 — WORD CLOUD
        with tab2:
            st.header("☁ Word Cloud")
            text = " ".join(df["cleaned"])
            wc = WordCloud(width=1200, height=600, background_color="white").generate(text)

            fig, ax = plt.subplots(figsize=(12, 6))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            st.pyplot(fig)

        # TAB 3 — SENTIMENT
        with tab3:
            st.header("😊 Sentiment Analysis")

            sia = SentimentIntensityAnalyzer()
            df["sentiment_score"] = df["comment"].apply(lambda x: sia.polarity_scores(x)["compound"])

            def label_sent(x):
                if x > 0.05:
                    return "Positive"
                elif x < -0.05:
                    return "Negative"
                return "Neutral"

            df["sentiment"] = df["sentiment_score"].apply(label_sent)

            st.bar_chart(df["sentiment"].value_counts())

        # TAB 4 — FREQUENT WORDS
        with tab4:
            st.header("🔠 Top 20 Frequent Words")

            all_words = " ".join(df["cleaned"]).split()
            freq = Counter(all_words).most_common(20)

            words = [w for w, c in freq]
            counts = [c for w, c in freq]

            fig2, ax2 = plt.subplots(figsize=(10, 6))
            ax2.barh(words, counts, color="skyblue")
            ax2.invert_yaxis()
            st.pyplot(fig2)

        # TAB 5 — TOPIC MODELING
        with tab5:
            st.header("🧠 Topic Modeling (LDA)")

            cv = CountVectorizer(max_features=5000)
            cv_matrix = cv.fit_transform(df["cleaned"])

            lda = LatentDirichletAllocation(n_components=5, random_state=42)
            lda.fit(cv_matrix)

            terms = cv.get_feature_names_out()

            for i, comp in enumerate(lda.components_):
                topic_words = [terms[idx] for idx in comp.argsort()[-10:]]
                st.markdown(f"### ⭐ Topic {i+1}")
                st.write(", ".join(topic_words))

        # DOWNLOAD FILE
        st.download_button(
            "💾 Download Processed CSV",
            data=df.to_csv(index=False),
            file_name="youtube_comments.csv",
            mime="text/csv"
        )
