
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english"))
stop_words = stop_words - {"not", "no", "nor"}

stemmer = PorterStemmer()

def clean_text(text):

    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    words = text.split()

    cleaned_words = []

    for word in words:

        if word not in stop_words:

            stemmed_word = stemmer.stem(word)
            cleaned_words.append(stemmed_word)

    return ' '.join(cleaned_words)
