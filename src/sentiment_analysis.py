import re
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import numpy as np

def transcript_to_sentences(text):
    # Remove speaker labels (e.g. "Liz Shea:", "Operator:")
    text = re.sub(
        r'(?m)^[A-Z][A-Za-z .\'-]*:\s*',
        '',
        text
    )

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # Split into sentences
    sentences = re.split(r'(?<=[!?])\s+|(?<!\d)\.(?!\d)\s+', text)

    # Clean and remove empty sentences
    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    return sentences

def calculate_sentiment(sentences):
    analyzer = SentimentIntensityAnalyzer()

    scores = [
        analyzer.polarity_scores(sentence)
        for sentence in sentences
    ]

    positive = sum(1 for s in scores if s['compound'] >= 0.05)
    negative = sum(1 for s in scores if s['compound'] <= -0.05)
    neutral = sum(1 for s in scores if -0.05 < s['compound'] < 0.05)

    total = len(scores)

    return {
        'positive': positive / total,
        'negative': negative / total,
        'neutral': neutral / total,
        'overall_sentiment': np.mean([s['compound'] for s in scores]),
        'positive_percentage': positive / total * 100,
        'negative_percentage': negative / total * 100,
        'neutral_percentage': neutral / total * 100
    }