
import re
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD


class SemanticAnalysis:

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=5000
        )

    # --------------------------------------------------
    # 1. Convert sentences into TF-IDF vectors
    # --------------------------------------------------

    def vectorize_sentences(self, sentences):

        self.matrix = self.vectorizer.fit_transform(sentences)

        return self.matrix

    # --------------------------------------------------
    # 2. Calculate semantic similarity between sentences
    # --------------------------------------------------

    def calculate_similarity(self, sentences):

        matrix = self.vectorize_sentences(sentences)

        similarity = cosine_similarity(matrix)

        return similarity

    # --------------------------------------------------
    # 3. Calculate average similarity across transcript
    # --------------------------------------------------

    def average_similarity(self, sentences):

        similarity = self.calculate_similarity(sentences)

        if len(sentences) < 2:
            return 0.0

        # Exclude diagonal (each sentence compared with itself)
        upper_triangle = similarity[
            np.triu_indices(len(sentences), k=1)
        ]

        return float(np.mean(upper_triangle))

    # --------------------------------------------------
    # 4. Extract most important keywords
    # --------------------------------------------------

    def extract_keywords(self, sentences, top_n=20):

        matrix = self.vectorize_sentences(sentences)

        scores = np.asarray(matrix.mean(axis=0)).flatten()

        words = self.vectorizer.get_feature_names_out()

        keyword_scores = pd.DataFrame({
            "keyword": words,
            "score": scores
        })

        return keyword_scores.sort_values(
            "score", ascending=False
        ).head(top_n).reset_index(drop=True)

    # --------------------------------------------------
    # 5. Find sentences most similar to a given topic
    # --------------------------------------------------

    def find_topic_sentences(
        self, sentences, topic, threshold=0.15
    ):

        matrix = self.vectorize_sentences(sentences)

        topic_vector = self.vectorizer.transform([topic])

        similarities = cosine_similarity(
            matrix, topic_vector
        ).flatten()

        results = pd.DataFrame({
            "sentence": sentences,
            "similarity": similarities
        })

        return results[
            results["similarity"] >= threshold
        ].sort_values(
            "similarity", ascending=False
        ).reset_index(drop=True)

    # --------------------------------------------------
    # 6. Compare two earnings call transcripts
    # --------------------------------------------------

    def compare_transcripts(self, sentences_a, sentences_b):

        all_sentences = sentences_a + sentences_b

        matrix = self.vectorizer.fit_transform(all_sentences)

        matrix_a = matrix[:len(sentences_a)]
        matrix_b = matrix[len(sentences_a):]

        similarity = cosine_similarity(
            matrix_a.mean(axis=0),
            matrix_b.mean(axis=0)
        )[0][0]

        return float(similarity)
