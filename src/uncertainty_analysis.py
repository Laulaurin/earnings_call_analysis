import re

UNCERTAINTY_WORDS = [
    "may",
    "might",
    "could",
    "possibly",
    "perhaps",
    "uncertain",
    "uncertainty",
    "unclear",
    "unknown",
    "risk",
    "risks",
    "potentially",
    "depending",
    "subject to",
    "contingent",
    "approximately",
    "estimate",
    "estimates",
    "assume",
    "assumption",
    "likely",
    "unlikely"
]


def calculate_uncertainty(sentences):

    total_sentences = len(sentences)
    uncertainty_sentences = 0
    uncertainty_words_count = 0

    for sentence in sentences:

        sentence_lower = sentence.lower()

        matches = [
            word for word in UNCERTAINTY_WORDS
            if re.search(r'\b' + re.escape(word) + r'\b',
                         sentence_lower)
        ]

        if matches:
            uncertainty_sentences += 1
            uncertainty_words_count += len(matches)

    return {
        "uncertainty_sentences": uncertainty_sentences,
        "uncertainty_words": uncertainty_words_count,
        "uncertainty_percentage": (
            uncertainty_sentences / total_sentences * 100
            if total_sentences else 0
        ),
        "uncertainty_word_frequency": (
            uncertainty_words_count / total_sentences
            if total_sentences else 0
        )
    }