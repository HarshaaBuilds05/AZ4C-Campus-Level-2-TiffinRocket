
"""Text preprocessing utilities for customer reviews."""

import re
import unicodedata


def clean_text(text: str) -> str:
    """
    Normalise customer review text before feature extraction.

    Handles:
    - Missing or non-string input
    - Unicode normalisation
    - Lowercase conversion
    - URL replacement
    - Excessive whitespace
    """

    if text is None:
        return ""

    if not isinstance(text, str):
        text = str(text)

    # 1. Standardise Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # 2. Convert text to lowercase
    text = text.casefold()

    # 3. Replace URLs with a common marker
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)

    # 4. Normalise repeated punctuation
    text = re.sub(r"([!?.,])\1+", r"\1", text)

    # 5. Remove unnecessary whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text
