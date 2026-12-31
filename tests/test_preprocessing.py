
from reviews.preprocessing import clean_text


def test_lowercase_conversion():
    assert clean_text("MY FOOD IS COLD") == "my food is cold"


def test_extra_spaces():
    assert clean_text("food    was   cold") == "food was cold"


def test_url_replacement():
    result = clean_text("Check https://example.com/order")
    assert result == "check URL"


def test_repeated_punctuation():
    assert clean_text("Food was cold!!!") == "food was cold!"


def test_none_input():
    assert clean_text(None) == ""


def test_empty_input():
    assert clean_text("") == ""


def test_negation_is_preserved():
    assert clean_text("Food is NOT good") == "food is not good"


def test_hinglish_is_preserved():
    assert clean_text("Khana bilkul thanda tha") == (
        "khana bilkul thanda tha"
    )
