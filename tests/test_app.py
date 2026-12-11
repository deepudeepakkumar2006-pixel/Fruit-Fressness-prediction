from prediction_utils import format_prediction


def test_prediction_formatting():
    food, status = format_prediction("apple__fresh")

    assert food == "Apple"
    assert status == "Fresh"


def test_prediction_formatting_rotten():
    food, status = format_prediction("banana__rotten")

    assert food == "Banana"
    assert status == "Rotten"