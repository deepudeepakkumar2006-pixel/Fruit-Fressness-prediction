def format_prediction(predicted_class):
    if "__" in predicted_class:
        food, status = predicted_class.split("__", 1)
        return food.replace("_", " ").title(), status.capitalize()

    if "_" in predicted_class:
        food, status = predicted_class.rsplit("_", 1)

        if status.lower() in ["fresh", "rotten"]:
            return food.replace("_", " ").title(), status.capitalize()

    if predicted_class.lower() in ["ripe", "unripe", "overripe", "rotten"]:
        return "Banana", predicted_class.capitalize()

    return predicted_class.replace("_", " ").title(), "Unknown"
