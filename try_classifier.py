
from reviews import classify

reviews = [
    "The biryani was ice cold.",
    "The rider shouted at me.",
    "My app crashed during payment.",
    "Delivery took 90 minutes.",
    "Loved the food. Amazing experience!",
    "Khana bilkul thanda tha.",
    "Great, only 90 minutes late!",
    "The food tasted terrible.",
]

predictions = classify(reviews)

for review, prediction in zip(reviews, predictions):
    print("\nReview:", review)
    print("Theme:", prediction["theme"])
    print("Sentiment:", prediction["sentiment"])
