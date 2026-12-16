
import pandas as pd
from pathlib import Path

# Positive customer reviews
positive_reviews = [
    "I love this product",
    "Excellent quality and great service",
    "Very happy with my purchase",
    "The product works perfectly",
    "Amazing experience and fast delivery",
    "Highly recommended product",
    "Fantastic quality",
    "I am extremely satisfied",
    "Wonderful customer service",
    "Best product I have ever purchased",
    "The quality is excellent",
    "Very useful and reliable product",
    "Delivery was quick and easy",
    "I really enjoyed using this product",
    "Great value for money",
    "Outstanding customer support",
    "Beautiful design and excellent performance",
    "I am very pleased with the result",
    "Perfect product and excellent packaging",
    "Really good experience",
    "The service was wonderful",
    "This product exceeded my expectations",
    "Very comfortable and easy to use",
    "Brilliant product, I love it",
    "Everything was perfect"
]

# Negative customer reviews
negative_reviews = [
    "I hate this product",
    "Very poor quality",
    "Terrible customer service",
    "I am disappointed with my purchase",
    "The product stopped working",
    "Worst experience ever",
    "Very bad product",
    "I am extremely unhappy",
    "The delivery was very late",
    "Not worth the money",
    "Poor packaging and damaged product",
    "I will never buy this again",
    "The product is useless",
    "Very disappointing experience",
    "Customer support was terrible",
    "The quality is awful",
    "I received a broken product",
    "Very slow delivery",
    "I regret buying this product",
    "Completely dissatisfied",
    "The product did not work properly",
    "Very uncomfortable to use",
    "Bad quality and poor service",
    "This was a waste of money",
    "I am not happy with the result"
]

# Neutral customer reviews
neutral_reviews = [
    "The product arrived yesterday",
    "The package contains two items",
    "I received the product today",
    "The product is available in three colours",
    "The delivery took three days",
    "The item is made of plastic",
    "The package was delivered this morning",
    "The product has a blue colour",
    "I purchased this item last week",
    "The product weighs two kilograms",
    "The box contains a user manual",
    "The item was delivered to my address",
    "The product has a one year warranty",
    "I ordered this product online",
    "The package arrived at my home",
    "The product is available online",
    "The item has five different sizes",
    "I bought this yesterday",
    "The product comes in a small box",
    "The delivery date was Monday",
    "The product has a serial number",
    "The order contains one product",
    "The package was sent by courier",
    "I received an email about my order",
    "The item is currently in stock"
]

# Combine all reviews
data = {
    "review": positive_reviews + negative_reviews + neutral_reviews,
    "sentiment": (
        ["Positive"] * len(positive_reviews)
        + ["Negative"] * len(negative_reviews)
        + ["Neutral"] * len(neutral_reviews)
    )
}

# Create a DataFrame
df = pd.DataFrame(data)

# Create the data folder if it does not exist
Path("data").mkdir(exist_ok=True)

# Save the dataset as CSV
df.to_csv("data/reviews.csv", index=False)

print("Dataset created successfully!")
print("Total reviews:", len(df))
print(df.head())
print("\nSentiment distribution:")
print(df["sentiment"].value_counts())
