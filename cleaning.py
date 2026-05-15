import pandas as pd

df = pd.read_csv("data/youtube_shorts_tiktok_trends_2025.csv")

columns_to_keep = [
    "platform",
    "publish_date_approx",
    "upload_hour",
    "engagement_rate",
    "engagement_total",
    "views"
]
df = df[columns_to_keep]
df = df[df["platform"] == "TikTok"]

# Convert publish_date_approx to datetime
df["publish_date_approx"] = pd.to_datetime(df["publish_date_approx"], errors="coerce")
df["day_of_week"] = df["publish_date_approx"].dt.day_name()

# DATA VALIDATION
print("Initial rows:", len(df))
before_dropna = len(df)
df = df.dropna(subset=["upload_hour", "engagement_rate"])
after_dropna = len(df)
print("Rows removed due to missing values:", before_dropna - after_dropna)

# Keep only valid upload_hour (0–23)
before_range = len(df)
df = df[(df["upload_hour"] >= 0) & (df["upload_hour"] <= 23)]
after_range = len(df)
print("Rows removed due to invalid upload_hour:", before_range - after_range)

print("Final rows:", len(df))

# Save cleaned dataset
df.to_csv("data/cleaned_tiktok_data.csv", index=False)