
import pandas as pd

DATA_FILE = "data/landmarks.csv"
OUTPUT_FILE = "data/landmarks_common_123.csv"

df = pd.read_csv(DATA_FILE)

letters = ["Z", "Ž"]
label = "J"
person = 1

subset = df[
    (df["gesture"] == label) &
    (df["person_id"] == person)
]

details = (
    subset.groupby("session_id")
    .agg(
        frames=("frame_number", "count"),
        first_frame=("frame_number", "min"),
        last_frame=("frame_number", "max")
    )
)

print(details)
