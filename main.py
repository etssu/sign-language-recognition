
import pandas as pd

DATA_FILE = "data/landmarks.csv"
OUTPUT_FILE = "data/landmarks_common_123.csv"

df = pd.read_csv(DATA_FILE)

# Только динамические жесты
dynamic_df = df[df["gesture_type"] == "dynamic"]

# Жесты, общие для всех трёх персон
common_gestures = (
    set(dynamic_df[dynamic_df["person_id"] == 1]["gesture"].unique())
    & set(dynamic_df[dynamic_df["person_id"] == 2]["gesture"].unique())
    & set(dynamic_df[dynamic_df["person_id"] == 3]["gesture"].unique())
)

print("Common gestures:", len(common_gestures))
print(sorted(common_gestures))

# Оставляем только общие жесты трёх персон
common_df = dynamic_df[
    (dynamic_df["person_id"].isin([1, 2, 3]))
    & (dynamic_df["gesture"].isin(common_gestures))
].copy()

# Проверяем количество жестов у каждой персоны
print("\nGestures per person:")
print(common_df.groupby("person_id")["gesture"].nunique())

# Сохраняем
common_df.to_csv(OUTPUT_FILE, index=False)

print("\nSaved:", OUTPUT_FILE)
