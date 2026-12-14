import joblib
import pandas as pd

from utils.experiment_utils import print_model_results, print_test_train_split
from preprocessing import load_dynamic_data_by_person
from model_evaluation import train_and_evaluate_knn

DATA_FILE = "../data/landmarks_common_123.csv"

df = pd.read_csv(DATA_FILE)
df = df[df["gesture_type"] == "dynamic"]

print("\nAll dynamic gestures:")
print(df.groupby("person_id")["gesture"].nunique())

def run_experiment(include_trajectory):
    print("\nTrajectory:", include_trajectory)

    X_train, X_test, y_train, y_test, train_seq_len, test_seq_len = (
        load_dynamic_data_by_person(
            DATA_FILE,
            [1],
            [2],
            include_trajectory=include_trajectory
        )
    )

    print("\nTrain gestures:")
    print(pd.Series(y_train).value_counts().sort_index())

    print("\nTest gestures:")
    print(pd.Series(y_test).value_counts().sort_index())

    print("\nTrain unique gestures:", len(set(y_train)))
    print("Test unique gestures:", len(set(y_test)))

    print("Features per frame:", X_train.shape[2])
    print_test_train_split(X_train, X_test)

    train_accuracy, test_accuracy, y_pred, model = train_and_evaluate_knn(
        X_train, X_test, y_train, y_test,
        n_neighbors=15,
        data_type="dynamic"
    )

    print_model_results("KNN", train_accuracy, test_accuracy, y_pred, y_test)

    return train_accuracy, test_accuracy, model


old_train, old_test, old_model = run_experiment(False)
new_train, new_test, new_model = run_experiment(True)

print("\n========== COMPARISON ==========")
print(f"Without trajectory: {old_train:.4f} / {old_test:.4f}")
print(f"With trajectory:    {new_train:.4f} / {new_test:.4f}")

# joblib.dump(new_model, "../trained_models/knn_dynamic_model.pkl")
