
from utils.experiment_utils import print_model_results, print_test_train_split
from preprocessing import load_dynamic_data_by_person
from model_evaluation import train_and_evaluate_svm

DATA_FILE = "../data/landmarks.csv"


X_train, X_test, y_train, y_test, train_seq_len, test_seq_len = load_dynamic_data_by_person(
    DATA_FILE,
    train_person_ids=[1, 2],
    test_person_ids=[3],
    include_trajectory=True
)

print_test_train_split(X_train, X_test)

train_accuracy, test_accuracy, y_pred= train_and_evaluate_svm(
    X_train,
    X_test,
    y_train,
    y_test,
    kernel="linear",
    c=0.5,
    data_type="dynamic"
)

print_model_results(
    "SVM",
    train_accuracy,
    test_accuracy,
    y_pred,
    y_test
)