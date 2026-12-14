import pandas as pd
import numpy as np

LANDMARK_COLUMNS = []

for i in range(21):
    LANDMARK_COLUMNS.extend([
        f"x{i}",
        f"y{i}",
        f"z{i}"
    ])


def normalize_row(row, num_points=21, mirror=False):
    # Normalizes a single frame. Returns None if the frame is invalid (scale ~ 0)
    wrist_x, wrist_y = row["x0"], row["y0"] # wrist
    mid_x, mid_y = row["x9"], row["y9"] # middle finger

    scale = np.sqrt((mid_x - wrist_x) ** 2 + (mid_y - wrist_y) ** 2) # distance between the wrist and the base of the middle finger
    if scale == 0:
        scale = 1e-6

    values = []
    for i in range(num_points):
        x = (row[f"x{i}"] - wrist_x) / scale

        if mirror:
            x = -x
        
        values.append(x)
        values.append((row[f"y{i}"] - wrist_y) / scale)
        values.append(row[f"z{i}"] / scale)

    return values

def normalize_dynamic_sequence(group, include_trajectory=True):
    first_row = group.iloc[0]

    start_wrist_x = first_row["x0"]
    start_wrist_y = first_row["y0"]

    mid_x = first_row["x9"]
    mid_y = first_row["y9"]

    trajectory_scale = np.sqrt(
        (mid_x - start_wrist_x) ** 2 +
        (mid_y - start_wrist_y) ** 2
    )

    if trajectory_scale == 0:
        trajectory_scale = 1e-6

    frames = []

    for _, row in group.iterrows():
        values = normalize_row(row)

        if include_trajectory:
            delta_x = (row["x0"] - start_wrist_x) / trajectory_scale
            delta_y = (row["y0"] - start_wrist_y) / trajectory_scale
            values.extend([delta_x, delta_y])

        frames.append(values)

    return np.array(frames, dtype=np.float32)

def normalize_landmarks(landmarks, mirror=False):
    wrist_x = landmarks[0].x
    wrist_y = landmarks[0].y

    mid_x = landmarks[9].x
    mid_y = landmarks[9].y

    scale = np.sqrt(
        (mid_x - wrist_x) ** 2 +
        (mid_y - wrist_y) ** 2
    )

    if scale == 0:
        scale = 1e-6

    values = []

    for i in range(21):
        x = (landmarks[i].x - wrist_x) / scale

        if mirror:
            x = -x

        values.append(x)
        values.append(
            (landmarks[i].y - wrist_y) / scale
        )
        values.append(
            landmarks[i].z / scale
        )

    return values


def load_static_data(file_path):
    df = pd.read_csv(file_path) # df - data frame
    df = df[df["gesture_type"] == "static"].copy()

    X = np.array([normalize_row(row) for _, row in df.iterrows()])
    y = df["gesture"].values

    return X, y


def load_static_data_by_person(file_path, train_person_ids, test_person_ids):
    df = pd.read_csv(file_path)
    df = df[df["gesture_type"] == "static"].copy()

    train_df = df[df["person_id"].isin(train_person_ids)]
    test_df = df[df["person_id"].isin(test_person_ids)]

    X_train = np.array([normalize_row(row) for _, row in train_df.iterrows()])
    X_test = np.array([normalize_row(row) for _, row in test_df.iterrows()])

    y_train = train_df["gesture"].values
    y_test = test_df["gesture"].values

    return X_train, X_test, y_train, y_test


def load_dynamic_data(file_path, max_seq_len=None, include_trajectory=True):
    df = pd.read_csv(file_path)
    df = df[df["gesture_type"] == "dynamic"].copy()

    sequences = []
    labels = []
    person_ids = []

    # group by person + session = one gesture record
    grouped = df.groupby(["person_id", "session_id"])

    for (person_id, session_id), group in grouped:
        group = group.sort_values("frame_number")

        # normalize every frame separately
        frames = normalize_dynamic_sequence(group, include_trajectory)

        sequences.append(frames)
        labels.append(group["gesture"].iloc[0])
        person_ids.append(person_id)

    # statistics about sequence lengths
    lengths = [len(seq) for seq in sequences]

    print("Number of sequences:", len(sequences))
    print("Min sequence length:", min(lengths))
    print("Max sequence length:", max(lengths))
    print("Average sequence length:", sum(lengths) / len(lengths))

    if max_seq_len is None:
        max_seq_len = max(len(seq) for seq in sequences)

    n_features = sequences[0].shape[1]
    X = np.zeros((len(sequences), max_seq_len, n_features), dtype=np.float32)
    seq_lengths = np.zeros(len(sequences), dtype=np.int32)

    for i, seq in enumerate(sequences):
        length = min(len(seq), max_seq_len)
        X[i, :length] = seq[:length]
        seq_lengths[i] = length

    y = np.array(labels)
    person_ids = np.array(person_ids)

    return X, y, person_ids, seq_lengths


def load_dynamic_data_by_person(file_path, train_person_ids, test_person_ids,
                                max_seq_len=None, include_trajectory=True):
    df = pd.read_csv(file_path)
    df = df[df["gesture_type"] == "dynamic"].copy()

    train_df = df[df["person_id"].isin(train_person_ids)]
    test_df = df[df["person_id"].isin(test_person_ids)]

    # TRAIN
    train_sequences = []
    train_labels = []

    grouped = train_df.groupby(["person_id", "session_id"])

    for (person_id, session_id), group in grouped:
        group = group.sort_values("frame_number")

        frames = normalize_dynamic_sequence(group, include_trajectory)

        train_sequences.append(frames)
        train_labels.append(group["gesture"].iloc[0])

    # TEST
    test_sequences = []
    test_labels = []

    grouped = test_df.groupby(["person_id", "session_id"])

    for (person_id, session_id), group in grouped:
        group = group.sort_values("frame_number")

        frames = normalize_dynamic_sequence(group, include_trajectory)

        test_sequences.append(frames)
        test_labels.append(group["gesture"].iloc[0])

    if max_seq_len is None:
        max_seq_len = max(len(seq) for seq in train_sequences)

    X_train, train_seq_lengths = pad_sequences(
        train_sequences,
        max_seq_len
    )

    X_test, test_seq_lengths = pad_sequences(
        test_sequences,
        max_seq_len
    )

    y_train = np.array(train_labels)
    y_test = np.array(test_labels)


    return (
        X_train,
        X_test,
        y_train,
        y_test,
        train_seq_lengths,
        test_seq_lengths
    )


def pad_sequences(sequences, max_seq_len):
    n_features = sequences[0].shape[1]

    X = np.zeros(
        (len(sequences), max_seq_len, n_features),
        dtype=np.float32
    )

    seq_lengths = np.zeros(
        len(sequences),
        dtype=np.int32
    )

    for i, seq in enumerate(sequences):
        length = min(len(seq), max_seq_len)
        X[i, :length] = seq[:length]
        seq_lengths[i] = length

    return X, seq_lengths


def load_dynamic_data_for_dtw(file_path, train_person_ids, test_person_ids, include_trajectory=True):
    df = pd.read_csv(file_path)
    df = df[df["gesture_type"] == "dynamic"].copy()

    train_df = df[df["person_id"].isin(train_person_ids)]
    test_df = df[df["person_id"].isin(test_person_ids)]

    # TRAIN
    train_sequences = []
    train_labels = []

    grouped = train_df.groupby(["person_id", "session_id"])

    for (person_id, session_id), group in grouped:
        group = group.sort_values("frame_number")

        frames = normalize_dynamic_sequence(group, include_trajectory)

        train_sequences.append(frames)
        train_labels.append(group["gesture"].iloc[0])

    # TEST
    test_sequences = []
    test_labels = []

    grouped = test_df.groupby(["person_id", "session_id"])

    for (person_id, session_id), group in grouped:
        group = group.sort_values("frame_number")

        frames = normalize_dynamic_sequence(group, include_trajectory)

        test_sequences.append(frames)
        test_labels.append(group["gesture"].iloc[0])

    X_train = train_sequences
    X_test = test_sequences

    y_train = np.array(train_labels)
    y_test = np.array(test_labels)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
    )


def flatten_sequences(X):
    return X.reshape(X.shape[0], -1)