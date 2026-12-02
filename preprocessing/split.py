from sklearn.model_selection import train_test_split


def split_data(df):

    train, remaining = train_test_split(
        df,
        test_size=0.30,
        random_state=42,
        stratify=df["label"]
    )

    validation, test = train_test_split(
        remaining,
        test_size=0.50,
        random_state=42,
        stratify=remaining["label"]
    )

    return train, validation, test