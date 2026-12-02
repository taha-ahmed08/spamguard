from pathlib import Path

from preprocessing.clean import load_data, clean_data
from preprocessing.validate import validate_data
from preprocessing.split import split_data


def main():

    print("Starting data preparation...")

    df = load_data()

    print("Original records:", len(df))

    df = clean_data(df)

    print("Cleaned records:", len(df))

    validate_data(df)

    print("\nLabel distribution:")
    print(df["label"].value_counts())

    train, validation, test = split_data(df)

    output_dir = Path("data/processed")

    output_dir.mkdir(parents=True, exist_ok=True)

    train.to_csv(
        output_dir / "train.csv",
        index=False
    )

    validation.to_csv(
        output_dir / "validation.csv",
        index=False
    )

    test.to_csv(
        output_dir / "test.csv",
        index=False
    )

    print("\nTraining records:", len(train))
    print("Validation records:", len(validation))
    print("Testing records:", len(test))

    print("\nData preparation completed!")


if __name__ == "__main__":
    main()