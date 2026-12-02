def validate_data(df):

    required_columns = {"label", "message"}

    if not required_columns.issubset(df.columns):
        raise ValueError("Required columns are missing.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if set(df["label"].unique()) != {"spam", "ham"}:
        raise ValueError("Invalid or missing labels.")

    if df["message"].str.strip().eq("").any():
        raise ValueError("Empty messages detected.")

    if df["message"].duplicated().any():
        raise ValueError("Duplicate messages detected.")

    print("Data validation passed.")

    return True