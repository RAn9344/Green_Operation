import pandas as pd
import numpy as np

def load_and_preprocess(filepath):
    df = pd.read_csv(filepath)

    # Remove unwanted spaces in column names
    df.columns = df.columns.str.strip()

    # Convert Date/Time columns if present
    for col in df.columns:
        if "date" in col.lower() or "time" in col.lower():
            try:
                df[col] = pd.to_datetime(df[col])
            except:
                pass

    # Create SHIFT column if datetime exists
    datetime_col = None
    for col in df.columns:
        if "date" in col.lower() or "time" in col.lower():
            if np.issubdtype(df[col].dtype, np.datetime64):
                datetime_col = col
                break

    if datetime_col:
        df["Hour"] = df[datetime_col].dt.hour

        def assign_shift(hour):
            if 6 <= hour < 14:
                return "Morning"
            elif 14 <= hour < 22:
                return "Evening"
            else:
                return "Night"

        df["Shift"] = df["Hour"].apply(assign_shift)

    # Fill missing values
    df = df.fillna(method="ffill")
    df = df.fillna(method="bfill")

    return df
