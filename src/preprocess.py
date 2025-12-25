import re
import pandas as pd


def clean_text(text: str) -> str:
    """
    Clean and normalize text by converting to lowercase, removing URLs, 
    non-alphabetic characters, and excess whitespace.
    Args:
        text (str): The input text to be cleaned.
    Returns:
        str: The cleaned text with normalized whitespace.
    Examples:
        >>> clean_text("Check this out: HTTP://EXAMPLE.COM Hello!!!")
        'check this out hello'
    """

    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def process_csv(
    csv_path: str,
    text_column: str,
    output_path: str | None = None
) -> pd.DataFrame:
    """
    Read a CSV file, clean the specified text column,
    and optionally save the processed CSV.

    Parameters
    ----------
    csv_path : str
        Path to the input CSV file
    text_column : str
        Name of the column containing text to clean
    output_path : str | None
        Path to save the cleaned CSV (optional)

    Returns
    -------
    pd.DataFrame
        DataFrame with cleaned text
    """
    df = pd.read_csv(csv_path, encoding="latin-1")

    df[text_column] = df[text_column].astype(str)
    df = df.dropna(subset=[text_column])

    if output_path:
        df.to_csv(output_path, index=False)

    return df
