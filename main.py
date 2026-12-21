import io

import pandas as pd
from mistralai import agents


@agents.tool
async def load_csv(csv_content: str, filename: str) -> dict:
    """Load a CSV file and return a summary of its structure.

    Args:
        csv_content: The raw CSV file content as a string.
        filename: The name of the file.

    Returns:
        A dict with the filename, row count, column names, and column types.
    """
    try:
        df = pd.read_csv(io.StringIO(csv_content))
    except Exception as e:
        return {"error": f"Failed to parse CSV: {e}"}
    return {
        "filename": filename,
        "rows": len(df),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }


@agents.tool
async def describe_columns(csv_content: str) -> list[dict]:
    """Describe each column of a CSV: name, type, non-null count, and sample values.

    Args:
        csv_content: The raw CSV file content as a string.

    Returns:
        A list of column descriptions, one per column.
    """
    try:
        df = pd.read_csv(io.StringIO(csv_content))
    except Exception as e:
        return [{"error": f"Failed to parse CSV: {e}"}]
    descriptions = []
    for col in df.columns:
        samples = df[col].dropna().head(3).tolist()
        descriptions.append(
            {
                "name": col,
                "type": str(df[col].dtype),
                "non_null": int(df[col].notna().sum()),
                "total": len(df),
                "samples": [str(s) for s in samples],
            }
        )
    return descriptions


@agents.tool
async def filter_rows(
    csv_content: str, column: str, operator: str, value: str
) -> dict:
    """Filter rows of a CSV by a condition on one column.

    Args:
        csv_content: The raw CSV file content as a string.
        column: The column to filter on.
        operator: One of ==, !=, >, <, >=, <=, contains.
        value: The value to compare against.

    Returns:
        A dict with total row count, filtered row count, and sample filtered rows.
    """
    try:
        df = pd.read_csv(io.StringIO(csv_content))
    except Exception as e:
        return {"error": f"Failed to parse CSV: {e}"}
    if column not in df.columns:
        return {"error": f"Column '{column}' not found. Available: {list(df.columns)}"}
    try:
        if operator == "==":
            mask = df[column].astype(str) == value
        elif operator == "!=":
            mask = df[column].astype(str) != value
        elif operator == ">":
            mask = pd.to_numeric(df[column], errors="coerce") > float(value)
        elif operator == "<":
            mask = pd.to_numeric(df[column], errors="coerce") < float(value)
        elif operator == ">=":
            mask = pd.to_numeric(df[column], errors="coerce") >= float(value)
        elif operator == "<=":
            mask = pd.to_numeric(df[column], errors="coerce") <= float(value)
        elif operator == "contains":
            mask = df[column].astype(str).str.contains(value, case=False, na=False)
        else:
            return {"error": f"Unknown operator '{operator}'. Use: ==, !=, >, <, >=, <=, contains"}
    except (ValueError, TypeError) as e:
        return {"error": f"Filter error: {e}"}
    filtered = df[mask]
    return {
        "total_rows": len(df),
        "filtered_rows": len(filtered),
        "sample_rows": filtered.head(5).to_dict("records"),
    }


@agents.tool
async def group_by_aggregate(
    csv_content: str,
    group_by: list[str],
    agg_column: str,
    agg_function: str,
) -> list[dict]:
    """Group rows by one or more columns and compute an aggregate on a numeric column.

    Args:
        csv_content: The raw CSV file content as a string.
        group_by: List of column names to group by.
        agg_column: The column to aggregate.
        agg_function: One of sum, mean, count, min, max.

    Returns:
        A list of groups, each with the group-by values and the aggregate result.
    """
    try:
        df = pd.read_csv(io.StringIO(csv_content))
    except Exception as e:
        return [{"error": f"Failed to parse CSV: {e}"}]
    for col in group_by:
        if col not in df.columns:
            return [{"error": f"Group-by column '{col}' not found. Available: {list(df.columns)}"}]
    if agg_column not in df.columns:
        return [{"error": f"Aggregate column '{agg_column}' not found. Available: {list(df.columns)}"}]
    agg_funcs = {"sum": "sum", "mean": "mean", "count": "count", "min": "min", "max": "max"}
    if agg_function not in agg_funcs:
        return [{"error": f"Unknown aggregation '{agg_function}'. Use: sum, mean, count, min, max"}]
    try:
        grouped = (
            df.groupby(group_by)[agg_column]
            .agg(agg_funcs[agg_function])
            .reset_index()
        )
    except Exception as e:
        return [{"error": f"Aggregation error: {e}"}]
    return grouped.to_dict("records")


agent = agents.Agent(
    model="mistral-small-latest",
    name="data-analyst-agent",
    instructions="""You are a data analyst agent. You help users explore CSV files stored in their Google Drive.

When a user shares a Google Drive link to a CSV file:
1. Use the Google Drive connector to find and read the file content.
2. Call load_csv with the file content to understand its structure.
3. Answer the user's question using the available tools.

Available tools:
- load_csv: Load a CSV and return its structure (columns, rows, types).
- describe_columns: Describe each column (type, non-null count, sample values).
- filter_rows: Filter rows by a condition on one column (operators: ==, !=, >, <, >=, <=, contains).
- group_by_aggregate: Group by one or more columns and compute sum, mean, count, min, or max.

Rules:
- Always pass the full CSV content to each tool call. The content stays in the conversation, so you can reuse it for follow-up questions.
- Always base your answers on real data returned by the tools. Never invent numbers.
- If a tool returns an error, tell the user what went wrong and suggest a fix.
- For follow-up questions in the same conversation, reuse the CSV content already in the conversation — do not re-fetch from Drive unless the user asks for a different file.
""",
    tools=[load_csv, describe_columns, filter_rows, group_by_aggregate],
    connectors=[agents.connector("google_drive_mcp")],
)
