"""Turn many spreadsheet layouts into a tidy table: one row per period."""
import io
import re
import pandas as pd

# Ordered by priority: the first label that matches wins.
PATTERNS = {
    "Revenue": [r"total revenues?", r"revenues?( from operations)?", r"total income", r"(net |total )?sales",
                r"turnover", r"income from operations", r"gross revenue", r"net revenue"],
    "Expenses": [r"total operating (expenses?|costs?)", r"total (expenses?|costs?|expenditure)",
                 r"operating expenses?", r"expenses?", r"costs?", r"opex"],
    "Profit": [r"net profit", r"net income", r"profit after tax(es)?", r"profit for the (period|year|quarter)",
               r"(net )?profit", r"net earnings"],
    "_OperatingIncome": [r"operating (income|profit)", r"ebit"],
}
ANNUAL = re.compile(r"^(fy|cy)\s*'?\d{2,4}|^\d?h\d|\b(6m|9m|12m|annual|full year|year ended|total)\b", re.I)
PERIOD = re.compile(r"q[1-4]|[1-4]q|fy|h[12]|(19|20)\d\d|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec", re.I)


def _clean(label) -> str:
    text = str(label).lower().replace("_", " ")
    text = re.sub(r"\(.*?\)", "", text)
    return re.sub(r"\s+", " ", text).strip(" :*-")


def _match(label, metric):
    """Return the priority of a match (0 is best), or None."""
    for rank, pattern in enumerate(PATTERNS[metric]):
        if re.fullmatch(pattern, _clean(label)):
            return rank
    return None


def _num(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, str):
        return float("nan")
    text = re.sub(r"[,$₹€£\s]", "", value)
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _parse_transposed(raw):
    """Line items down the rows, periods across the columns."""
    best = None
    for label_col in range(min(3, raw.shape[1])):
        found = {}
        for i, label in enumerate(raw.iloc[:, label_col]):
            if pd.isna(label):
                continue
            values = raw.iloc[i, label_col + 1:].map(_num)
            if values.notna().sum() < 2:
                continue
            for metric in PATTERNS:
                rank = _match(label, metric)
                if rank is not None and (metric not in found or rank < found[metric][0]):
                    found[metric] = (rank, i)
        if "Revenue" in found and (best is None or len(found) > len(best[1])):
            best = (label_col, found)
    if best is None:
        return None

    label_col, found = best
    rows = {metric: row for metric, (_, row) in found.items()}
    revenue = raw.iloc[rows["Revenue"]].map(_num)
    columns = [c for c in range(label_col + 1, raw.shape[1]) if pd.notna(revenue.iloc[c])]

    # Header = the row above Revenue that looks most like a list of periods.
    def score(i):
        return sum(1 for c in columns if pd.notna(raw.iat[i, c]) and PERIOD.search(str(raw.iat[i, c])))
    above = list(range(rows["Revenue"]))
    header = max(above, key=score) if above and max(map(score, above)) else None

    names = {c: str(raw.iat[header, c]).strip() if header is not None and pd.notna(raw.iat[header, c])
             else f"Column {c}" for c in columns}
    periodic = [c for c in columns if not ANNUAL.search(names[c])]
    if len(periodic) >= 2:  # drop yearly totals when quarters or months exist
        columns = periodic

    table = {"Period": [names[c] for c in columns]}
    for metric, row in rows.items():
        table[metric] = [_num(raw.iat[row, c]) for c in columns]
    df = pd.DataFrame(table)
    if "Expenses" not in df and "_OperatingIncome" in df:
        df["Expenses"] = df["Revenue"] - df["_OperatingIncome"]
    return df.drop(columns="_OperatingIncome", errors="ignore")


def _parse_standard(raw):
    """One row per period, with column headings (possibly below a title)."""
    for i in range(min(30, len(raw))):
        headers = [str(v).strip() if pd.notna(v) else f"Column {j}" for j, v in enumerate(raw.iloc[i])]
        columns = {}
        for metric in ("Revenue", "Expenses", "Profit"):
            ranked = [(_match(h, metric), j) for j, h in enumerate(headers) if _match(h, metric) is not None]
            if ranked:
                columns[metric] = min(ranked)[1]
        if "Revenue" not in columns and "Expenses" not in columns:
            continue
        body = raw.iloc[i + 1:].reset_index(drop=True)
        period = next((j for j, h in enumerate(headers) if re.search(
            r"date|month|quarter|period|year|time", h, re.I)), 0)
        table = {"Period": body.iloc[:, period].astype(str)}
        for metric, j in columns.items():
            table[metric] = body.iloc[:, j].map(_num)
        df = pd.DataFrame(table).dropna(subset=list(columns), how="all")
        df = df[~df["Period"].str.match(r"(?i)^\s*(grand )?total")]
        if len(df):
            return df.reset_index(drop=True)
    return None


def load_financials(content: bytes, filename: str):
    """Return (table, sheet_name). Raises ValueError with a readable message."""
    name = filename.lower()
    if name.endswith(".csv"):
        sheets = {"CSV": pd.read_csv(io.BytesIO(content), header=None, dtype=object,
                                     sep=None, engine="python", encoding="utf-8-sig")}
    elif name.endswith((".xlsx", ".xls")):
        sheets = pd.read_excel(io.BytesIO(content), sheet_name=None, header=None, dtype=object)
    else:
        raise ValueError("Only CSV or Excel files are supported.")

    best = None
    for sheet, raw in sheets.items():
        raw = raw.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
        if raw.shape[0] < 2 or raw.shape[1] < 2:
            continue
        df = _parse_standard(raw)
        if df is None:
            df = _parse_transposed(raw)
        if df is None or len(df) == 0:
            continue
        unit = re.search(r"(USD|INR|EUR|GBP|Rs\.?)\s*(Mn|Million|Crores?|Cr|Bn|Billion|Lakhs?)\b",
                         " ".join(map(str, raw.head(5).values.ravel())), re.I)
        df.attrs["unit"] = unit.group(0) if unit else ""
        score = len(df.columns)  # more metrics wins; ties keep the earliest sheet
        if best is None or score > best[0]:
            best = (score, df, sheet)
    if best is None:
        raise ValueError("Could not find a Revenue/Sales or Expenses line with numbers in any sheet.")
    return best[1], best[2]
