from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd


STOCK_CODE = "22554"
DATA_FILE = Path("data/Online Retail.xlsx")
UCI_ZIP = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"


def load_transactions(path):
    if not path.exists():
        with urlopen(UCI_ZIP, timeout=120) as response:
            with ZipFile(BytesIO(response.read())) as archive:
                content = archive.read("Online Retail.xlsx")
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
    frame = pd.read_excel(path, dtype={"InvoiceNo": "string", "StockCode": "string"})
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"], errors="coerce")
    frame["Quantity"] = pd.to_numeric(frame["Quantity"], errors="coerce")
    return frame


def sales_flags(frame):
    required = ["InvoiceNo", "InvoiceDate", "Quantity"]
    incomplete = frame[required].isna().any(axis=1)
    canceled = frame["InvoiceNo"].str.upper().str.startswith("C", na=False)
    nonpositive = frame["Quantity"].le(0)
    return incomplete, canceled | nonpositive


def extract_daily_sales(frame, stock_code):
    item = frame.loc[frame["StockCode"].eq(stock_code)].copy()
    if item.empty:
        raise ValueError(f"Товар {stock_code} отсутствует в датасете")
    incomplete, excluded = sales_flags(item)
    sales = item.loc[~incomplete & ~excluded]
    if sales.empty:
        raise ValueError(f"Для товара {stock_code} нет валидных продаж")

    store_days = pd.DatetimeIndex(frame["InvoiceDate"].dropna().dt.normalize().unique())
    calendar = pd.date_range(store_days.min(), store_days.max(), freq="D", name="Дата")
    sold = sales.groupby(sales["InvoiceDate"].dt.normalize())["Quantity"].sum()
    daily = pd.DataFrame({
        "units": sold.reindex(calendar, fill_value=0),
        "store_active": calendar.isin(store_days),
    })
    audit = pd.Series({
        "Строки товара": len(item),
        "Строки без даты, количества или номера счёта": incomplete.sum(),
        "Отмены или неположительное количество среди полных строк":
            (~incomplete & excluded).sum(),
        "Учтённые строки продаж": len(sales),
        "Полные дубликаты среди учтённых строк": sales.duplicated().sum(),
    })
    assert daily["units"].sum() == sales["Quantity"].sum()
    return daily, audit, sales["Description"].value_counts()


def aggregate_sales(daily):
    return {"Дни": daily, "Недели": daily.resample("W-SUN").sum(),
            "Месяцы": daily.resample("ME").sum()}
