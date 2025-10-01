import requests, pandas as pd, time

base = "http://127.0.0.1:8000"
df = pd.read_csv("sample_data/news_samples.csv")

r = requests.get(f"{base}/market/price"); print(r.json())

for i, row in df.iterrows():
    payload = {
        "text": str(row["text"]),
        "event_type": str(row.get("event_type") if pd.notna(row.get("event_type")) else ""),
        "actual": None if pd.isna(row.get("actual")) else float(row["actual"]),
        "forecast": None if pd.isna(row.get("forecast")) else float(row["forecast"]),
        "prior": None if pd.isna(row.get("prior")) else float(row["prior"]),
        "deadline": None if pd.isna(row.get("deadline")) else str(row["deadline"]),
        "label": None if pd.isna(row.get("label")) else int(row["label"])
    }
    r = requests.post(f"{base}/ingest", json=payload); print("ingest:", r.json())
    r = requests.post(f"{base}/run/decision", json=payload); print("decision:", r.json())
    time.sleep(0.3)

r = requests.get(f"{base}/market/price"); print(r.json())
