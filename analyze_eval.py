import pandas as pd

for name in ["eval_pass1_baseline.csv", "eval_pass2_tuned.csv"]:
    df = pd.read_csv(name)
    abstain_status = (df["status"] == "abstained").sum()
    not_in_doc = df["answer"].astype(str).str.contains("NOT_IN_DOCUMENT", case=False, na=False).sum()
    chunks = sorted(df["chunk_size"].dropna().unique().tolist())
    top_k = sorted(df["top_k"].dropna().unique().tolist())
    print(f"=== {name} ===")
    print(f"Rows: {len(df)} | Chunk size: {chunks} | Top-K: {top_k}")
    print(f"Status=abstained: {abstain_status} | NOT_IN_DOCUMENT in answer: {not_in_doc}")
    print(f"Avg latency (s): {df['latency_s'].mean():.2f} | Max latency (s): {df['latency_s'].max():.2f}")
    print(f"Avg RSS (MB): {df['rss_after_mb'].mean():.1f} | Max RSS (MB): {df['rss_after_mb'].max():.1f}")
    print()
