import sys, json, glob
import pandas as pd
S, out = sys.argv[1], sys.argv[2]
partial = len(sys.argv) > 3
s = pd.read_parquet(f"{S}/sample.parquet")
rows, bad_lines = [], []
for f in sorted(glob.glob(f"{S}/v2/labels_v2_*.jsonl")):
    for i, line in enumerate(open(f, encoding="utf-8")):
        if line.strip():
            try: rows.append(json.loads(line))
            except Exception as e: bad_lines.append((f, i, str(e)))
lab = pd.DataFrame(rows)
ok5 = {"Positive", "Neutral-Positive", "Neutral", "Neutral-Negative", "Negative"}
c3 = lambda v: "Neutral" if str(v).startswith("Neutral") else v
bad = lab[~lab.sentiment.isin(ok5) | (lab.label_3 != lab.sentiment.map(c3))]
dup = lab[lab.id.duplicated(keep=False)]
missing = sorted(set(s.id) - set(lab.id)); extra = sorted(set(lab.id) - set(s.id))
print(f"dòng {len(lab)} | lỗi JSON {len(bad_lines)} | nhãn lạ/lệch {len(bad)} | trùng {len(dup)} | thiếu {len(missing)} | thừa {len(extra)}")
if bad_lines or len(bad) or len(dup) or extra or (missing and not partial):
    print(bad_lines[:5], bad.head(), dup.head(), missing[:30], extra[:10]); sys.exit(1)
if partial: sys.exit(0)
m = s.merge(lab.rename(columns={"reason": "ly_do"}), on="id")
m["sentiment_3"] = m.sentiment.map(c3)
m["nguon_nhan"] = "claude"
for c in ["nhan_ban", "nhan_duc", "nhan_dat"]: m[c] = ""
cols = ["id", "source_row_id", "publication_date", "title", "description", "content", "category", "domain_norm", "link",
        "sentiment", "sentiment_3", "nguon_nhan", "nhan_ban", "nhan_duc", "nhan_dat", "tom_tat", "ly_do"]
m = m[cols].sort_values("id")
m.to_csv(out, index=False, encoding="utf-8-sig")
o = ["Negative", "Neutral-Negative", "Neutral", "Neutral-Positive", "Positive"]
print(m.sentiment.value_counts().reindex(o).to_string())
print(pd.crosstab(m.domain_norm, m.sentiment, normalize="index").round(2)[o].to_string())
