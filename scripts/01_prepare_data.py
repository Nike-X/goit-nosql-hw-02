# scripts/01_prepare_data.py
import json
import os
import sys
import pandas as pd
from tqdm import tqdm

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

INPUT_FILE  = os.path.join(parent_dir, "arxiv-metadata-oai-snapshot.json")
OUTPUT_FILE = os.path.join(parent_dir, "data/arxiv_subset.parquet")
MAX_RECORDS = 10_000

def extract_year(paper: dict) -> int:
    """
    We take the year from the first version of the article—this is the publication date on arXiv. 
    update_date — the date of the last update; this can be years later. 
    Format for created: "Mon, 2 Apr 2007 19:18:42 GMT"
    """
    try:
        versions = paper.get("versions", [])
        if versions:
            created = versions[0]["created"]  # "Mon, 2 Apr 2007 19:18:42 GMT"
            # The year is in the 4th position after splitting by space
            return int(created.split()[3])
    except (IndexError, ValueError, KeyError):
        pass
    # Fallback option: update_date in "YYYY-MM-DD" format
    return int(paper.get("update_date", "2000-01-01")[:4])

def format_authors(paper: dict) -> str:
    """
    authors_parsed — a structured list [["Surname", "Initials", ""]]. 
    Assemble into a readable string: "Surname I., Surname I." 
    If authors_parsed is missing, use the raw authors string.
    """
    parsed = paper.get("authors_parsed", [])
    if parsed:
        parts = []
        for entry in parsed[:10]:  # no more than 10 authors
            last  = entry[0].strip() if len(entry) > 0 else ""
            first = entry[1].strip() if len(entry) > 1 else ""
            if last:
                parts.append(f"{last}{first}".strip())
        return ", ".join(parts)
    # Fallback option: raw authors string
    return paper.get("authors", "").replace("\\n", " ")

def main():
    os.makedirs("data", exist_ok=True)
    sys.stdout.reconfigure(encoding="utf-8")
    records = []
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Reading dataset"):
            if len(records) >= MAX_RECORDS:
                break
            line = line.strip()
            if not line:
                continue
            paper = json.loads(line)

            abstract = paper.get("abstract", "").strip()
            title    = paper.get("title", "").strip()

            # Skipping entries without an annotation or title
            if not abstract or not title:
                continue

            # `categories` can contain multiple categories separated by spaces: "cs.LG cs.AI"
            # We take the first one as the main one.
            categories_raw = paper.get("categories", "unknown")
            primary_category = categories_raw.split()[0]

            records.append({
                "id":       paper["id"],
                "title":    title.replace("\\n", " ").strip(),
                "abstract": abstract.replace("\\n", " ").strip(),
                "authors":  format_authors(paper),
                "year":     extract_year(paper),
                "category": primary_category,
            })

    df = pd.DataFrame(records)
    print(f"\nPapers loaded:{len(df)}")
    print(f"\nTOP-10 categories:")
    print(df["category"].value_counts().head(10))
    print(f"\nYears:")
    print(df["year"].value_counts().sort_index().tail(10))
    print(f"\nRecord example:")
    print(df.iloc[0].to_dict())

    df.to_parquet(OUTPUT_FILE, index=False)
    print(f"\nSaved at {OUTPUT_FILE}")

if __name__ == "__main__":
    main()