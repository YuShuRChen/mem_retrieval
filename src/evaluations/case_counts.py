import json
from pathlib import Path
from collections import Counter

def get_case_stats():
    benchmark_dir = Path("benchmark/longmemeval")
    files = [
        "longmemeval_s_cleaned.json",
        "longmemeval_m_cleaned.json",
        "longmemeval_oracle.json"
    ]
    
    for f in files:
        p = benchmark_dir / f
        if not p.exists():
            print(f"{f}: Not found")
            continue
            
        with open(p, "r", encoding="utf-8") as file:
            data = json.load(file)
            
        total_cases = len(data)
        types = [c.get("question_type", "unknown") for c in data]
        counts = Counter(types)
        
        print(f"\nDataset: {f}")
        print(f"  Total Cases: {total_cases}")
        print("  Breakdown by Type:")
        for t, count in sorted(counts.items()):
            print(f"    - {t}: {count}")

if __name__ == "__main__":
    get_case_stats()
