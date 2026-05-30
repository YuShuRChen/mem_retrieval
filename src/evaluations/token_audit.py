import sys
import json
from pathlib import Path

# Add project root to sys.path
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.evaluations.longmemeval_loader import load_dataset

def audit_file(path: Path):
    print(f"Auditing {path.name}...")
    cases = load_dataset(str(path))
    
    total_cases = len(cases)
    total_sessions = 0
    total_turns = 0
    total_chars = 0
    
    for case in cases:
        total_sessions += len(case.sessions)
        for session in case.sessions:
            total_turns += len(session.turns) // 2 # Interaction pairs
            total_chars += len(session.as_text())
            
    return {
        "cases": total_cases,
        "sessions": total_sessions,
        "interactions": total_turns,
        "approx_input_tokens": (total_chars // 4) + (total_turns * 1000), # 1k overhead for instructions/ontology
        "approx_output_tokens": total_turns * 200 # ~200 per JSON tag set
    }

def main():
    benchmark_dir = Path("benchmark/longmemeval")
    files = [
        "longmemeval_s_cleaned.json",
        "longmemeval_m_cleaned.json",
        "longmemeval_oracle.json"
    ]
    
    report = {}
    for f in files:
        fpath = benchmark_dir / f
        if fpath.exists():
            report[f] = audit_file(fpath)
        else:
            print(f"Skipping {f} (not found)")

    print("\n" + "="*40)
    print("LONGMEMEVAL TOKEN AUDIT REPORT")
    print("="*40)
    
    grand_total_interactions = 0
    grand_total_input = 0
    grand_total_output = 0
    
    for name, stats in report.items():
        print(f"\nDataset: {name}")
        print(f"  - Cases: {stats['cases']}")
        print(f"  - Total Interaction Pairs: {stats['interactions']:,}")
        print(f"  - Estimated Input Tokens: {stats['approx_input_tokens']:,}")
        print(f"  - Estimated Output Tokens: {stats['approx_output_tokens']:,}")
        
        grand_total_interactions += stats['interactions']
        grand_total_input += stats['approx_input_tokens']
        grand_total_output += stats['approx_output_tokens']

    print("\n" + "="*40)
    print("GRAND TOTALS (Research Budget)")
    print("="*40)
    print(f"Total API Calls needed: {grand_total_interactions:,}")
    print(f"Total Input Tokens: {grand_total_input:,}")
    print(f"Total Output Tokens: {grand_total_output:,}")
    
    # Current Pricing (Estimation for May 2026 based on Flash 2.0/2.5)
    # Flash: $0.10 / 1M input, $0.40 / 1M output
    flash_cost = (grand_total_input / 1_000_000 * 0.10) + (grand_total_output / 1_000_000 * 0.40)
    
    # Pro: $3.50 / 1M input, $10.50 / 1M output
    pro_cost = (grand_total_input / 1_000_000 * 3.50) + (grand_total_output / 1_000_000 * 10.50)
    
    print(f"\nEstimated Cost (Gemini Flash): ${flash_cost:.2f}")
    print(f"Estimated Cost (Gemini Pro):   ${pro_cost:.2f}")
    print("\n*Note: Input tokens include 1,000 token overhead per turn for instructions and ontology.")

if __name__ == "__main__":
    main()
