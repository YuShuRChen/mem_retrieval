import argparse
import re
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.longmemeval.raw_loader import load_dataset


def sanitize_filename(name: str) -> str:
    return re.sub(r"[^\w\-_.]", "_", name)


def main(dataset_path: str = "benchmark/longmemeval/longmemeval_s_cleaned.json"):
    if not Path(dataset_path).exists():
        print(f"Dataset not found at {dataset_path}")
        return

    dataset_name = Path(dataset_path).stem
    dataset_out_dir = Path(
        f"data/four_pass_ingestion/longmemeval/{dataset_name}/basic"
    )

    print(f"Loading dataset: {dataset_path}")
    cases = load_dataset(dataset_path)

    if dataset_out_dir.exists():
        import shutil
        shutil.rmtree(dataset_out_dir)
    dataset_out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Exporting {len(cases)} cases to {dataset_out_dir}...")

    for case in cases:
        case_dir = dataset_out_dir / case.question_id
        case_dir.mkdir(parents=True, exist_ok=True)
        for session in case.sessions:
            filename = f"{sanitize_filename(session.session_id)}.md"
            file_path = case_dir / filename

            # Construct content with YAML frontmatter
            lines = [
                "---",
                f"id: {session.session_id}",
                f"date: {session.date}",
                "---",
                "",
                session.as_text()
            ]

            file_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Done. Files are in {dataset_out_dir}")


def cli(argv=None):
    """Parse utility arguments and run the Markdown exporter."""

    parser = argparse.ArgumentParser(
        description="Export raw LongMemEval sessions as Markdown files."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        default="benchmark/longmemeval/longmemeval_s_cleaned.json",
        help="Path to a LongMemEval JSON dataset",
    )
    args = parser.parse_args(argv)
    return main(args.dataset)


if __name__ == "__main__":
    cli()
