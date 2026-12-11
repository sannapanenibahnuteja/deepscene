"""Root-level entry point: never put desktop/app.py on the import search root."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="DeepScene Gallery Studio")
    parser.add_argument("image", nargs="?")
    parser.add_argument("--self-test-report", type=Path,
                        help="Create and test the packaged interface without starting a backend job")
    args = parser.parse_args()
    try:
        from desktop.studio3 import main as run_studio
        run_studio(image_path=args.image, self_test_report=args.self_test_report)
    except Exception as exc:
        if args.self_test_report:
            args.self_test_report.write_text(json.dumps({"passed": False, "error": str(exc)}), encoding="utf-8")
            return 1
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
