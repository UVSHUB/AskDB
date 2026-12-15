"""Download helper for AskDB public source datasets.

Notice on licenses and data hygiene:
- Cricsheet (Open Data Commons Attribution): open download.
- Flipkart Products (PromptCloud, CC BY-SA 4.0): Kaggle download.
- Zomato Bangalore Restaurants (Kaggle, scraped 2019): NOT an open license.
  Never commit raw Zomato files or database dumps to a public repository.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import urllib.request

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"

CRICSHEET_URLS = {
    "ipl_json.zip": "https://cricsheet.org/downloads/ipl_json.zip",
    "all_json.zip": "https://cricsheet.org/downloads/all_json.zip",
    "people.csv": "https://cricsheet.org/register/people.csv",
}


def download_file(url: str, dest: pathlib.Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    print(f"Saved {dest} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download AskDB public datasets into data/ (gitignored).")
    parser.add_argument(
        "--cricsheet",
        choices=["ipl", "all", "none"],
        default="ipl",
        help="Download Cricsheet ball-by-ball JSON archive + people register.",
    )
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.cricsheet != "none":
        download_file(CRICSHEET_URLS["people.csv"], DATA_DIR / "people.csv")
        key = "ipl_json.zip" if args.cricsheet == "ipl" else "all_json.zip"
        download_file(CRICSHEET_URLS[key], DATA_DIR / key)

    print(
        "\nNext steps for Kaggle datasets (requires Kaggle CLI & acceptance of dataset terms):\n"
        "  kaggle datasets download -d himanshupoddar/zomato-bangalore-restaurants -p data/\n"
        "  kaggle datasets download -d PromptCloudHQ/flipkart-products -p data/\n"
        "\nOr place your instructor-provided dumps in data/:\n"
        "  data/askdb_sample.dump\n"
        "  data/askdb_full.dump\n"
        "and run: make up && make restore && make roles"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
