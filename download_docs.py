# Download the 22 landmark AI papers for Project #1 into a docs/ folder.


import argparse
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path


def make_ssl_context() -> ssl.SSLContext:
    context = ssl.create_default_context()

    try:
        import certifi

        context.load_verify_locations(cafile=certifi.where())
    except Exception:
        pass  # certifi not installed - the other sources may still work

    if hasattr(ssl, "enum_certificates"):  # Windows only
        for store in ("CA", "ROOT"):
            try:
                for cert, encoding, _trust in ssl.enum_certificates(store):
                    if encoding == "x509_asn":
                        try:
                            context.load_verify_locations(cadata=cert)
                        except Exception:
                            pass
            except Exception:
                pass

    return context


SSL_CONTEXT = make_ssl_context()

# (arXiv ID, short name) — the short name becomes part of the file name,
# so citations like "the Attention paper" are easy to find later.
PAPERS = [
    ("1706.03762", "attention-is-all-you-need"),
    ("1810.04805", "bert"),
    ("2005.14165", "gpt3"),
    ("2302.13971", "llama"),
    ("2203.02155", "instructgpt"),
    ("2201.11903", "chain-of-thought"),
    ("2210.03629", "react"),
    ("2005.11401", "rag"),
    ("2004.04906", "dpr"),
    ("2407.01449", "colpali"),
    ("2310.11511", "self-rag"),
    ("2305.18290", "dpo"),
    ("2106.09685", "lora"),
    ("2305.14314", "qlora"),
    ("2210.11416", "flan"),
    ("2212.08073", "constitutional-ai"),
    ("2010.11929", "vit"),
    ("2103.00020", "clip"),
    ("1512.03385", "resnet"),
    ("2009.03300", "mmlu"),
    ("2307.03172", "lost-in-the-middle"),
    ("2401.04088", "mixtral"),
]

DOCS_FOLDER = Path("docs")


def download_one(arxiv_id: str, short_name: str) -> bool:
    """Download one paper. Returns True if the file is in docs/ at the end."""
    file_name = f"{arxiv_id.replace('.', '-')}_{short_name}.pdf"
    file_path = DOCS_FOLDER / file_name

    # Skip it if a real PDF is already there (makes re-running safe).
    if file_path.exists() and file_path.stat().st_size > 10_000:
        print(f"  already there, skipping: {file_name}")
        return True

    url = f"https://arxiv.org/pdf/{arxiv_id}"
    print(f"  downloading: {file_name} ...")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, context=SSL_CONTEXT) as response:
            data = response.read()
    except urllib.error.URLError as error:
        # One clean line instead of a page-long traceback.
        print(f"    FAILED: {error.reason}")
        return False

    if not data.startswith(b"%PDF"):
        print("    FAILED: what came back was not a PDF - not saving it.")
        return False

    file_path.write_bytes(data)
    size_mb = len(data) / 1_000_000
    print(f"    saved ({size_mb:.1f} MB)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true",
                        help="download only the first 2 papers")
    args = parser.parse_args()

    papers = PAPERS[:2] if args.test else PAPERS
    DOCS_FOLDER.mkdir(exist_ok=True)

    print(f"Downloading {len(papers)} paper(s) into {DOCS_FOLDER}/")
    failures = 0
    for arxiv_id, short_name in papers:
        if not download_one(arxiv_id, short_name):
            failures += 1
        time.sleep(3)  

    if failures:
        print(f"Done, but {failures} download(s) failed - just run it again to retry them.")
    else:
        print("Done - all papers downloaded.")


if __name__ == "__main__":
    main()
