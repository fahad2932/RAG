import os
import re
import json
from typing import Optional

from langchain_ollama import OllamaLLM  # pip install langchain-ollama


# =========================
# CONFIG
# =========================
BASE_DIR = "/app/py-scripts"
CONVERTED_DIR = os.path.join(BASE_DIR, "converted_pdfs")
INVOICES_DIR = os.path.join(BASE_DIR, "invoices")

MODEL_NAME = "llm-md-json"  # Ollama Modelfile defines system + params


# =========================
# JSON EXTRACTION
# =========================
BACKTICK_JSON_RE = re.compile(
    r"```(?:json)?\s*(.*?)```",
    flags=re.DOTALL | re.IGNORECASE
)


def extract_raw_json(text: str) -> Optional[str]:
    """Extract first top-level JSON object or array using brace matching."""
    stack = []
    start = None

    for i, ch in enumerate(text):
        if ch in "{[":
            if not stack:
                start = i
            stack.append(ch)
        elif ch in "}]":
            if not stack:
                continue
            stack.pop()
            if not stack and start is not None:
                return text[start:i + 1]
    return None


def extract_json(text: str) -> Optional[str]:
    backtick_match = BACKTICK_JSON_RE.findall(text)
    if backtick_match:
        return backtick_match[0].strip()
    return extract_raw_json(text)


# =========================
# FILE HELPERS
# =========================
def read_md(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def write_json(path: str, obj: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# =========================
# MAIN
# =========================
def main():
    os.makedirs(INVOICES_DIR, exist_ok=True)

    # All system prompt + params come from Ollama Modelfile
    llm = OllamaLLM(model=MODEL_NAME)

    md_files = []
    for root, _, files in os.walk(CONVERTED_DIR):
        for name in files:
            if name.lower().endswith(".md"):
                md_files.append(os.path.join(root, name))
            elif name.lower().endswith(".mdi"):
                print(f"[skip] Non-.md file skipped: {name}")

    if not md_files:
        print(f"[info] No .md files found in {CONVERTED_DIR}")
        return

    converted = 0

    for md_path in sorted(md_files):
        base_name = os.path.splitext(os.path.basename(md_path))[0]
        output_json_path = os.path.join(INVOICES_DIR, f"{base_name}.json")

        # ✅ FINAL, CORRECT SKIP LOGIC
        if os.path.isfile(output_json_path):
            print(f"[skip] Already converted: {base_name}.json")
            continue

        print(f"\n=== Processing: {md_path} ===")

        md_text = read_md(md_path).strip()
        if not md_text:
            print(f"[warn] Empty markdown: {md_path}")
            continue

        prompt = f"""
Extract invoice data from the document below.

IMPORTANT:
- Do NOT skip any service line present in the invoice.
- Every billed service must appear exactly once in JSON.
- Return ONLY valid JSON.

DOCUMENT:
{md_text}
""".strip()

        print("[llm] Streaming response (live):")
        buffer = []

        try:
            for chunk in llm.stream(prompt):
                print(chunk, end="", flush=True)
                buffer.append(chunk)
            print("\n--- (end of live response) ---")
        except Exception as e:
            print(f"[error] LLM stream failed for {md_path}: {e}")
            continue

        response_text = "".join(buffer)

        json_block = extract_json(response_text)
        if not json_block:
            print(f"[warn] No JSON found for {md_path}")
            continue

        try:
            obj = json.loads(json_block)
        except json.JSONDecodeError as e:
            print(
                f"[warn] JSON decode error for {md_path}: {e}\n"
                f"Extracted (first 500 chars):\n{json_block[:500]}"
            )
            continue

        obj["source_file"] = os.path.basename(md_path)

        write_json(output_json_path, obj)
        converted += 1
        print(f"[write] {output_json_path}")

    print(f"\n[done] Converted {converted} invoice(s)")


if __name__ == "__main__":
    main()