"""
src/data/pdf_processor.py
──────────────────────────
Extract and chunk reference PDFs into ChatML training samples.
"""

import json
import logging
import re
from pathlib import Path

import mlflow
from tqdm import tqdm

logger = logging.getLogger(__name__)

PDF_TASK_MAP = {
    "dax_reference":    "dax_reference",
    "mquery_reference": "mquery_reference",
    "python_reference": "python_reference",
    "r_reference":      "r_reference",
}

CHUNK_INSTRUCTIONS = {
    "dax_reference":    "Explain the following DAX concept or pattern for Power BI:",
    "mquery_reference": "Explain the following M-Query concept or pattern for Power BI:",
    "python_reference": "Explain the following Python concept in the context of Power BI:",
    "r_reference":      "Explain the following R concept in the context of Power BI:",
}


def _extract_text(pdf_path: str) -> str:
    try:
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        return "\n\n".join(
            (p.extract_text() or "").strip() for p in reader.pages
        )
    except ImportError:
        raise ImportError("pypdf required: pip install pypdf>=4.0")
    except Exception as e:
        logger.error("PDF read failed %s: %s", pdf_path, e)
        return ""


def _chunk(text: str, chunk_tokens: int = 512, overlap: int = 64) -> list[str]:
    words = re.findall(r"\S+", text)
    step  = max(1, chunk_tokens - overlap)
    return [
        " ".join(words[i: i + chunk_tokens])
        for i in range(0, len(words), step)
        if " ".join(words[i: i + chunk_tokens]).strip()
    ]


def process_pdfs(
    pdf_dir: str,
    pdf_filenames: list[str],
    output_jsonl: str,
    chunk_tokens: int = 512,
    overlap: int = 64,
    system_prompt: str = "You are an expert Power BI engineering assistant.",
) -> int:
    """Extract, chunk, wrap as ChatML, write to output_jsonl. Returns sample count."""
    Path(output_jsonl).parent.mkdir(parents=True, exist_ok=True)
    total = 0

    with open(output_jsonl, "w", encoding="utf-8") as out:
        for fname in tqdm(pdf_filenames, desc="PDFs"):
            p = Path(pdf_dir) / fname
            if not p.exists():
                logger.warning("PDF not found: %s", p)
                continue

            stem      = p.stem
            task_type = PDF_TASK_MAP.get(stem, stem)
            instr     = CHUNK_INSTRUCTIONS.get(task_type, f"Explain: {fname}")
            text      = _extract_text(str(p))
            if not text.strip():
                logger.warning("Empty text: %s", fname)
                continue

            for i, chunk in enumerate(_chunk(text, chunk_tokens, overlap)):
                if len(chunk.strip()) < 40:
                    continue
                rec = {
                    "messages": [
                        {"role": "system",    "content": system_prompt},
                        {"role": "user",      "content": f"{instr}\n\n{chunk}"},
                        {"role": "assistant", "content": chunk},
                    ],
                    "task_type":   task_type,
                    "_source":     task_type,
                    "project_id":  f"pdf_{stem}",
                    "chunk_index": i,
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total += 1

    try:
        mlflow.log_metric("data/pdf_samples", total)
    except Exception:
        pass

    logger.info("PDF processing: %d samples → %s", total, output_jsonl)
    return total
