#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
import os, sys
import json
import math
import html
import argparse
import hashlib
import unicodedata
from pathlib import Path
from collections import Counter, defaultdict
from Test.tracer import Tracer
# ---------------------------
# Extraction PDF
# ---------------------------
try:
    import fitz  # PyMuPDF
except Exception as e:
    raise SystemExit("PyMuPDF requis. Installez-le : pip install pymupdf") from e

try:
    import pymupdf4llm  # optionnel
    HAS_PDF2MD = True
except Exception:
    HAS_PDF2MD = False


# ---------------------------
# Nettoyage & utilitaires
# ---------------------------

FR_EN_STOP = set("""
a ai as au aux avec avant après assez afin afin que afin-de pour pourvu que donc or mais car ni ou
de des du la le les l un une d en y à au aux chez dans par pour sous sur vers et ou mais donc or ni
que qui quoi dont où comme lorsque puisque puisque quand si tandis tandis que alors toutefois cependant
ce cette ces cet se sa son ses moi toi lui elle nous vous ils elles on leur leurs je tu il elle on
the a an and or nor but so for of off to from in on at into onto over under above below with without
is are was were be been being as if then than when while because although though unless until before
after during between among within without about around across per each any some no not only also very
""".split())

def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")

def normalize_spaces(s: str) -> str:
    s = html.unescape(s).replace("\xa0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def fix_hyphenation(s: str) -> str:
    # césure "renova-\ntion" -> "renovation"
    s = re.sub(r"(?<![A-Z])-\n(?=[a-zàâçéèêëîïôûùüÿñæœ])", "", s)
    # lignes séparées inutilement -> espace
    s = re.sub(r"(?<!\|)\n(?!\n|[-*•▪‣●–—]|[0-9]+\.)", " ", s)
    return s

def normalize_bullets(s: str) -> str:
    s = s.replace("•", "- ").replace("‣", "- ").replace("●", "- ").replace("▪", "- ")
    s = re.sub(r"^\s*[–—]\s*", "- ", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*-\s*-\s*", "- ", s, flags=re.MULTILINE)
    return s

def preclean_htmlish(text: str, table_aware: bool = True) -> str:
    """
    Remplace <br> par '\n' (ou ' ; ' à l'intérieur des lignes de tableau Markdown).
    Supprime les autres tags HTML simples.
    """
    text = html.unescape(text)
    lines = text.splitlines()
    out = []
    for ln in lines:
        if table_aware and re.match(r"^\s*\|.*\|\s*$", ln):
            ln = re.sub(r"(?i)<br\s*/?>", " ; ", ln)
        else:
            ln = re.sub(r"(?i)<br\s*/?>", "\n", ln)
        ln = re.sub(r"(?i)</?(?!br\b)[a-z][^>]*>", "", ln)
        out.append(ln)
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text

def approx_token_count(s: str) -> int:
    # approx FR/EN ~4 char/token
    return max(1, math.ceil(len(s) / 4))

def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]

# ---------------------------
# Détection titres
# ---------------------------

_heading_md_re = re.compile(r"^\s*(#{1,6})\s*(.+?)\s*$")
_list_re       = re.compile(r"^\s*(?:\d+(?:\.\d+)*[.)]|[-*•▪‣–—])\s+")

def split_first_sentence(text: str):
    m = re.match(r"\s*(.+?[\.!\?:])(?:\s+|$)(.*)", text, flags=re.DOTALL)
    if not m:
        t = text.strip()
        return (t, "") if t else ("", "")
    return m.group(1).strip(), (m.group(2) or "").strip()

def looks_like_heading(
    line: str,
    *,
    is_first_block: bool = False,
    first_block_is_heading: bool = True,
    all_caps_threshold: float = 0.70,
    max_len: int = 120,
):
    """
    Retourne (level, title) si 'line' ressemble à un titre, sinon None.
    Priorité: Markdown -> 1ère phrase (si premier bloc) -> MAJUSCULES -> Numérotation -> ':' court.
    """
    l = (line or "").strip()
    if not l:
        return None

    # 1) Markdown '#'
    m = _heading_md_re.match(l)
    if m:
        return (len(m.group(1)), m.group(2).strip().rstrip(":"))

    # 2) Premier bloc = titre (option)
    if first_block_is_heading and is_first_block:
        first, _ = split_first_sentence(l)
        if first:
            return (1, first.rstrip(":").strip())

    # 3) Majuscules
    letters_only = re.sub(r"[^A-Za-zÀ-ÿ]", "", l)
    if letters_only:
        ratio = sum(ch.isupper() for ch in letters_only) / len(letters_only)
        if ratio >= all_caps_threshold and 5 <= len(l) <= max_len:
            return (2, l.rstrip(":").strip())

    # 4) Numérotation "1.2 Titre" / "I. Titre"
    m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)*|[IVXLCM]+)\s*[).:-]?\s+(.+)$", l)
    if m:
        title = m.group(2).strip()
        depth = m.group(1).count(".") + 1
        return (min(6, depth), title.rstrip(":"))

    # 5) Ligne courte finissant par ':'
    if len(l) <= 80 and l.endswith(":"):
        return (3, l[:-1].strip())

    return None

# ---------------------------
# Nettoyage en-têtes / pieds
# ---------------------------

def strip_headers_footers(pages_lines, top_n=2, bottom_n=2, min_ratio=0.5):
    header_counts = Counter()
    footer_counts = Counter()
    total = len(pages_lines)

    for lines in pages_lines:
        if not lines:
            continue
        header = tuple(lines[:top_n])
        footer = tuple(lines[-bottom_n:]) if len(lines) >= bottom_n else tuple()
        if header: header_counts[header] += 1
        if footer: footer_counts[footer] += 1

    header_to_strip = {h for h, c in header_counts.items() if c / total >= min_ratio}
    footer_to_strip = {f for f, c in footer_counts.items() if c / total >= min_ratio}

    new_pages = []
    for lines in pages_lines:
        h = tuple(lines[:top_n])
        f = tuple(lines[-bottom_n:]) if len(lines) >= bottom_n else tuple()
        start = top_n if h in header_to_strip else 0
        end = len(lines) - bottom_n if f in footer_to_strip else len(lines)
        new_pages.append(lines[start:end])
    return new_pages

# ---------------------------
# Extraction texte (pages)
# ---------------------------

def extract_pages_text(pdf_path: Path):
    doc = fitz.open(pdf_path)
    try:
        if HAS_PDF2MD:
            # markdown global -> découpage par pages si possible
            md = pymupdf4llm.to_markdown(doc)
            pages = re.split(r"(?:^|\n)#+\s*Page\s+\d+\s*\n", md)
            if len(pages) > 1:
                pages = [p for p in pages if p.strip()]
            else:
                # fallback par page
                pages = []
                for page in doc:
                    text = page.get_textbox("markdown") or page.get_textbox("text")
                    pages.append(text)
        else:
            pages = []
            for page in doc:
                text = page.get_textbox("markdown") or page.get_textbox("text")
                pages.append(text)
        return pages
    finally:
        doc.close()

def to_lines_per_page(pages_text, table_aware_br=True):
    per_page = []
    for t in pages_text:
        t = preclean_htmlish(t, table_aware=table_aware_br)
        t = normalize_spaces(t)
        t = normalize_bullets(t)
        lines = [ln.rstrip() for ln in t.splitlines()]
        per_page.append(lines)
    # retirer en-têtes/pieds communs
    per_page = strip_headers_footers(per_page)
    return per_page

def rebuild_paragraphs(lines):
    paras, buf = [], []
    for ln in lines:
        if ln.strip() == "":
            if buf:
                paras.append(" ".join(buf).strip())
                buf = []
        else:
            buf.append(ln.strip())
    if buf:
        paras.append(" ".join(buf).strip())
    return paras

# ---------------------------
# Segmentation structurelle
# ---------------------------

def split_by_structure(pages_lines):
    """
    -> éléments séquentiels avec type 'heading' ou 'paragraph'
    Chaque élément inclut page_start/page_end et section_path en cours.
    """
    elements = []
    section_path = []

    first_block_seen = False

    for pi, lines in enumerate(pages_lines):
        if not lines:
            continue

        # reconstruire paragraphes
        paragraphs = rebuild_paragraphs(lines)
        for pj, p in enumerate(paragraphs):
            if not p.strip():
                continue

            # Détection titre : passe la première ligne du paragraphe
            first_line = p.split("\n", 1)[0]
            h = looks_like_heading(first_line, is_first_block=not first_block_seen)
            if h is not None:
                first_block_seen = True
                level, title = h
                # réduire/ajuster la profondeur du chemin
                # H1..H6 -> profondeur correspondante
                level = max(1, min(6, level))
                # on tronque/étend le chemin
                if len(section_path) >= level:
                    section_path = section_path[:level-1]
                # push
                section_path.append(title)

                elements.append({
                    "type": "heading",
                    "level": level,
                    "title": title,
                    "section_path": " > ".join(section_path),
                    "page_start": pi+1, "page_end": pi+1,
                })
            else:
                first_block_seen = True
                # paragraphe nettoyé final
                text = fix_hyphenation(p)
                if not text.strip():
                    continue
                elements.append({
                    "type": "paragraph",
                    "text": text.strip(),
                    "section_path": " > ".join(section_path),
                    "page_start": pi+1, "page_end": pi+1,
                })

    return elements

# ---------------------------
# Chunking + métadonnées
# ---------------------------

def chunk_elements(elements, doc_id: str, max_chars=1800, overlap=200, prepend_breadcrumbs=True):
    """
    Concatène paragraphes en chunks <= max_chars, en préfixant par les breadcrumbs.
    Ajoute prev_id / next_id, keywords, et text_for_embedding enrichi.
    """
    # Regroupe en blocs consécutifs de paragraphes (les headings servent de contexte)
    chunks, buf, buf_len = [], [], 0
    current_path = ""
    current_pages = []

    def breadcrumbs():
        return current_path

    def flush():
        nonlocal buf, buf_len, current_pages
        if not buf:
            return
        text = "\n\n".join(buf).strip()
        # Construit le texte enrichi pour l'embedding
        if prepend_breadcrumbs and breadcrumbs():
            enriched = f"{breadcrumbs()}\n\n{text}"
        else:
            enriched = text

        page_start = min(current_pages) if current_pages else None
        page_end   = max(current_pages) if current_pages else None

        chunk_id = f"{doc_id}-{len(chunks):05d}"
        chunks.append({
            "id": chunk_id,
            "doc_id": doc_id,
            "chunk_idx": len(chunks),
            "text": text,                        # pour affichage
            "text_for_embedding": enriched,      # pour la base vectorielle
            "meta": {
                "section_path": breadcrumbs(),
                "page_start": page_start,
                "page_end": page_end,
                "chars": len(text),
                "approx_tokens": approx_token_count(enriched),
                "hash": sha1(enriched),
                "keywords": extract_keywords(text),
            }
        })
        # préparer le prochain buffer avec overlap
        tail = text[-overlap:] if overlap > 0 and len(text) > overlap else ""
        buf = [tail] if tail else []
        buf_len = len(tail)
        current_pages = []

    for el in elements:
        if el["type"] == "heading":
            # nouveau contexte
            current_path = el.get("section_path", "")
            # on ne pousse pas le heading dans le texte, mais on flush si le buffer est bien rempli
            continue

        if el["type"] == "paragraph":
            t = el["text"]
            if (buf_len + len(t) + 2) > max_chars and buf:
                flush()
            buf.append(t)
            buf_len += len(t) + 2
            current_pages.extend(range(el["page_start"], el["page_end"]+1))

    flush()

    # Ajout des liens prev/next
    for i, ch in enumerate(chunks):
        ch["prev_id"] = chunks[i-1]["id"] if i > 0 else None
        ch["next_id"] = chunks[i+1]["id"] if i < len(chunks)-1 else None

    return chunks

# ---------------------------
# Mots-clés simples (sans NLP externe)
# ---------------------------

WORD_RE = re.compile(r"[A-Za-zÀ-ÿ0-9][A-Za-zÀ-ÿ0-9\-']+")

def tokenize_simple(text: str):
    return [w.lower() for w in WORD_RE.findall(strip_accents(text))]

def extract_keywords(text: str, topk: int = 10):
    toks = tokenize_simple(text)
    toks = [t for t in toks if len(t) >= 3 and t not in FR_EN_STOP]
    if not toks:
        return []
    # unigrams
    cnt = Counter(toks)
    # bigrams frugaux
    bigrams = Counter(zip(toks, toks[1:]))
    # score hybride
    scores = {}
    for w, c in cnt.items():
        scores[w] = c
    for (w1, w2), c in bigrams.items():
        if c >= 2:
            scores[f"{w1} {w2}"] = c * 2
    # top-k
    return [w for w, _ in Counter(scores).most_common(topk)]

# ---------------------------
# Pipeline principal
# ---------------------------

# def pdf_to_vector_chunks(pdf_path: Path, max_chars=1800, overlap=200, table_aware_br=True):
    
#     pdf_path = Path(pdf_path)
#     pages_text = extract_pages_text(pdf_path)
#     pages_lines = to_lines_per_page(pages_text, table_aware_br=table_aware_br)
#     elements = split_by_structure(pages_lines)
#     chunks = chunk_elements(elements, pdf_path.stem, max_chars=max_chars, overlap=overlap)
#     return chunks, elements

def pdf_to_vector_chunks(pdf_path, max_chars=1800, overlap=200, table_aware_br=True,
                         debug: bool = False, tracer: Tracer | None = None):
    from pathlib import Path
    pdf_path = Path(pdf_path)
    tr = tracer or Tracer(enabled=debug)

    with tr.step("pdf.extract_pages_text", file=str(pdf_path)):
        pages_text = extract_pages_text(pdf_path)

    with tr.step("pdf.to_lines_per_page"):
        pages_lines = to_lines_per_page(pages_text, table_aware_br=table_aware_br)

    with tr.step("pdf.split_by_structure"):
        elements = split_by_structure(pages_lines)

    with tr.step("pdf.chunk_elements", max_chars=max_chars, overlap=overlap):
        chunks = chunk_elements(elements, pdf_path.stem, max_chars=max_chars, overlap=overlap)

    return chunks, elements

# ---------------------------
# CLI
# ---------------------------

def main():
    ap = argparse.ArgumentParser(description="PDF -> chunks propres + métadonnées pour base vectorielle")
    ap.add_argument("pdf", type=str, help="Chemin du PDF")
    ap.add_argument("--chunk-chars", type=int, default=1800, help="Taille max d’un chunk (caractères)")
    ap.add_argument("--overlap", type=int, default=200, help="Chevauchement (caractères) entre chunks")
    ap.add_argument("--jsonl", action="store_true", help="Sortie JSONL (1 chunk / ligne)")
    ap.add_argument("--no-table-aware-br", action="store_true", help="Ne pas traiter <br> de façon spéciale dans les tableaux Markdown")
    args = ap.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise SystemExit(f"Fichier introuvable: {pdf_path}")

    chunks, elements = pdf_to_vector_chunks(
        pdf_path,
        max_chars=args.chunk_chars,
        overlap=args.overlap,
        table_aware_br=not args.no_table_aware_br
    )

    # Sortie par défaut: seulement les chunks (prêt pour une base vectorielle)
    if args.jsonl:
        for ch in chunks:
            print(json.dumps(ch, ensure_ascii=False))
    else:
        print(json.dumps(chunks, ensure_ascii=False, indent=2))

    # Si besoin d’inspecter la segmentation brute (titres/paragraphes), décommentez :
    print(json.dumps(elements, ensure_ascii=False, indent=2), file=sys.stderr)

if __name__ == "__main__":
    main()



# =========================
# Test SLM
# =========================
# import glob
# MODEL_SLM_DIR = "/bigdata/UC_agent_augment%C3%A9_GPD/connaissance"
# pdf_path = sorted(glob.glob(os.path.join(MODEL_SLM_DIR, "*.pdf")))[0]
# chunks, elements = pdf_to_vector_chunks(
#     pdf_path,
#     max_chars=1000,
#     overlap=200,
#     table_aware_br=not True
# )

# system = (
#     "Tu es un assistant qui répond UNIQUEMENT à partir des extraits fournis dans le context par l'embedding.\n"
#     "Tu convertis la question en requête optimisée pour l’embedding.\n"
#     # "Si l'information n'est pas dans le context, dis-le clairement  à moins qu'on te demande un résumé.\n"
# )
# blocks = []
# for i, (txt, m) in enumerate(zip(chunks, elements), start=1):
#     sp = m.get("section_path","")
#     p1, p2 = m.get("page_start"), m.get("page_end")
#     pages = f"(p.{p1}" + (f"–{p2}" if p2 and p2!=p1 else "") + ")"
#     ref = f"[{i}] {sp} {pages}".strip()
#     blocks.append(f"{ref}\n {txt}")

# # blocks = [chunks[0]["text_for_embedding"], chunks[1]["text_for_embedding"]]
# question = "Le document parle de quoi ?"
# blocks = "\n\n".join(blocks) + "\n"
# prompt = (
#     f"<start_of_turn>system\n"
#     f"{system}\n"
#     f"<end_of_turn>\n"
#     f"<start_of_turn>context\n"
#     f"{blocks}\n"
#     f"<end_of_turn>\n"
#     f"<start_of_turn>user\n"
#     f"{question}\n"
#     "<end_of_turn>\n"
#     "<start_of_turn>model\n"    )

# # Chargement du modèle avec utilisation maximale du CPU
# slm = Llama(
#     model_path=MODEL,
#     n_threads=54,
#     n_batch=2048,
#     n_ctx=4096,
#     use_mlock=True,   # Réduit les swaps, utile sur serveur
#     verbose=False
# )

# out = slm(prompt,
#         temperature=0.7,
#         max_tokens=250,
#         top_p=0.95,
#         repeat_penalty=1.1,     # recommandé pour Gemma 2
#         # stops par défaut gérés par le chat_format "gemma" ; on peut ajouter:
#         stop=["<start_of_turn>""<end_of_turn>"]
#     )
