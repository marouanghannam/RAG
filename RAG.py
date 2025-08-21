"""
1. prend un PDF en entrée,
2. nettoie et chunk le contenu par blocs homogènes (paragraphes/listes) avec le chemin de section et les numéros de page,
3. calcule des embeddings en local avec intfloat/multilingual-e5-large-instruct,
4. stocke texte + métadatas + embeddings dans DuckDB et crée l’index vectoriel (VSS, cosine),
5. expose une fonction de recherche (préfixe E5 query:) prête pour alimenter un SLM Gemma 2 Instruct.
pip install -U pymupdf pymupdf4llm duckdb sentence-transformers numpy regex
# (Optionnel) accélérer sur CPU AVX/AVX2 : pip install -U torch --index-url https://download.pytorch.org/whl/cpu

"""
import argparse, json, re, hashlib, time
from pathlib import Path

import duckdb
import numpy as np
import regex as rx
import fitz  # PyMuPDF
from pymupdf4llm import to_markdown
from sentence_transformers import SentenceTransformer

import gc
gc.collect()

# =========================
# Réglages généraux
# =========================
TOKEN_BUDGET = 300  # ~200–400 tokens recommandé
def approx_tokens(s: str) -> int: return max(1, len(s)//4)

# =========================
# Normalisation de texte
# =========================
def normalize_text(s: str) -> str:
    s = s.replace("\u00AD", "")                    # soft hyphen
    s = rx.sub(r"(?<=\w)-\n(?=\w)", "", s)         # casse césures
    s = rx.sub(r"[ \t]+", " ", s)                  # espaces multiples
    s = rx.sub(r"\n{3,}", "\n\n", s)               # trop de sauts de ligne
    return s.strip()

# =========================
# Détection entête/pied récurrents
# =========================
def detect_boilerplate(page_texts, min_len=12, min_pages=3, min_count=2, ratio=0.8):
    n = len(page_texts)
    if n < min_pages:
        return set()
    tops, bottoms = {}, {}
    for t in page_texts:
        lines = [l.strip() for l in t.splitlines() if l.strip()]
        if not lines: 
            continue
        top = lines[0][:160]; bot = lines[-1][:160]
        if len(top) >= min_len: tops[top] = tops.get(top, 0) + 1
        if len(bot) >= min_len: bottoms[bot] = bottoms.get(bot, 0) + 1
    boiler = set()
    for k, v in {**tops, **bottoms}.items():
        if v >= min_count and (v / n) >= ratio:
            boiler.add(k)
    return boiler

# =========================
# Extraction Markdown par page
# =========================
# def extract_markdown_pages(pdf_path: str):
#     data = to_markdown(pdf_path, page_chunks=True)  # liste de dicts (un par page)
#     pages_md = []
#     for d in data:
#         txt = d.get("text", "")
#         if isinstance(txt, list):  # par sécurité
#             txt = "\n".join(txt)
#         pages_md.append(str(txt).strip())
#     return pages_md
def extract_markdown_pages(pdf_path: str, min_chars: int = 30):

    doc = fitz.open(pdf_path)
    n = len(doc)
    pages_md = [""] * n

        # 2) Per-page si vide/court
    for i in range(n):
        if len(pages_md[i]) >= min_chars:
            continue
        try:
            md = to_markdown(doc, pages=[i])  # renvoie str
            if isinstance(md, list):
                md = "\n".join(md)
            md = str(md).strip()
        except Exception:
            md = ""
        if len(md) < min_chars:
            # fallback texte brut
            md = doc[i].get_text("text").strip()
        pages_md[i] = md
    return pages_md

# =========================
# Parsing structure (titres/listes/paragraphes)
# =========================
_heading_re = rx.compile(r"^(#{1,6})\s*(.+)$", rx.M)         # "#Titre" ou "# Titre"
_list_re    = rx.compile(r"^(\d+(\.\d+)*[.)]|[-•▪])\s+", rx.M)

def split_by_structure(md: str):
    """Renvoie une liste d'éléments {type:'heading'|'list'|'paragraphs', ...}"""
    elements = []
    current = {"type":"paragraphs", "text":""}
    for line in md.splitlines():
        m = _heading_re.match(line)
        if m:
            if current["text"].strip():
                elements.append(current); current = {"type":"paragraphs","text":""}
            elements.append({"type":"heading","level":len(m.group(1)),"title":m.group(2).strip()})
            continue
        if _list_re.match(line):
            if current["type"]!="list" and current["text"].strip():
                elements.append(current); current = {"type":"list","text":""}
            current["type"]="list"; current["text"] += line+"\n"
        else:
            if current["type"]!="paragraphs" and current["text"].strip():
                elements.append(current); current = {"type":"paragraphs","text":""}
            current["type"]="paragraphs"; current["text"] += line+"\n"
    if current["text"].strip():
        elements.append(current)
    return elements

# =========================
# Chunking multi-pages
# =========================
def chunk_pages_homogeneous(pages_elements, doc_id):
    """
    Conserve le chemin de section à travers les pages.
    Un chunk = paragraphes OU liste (jamais mix).
    Ajoute page_start/page_end (1-based).
    """
    chunks = []
    section_path = []
    cur_text = ""; cur_type = None
    cur_page_start = None; cur_page_end = None
    chunk_idx = 0

    def flush():
        nonlocal cur_text, cur_type, cur_page_start, cur_page_end, chunk_idx
        txt = normalize_text(cur_text)
        if txt:
            chunk_id = f"{doc_id}-{chunk_idx:05d}"
            chunks.append({
                "id": chunk_id,
                "doc_id": doc_id,
                "chunk_idx": chunk_idx,
                "text": txt,
                "meta": {
                    "section_path": " > ".join(section_path),
                    "element_type": cur_type or "paragraphs",
                    "level": None,
                    "page_start": cur_page_start,
                    "page_end": cur_page_end,
                }
            })
            chunk_idx += 1
        cur_text = ""; cur_type = None; cur_page_start = None; cur_page_end = None

    for p_idx, elements in enumerate(pages_elements, start=1):
        for el in elements:
            if el["type"] == "heading":
                if cur_text: flush()
                level = el["level"]
                if len(section_path) >= level:
                    section_path = section_path[:level-1]
                section_path.append(el["title"])
                continue

            etype = "list" if el["type"] == "list" else "paragraphs"
            if cur_text and cur_type != etype:
                flush()
            cur_type = etype

            units = ([li for li in el["text"].splitlines() if li.strip()]
                     if etype=="list"
                     else [p for p in el["text"].split("\n\n") if p.strip()])

            for u in units:
                u = u.strip()
                if not u: 
                    continue
                if cur_page_start is None:
                    cur_page_start = p_idx
                cur_page_end = p_idx

                # Unité trop longue -> coupe par phrases
                if etype == "paragraphs" and approx_tokens(u) > TOKEN_BUDGET:
                    for s in re.split(r"(?<=[.!?])\s+", u):
                        s = s.strip()
                        if not s: continue
                        if cur_text and approx_tokens(cur_text + " " + s) > TOKEN_BUDGET:
                            flush(); cur_type = etype
                            cur_page_start = cur_page_start or p_idx
                            cur_page_end = p_idx
                        cur_text = (cur_text + " " + s).strip() if cur_text else s
                    continue

                candidate = (cur_text + ("\n\n" if etype=="paragraphs" and cur_text else "\n") + u) if cur_text else u
                if cur_text and approx_tokens(candidate) > TOKEN_BUDGET:
                    flush(); cur_type = etype
                    cur_page_start = p_idx; cur_page_end = p_idx
                    cur_text = u
                else:
                    sep = ("\n\n" if etype=="paragraphs" and cur_text else "\n") if cur_text else ""
                    cur_text = (cur_text + sep + u) if cur_text else u

    if cur_text:
        flush()

    return chunks

# =========================
# Fallbacks
# =========================
def extract_plain_text_pages(pdf_path: str):
    doc = fitz.open(pdf_path)
    pages = [p.get_text("text").strip() for p in doc]
    doc.close()
    return pages

def naive_chunks_per_page(pages_text, doc_id, budget=TOKEN_BUDGET):
    chunks = []; chunk_idx = 0
    for i, text in enumerate(pages_text, start=1):
        paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        cur = ""
        def add(t):
            nonlocal chunk_idx
            if not t.strip(): return
            cid = f"{doc_id}-{chunk_idx:05d}"
            chunks.append({
                "id": cid, "doc_id": doc_id, "chunk_idx": chunk_idx, "text": t,
                "meta": {"section_path":"", "element_type":"paragraphs", "level":None, "page_start": i, "page_end": i}
            })
            chunk_idx += 1
        for p in paras:
            if approx_tokens(p) <= budget:
                if cur and approx_tokens(cur + "\n\n" + p) > budget:
                    add(cur); cur = ""
                cur = (cur + "\n\n" + p).strip() if cur else p
            else:
                for s in re.split(r"(?<=[.!?])\s+", p):
                    if cur and approx_tokens(cur + " " + s) > budget:
                        add(cur); cur = ""
                    cur = (cur + " " + s).strip() if cur else s
        if cur: add(cur)
    return chunks

# =========================
# Embeddings (E5 multilingual instruct)
# =========================
MODEL_NAME = "/home/mamar/models/multilingual-e5-large-instruct"
def load_e5_model():
    model = SentenceTransformer(MODEL_NAME, trust_remote_code=True, local_files_only=True, device="cpu")
    dim = model.get_sentence_embedding_dimension()
    return model, dim

def embed_passages(model, texts, batch_size=32):
    # E5: documents -> prefix "passage: "
    inputs = [f"passage: {t}" for t in texts]
    emb = model.encode(inputs, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return emb  # (N, dim), float32

def embed_query(model, query: str):
    # E5: query -> prefix "query: "
    v = model.encode([f"query: {query}"], convert_to_numpy=True, normalize_embeddings=True)[0]
    return v

# =========================
# Stockage DuckDB + VSS
# =========================
def init_duckdb(db_path: str, dim: int):
    con = duckdb.connect(db_path)

    # Tente d'installer/charger VSS (si offline, on continuera sans index)
    has_hnsw = True
    try:
        con.execute("INSTALL vss;")
        con.execute("LOAD vss;")
        # Activer la persistance expérimentale si DB sur disque
        con.execute("SET hnsw_enable_experimental_persistence = true;")
    except Exception as e:
        print(f"[WARN] Extension vss indisponible ({e}) → pas d'index HNSW.")
        has_hnsw = False

    con.execute(f"""
    CREATE TABLE IF NOT EXISTS chunks (
      id TEXT PRIMARY KEY,
      doc_id TEXT,
      chunk_idx INTEGER,
      text TEXT,
      meta JSON,
      created_at TIMESTAMP DEFAULT now(),
      page_start INTEGER,
      page_end INTEGER,
      embedding FLOAT[{dim}]
    );
    CREATE INDEX IF NOT EXISTS idx_doc ON chunks(doc_id);
    """)

    if has_hnsw:
        # Index HNSW (cosine). Paramètres par défaut acceptables pour ton volume.
        try:
            con.execute(f"""
            CREATE INDEX IF NOT EXISTS idx_chunks_embedding
            ON chunks USING HNSW (embedding)
            WITH (metric='cosine', ef_construction=128, M=16);
            """)
        except Exception as e:
            print(f"[WARN] Création HNSW échouée ({e}) → on continue sans index.")
    return con

def upsert_chunks(con, doc_id: str, chunks: list, emb: np.ndarray):
    assert len(chunks) == len(emb)
    rows = []
    for c, e in zip(chunks, emb):
        rows.append((
            c["id"], doc_id, c["chunk_idx"], c["text"], json.dumps(c["meta"], ensure_ascii=False),
            c["meta"].get("page_start"), c["meta"].get("page_end"), e.tolist()
        ))
    con.executemany("""
        INSERT OR REPLACE INTO chunks
        (id, doc_id, chunk_idx, text, meta, page_start, page_end, embedding)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, rows)

def search(con, model, query: str, top_k=5):
    qv = embed_query(model, query).tolist()
    dim = len(qv)

    # Tri par distance cosinus (accéléré si HNSW dispo, sinon scan linéaire)
    rows = con.execute(f"""
        SELECT id, doc_id, chunk_idx, text, meta, d AS distance
        FROM (
            SELECT id, doc_id, chunk_idx, text, meta,
                   array_cosine_distance(embedding, CAST(? AS FLOAT[{dim}])) AS d
            FROM chunks
        )
        ORDER BY distance
        LIMIT ?;
    """, [qv, top_k]).fetchall()
    return rows


# =========================
# Pipeline principal
# =========================
def build_index(pdf_path: str, db_path: str, doc_id: str, debug=False):
    t0 = time.time()
    pages_md = extract_markdown_pages(pdf_path)
    if debug:
        print(f"[DEBUG] pages={len(pages_md)}; chars/page≈ {[len(p) for p in pages_md][:8]} ...")
    boiler = detect_boilerplate(pages_md)
    cleaned_pages = []
    for md in pages_md:
        keep = []
        for l in md.splitlines():
            s = l.strip()
            if not s: continue
            if s.isdigit(): continue
            if s[:160] in boiler: continue
            keep.append(s)
        cleaned_pages.append("\n".join(keep))
    # fallback si vidage total
    if sum(len(p) for p in cleaned_pages) == 0:
        if debug: print("[WARN] Nettoyage trop agressif → on garde l'original Markdown.")
        cleaned_pages = pages_md

    pages_elements = [split_by_structure(md) for md in cleaned_pages]
    chunks = chunk_pages_homogeneous(pages_elements, doc_id)
    if not chunks:
        if debug: print("[WARN] 0 chunk après structuration → fallback texte brut.")
        pages_text = extract_plain_text_pages(pdf_path)
        chunks = naive_chunks_per_page(pages_text, doc_id, TOKEN_BUDGET)

    # Embeddings E5
    model, dim = load_e5_model()
    emb = embed_passages(model, [c["text"] for c in chunks])

    # Stockage + index
    con = init_duckdb(db_path, dim)
    upsert_chunks(con, doc_id, chunks, emb)
    con.close()

    if debug:
        print(f"[DEBUG] Build complet en {time.time()-t0:.2f}s – {len(chunks)} chunks – dim={dim}")

    return len(chunks), dim


# =========================
#1) Prompt & post-traitement
# =========================
def build_prompt(question: str, contexts: list[str], cite_meta: list[dict]) -> str:
    """
    Construit un prompt 'instruct' compact pour Gemma 2 Instruct.
    contexts: liste de textes (chunks)
    cite_meta: liste de meta associées (section_path, page_start, ...)
    """
    # Colle les extraits avec références (doc/page) pour traçabilité
    ctx_lines = []
    for i, (txt, m) in enumerate(zip(contexts, cite_meta), start=1):
        sp = m.get("section_path","")
        p1, p2 = m.get("page_start"), m.get("page_end")
        ref = f"(p.{p1}" + (f"–{p2}" if p2 and p2!=p1 else "") + ")"
        if sp: ref = f"{sp} {ref}"
        ctx_lines.append(f"[{i}] {ref}\n{txt}")
    ctx = "\n\n".join(ctx_lines)

    system = (
        "Tu es un assistant qui répond UNIQUEMENT à partir des extraits fournis.\n"
        "Si l'information n'est pas dans les extraits, dis-le clairement.\n"
        "Réponds en français, cite les passages en utilisant [n] si utile."
    )
    user = (
        f"Question : {question}\n\n"
        f"Extraits (ne pas inventer) :\n{ctx}\n\n"
        "Consignes :\n"
        "- Réponds de façon concise et exacte.\n"
        "- Si nécessaire, liste les étapes/points.\n"
        "- Termine par une courte section 'Sources' listant les [n] utilisés.\n"
    )
    prompt = (
        f"<start_of_turn>system\n"
        f"{system}\n"
        f"<end_of_turn>\n"
        f"<start_of_turn>context\n"
        f"{ctx}\n"
        f"<end_of_turn>\n"
        f"<start_of_turn>user\n"
        f"{question}\n"
        "<end_of_turn>\n"
        "<start_of_turn>model\n"    )
    # Pour Gemma 2 Instruct, on utilisera la chat template HF ou on enverra `prompt` brut à Ollama
    return system, prompt

# =========================
# 2) Backends Gemma 2 Instruct
# =========================
# HF: pip install -U transformers accelerate torch  # torch CPU ou GPU selon ton env
from transformers import AutoTokenizer, AutoModelForCausalLM
import glob, os
MODEL_SLM_DIR = "/home/mamar/models/gemma-3-1b-it-qat-q4_0"
MODEL = sorted(glob.glob(os.path.join(MODEL_SLM_DIR, "*.gguf")))[0]
# === Gemma 2 via llama.cpp (CPU) ===
from llama_cpp import Llama
import json

_GEMMA_LLM = None

def load_gemma_llamacpp(model_path: str,
                        n_ctx: int = 8192,
                        n_threads: int = None,
                        seed: int = 0):
    """
    Charge un modèle Gemma 2 Instruct au format GGUF.
    - model_path : chemin .gguf (ex: gemma-2-9b-it.Q4_K_M.gguf)
    - n_ctx : fenêtre de contexte (Gemma 2 ~8k)
    - n_threads : nb de threads CPU (None = auto)
    - seed : pour reproductibilité
    """
    global _GEMMA_LLM
    if _GEMMA_LLM is not None:
        return _GEMMA_LLM
    _GEMMA_LLM = Llama(
        model_path=model_path,
        n_ctx=n_ctx,
        n_threads=n_threads or 0,   # 0 = auto
        n_gpu_layers=0,             # 100% CPU
        seed=seed,        
        verbose=False,
    )
    return _GEMMA_LLM

def build_rag_messages_for_gemma(question: str, contexts: list[str], metas: list[dict]):
    """
    Construit des messages 'chat' robustes pour Gemma 2.
    Par prudence, on met les consignes directement dans le message user
    (certaines conversions ignorent le rôle system).
    """
    blocks = []
    for i, (txt, m) in enumerate(zip(contexts, metas), start=1):
        sp = m.get("section_path","")
        p1, p2 = m.get("page_start"), m.get("page_end")
        pages = f"(p.{p1}" + (f"–{p2}" if p2 and p2!=p1 else "") + ")"
        ref = f"[{i}] {sp} {pages}".strip()
        blocks.append(f"{ref}\n {txt}")

    system = (
        "Tu es un assistant qui répond UNIQUEMENT à partir des extraits fournis dans le context pa l'embedding.\n"
        "Tu convertis la question en requête optimisée pour l’embedding.\n"
        # "Si l'information n'est pas dans le context, dis-le clairement  à moins qu'on te demande un résumé.\n"
    )
    user = (
        f"{system}\n\n"
        f"Question : {question}\n\n"
        "Extraits :\n" + "\n\n".join(blocks) +
        "\n\nConsignes :\n- Réponse concise et exacte\n- Termine par 'Sources: [n, ...]'"
    )
    prompt = (
        f"<start_of_turn>system\n"
        f"{system}\n"
        f"<end_of_turn>\n"
        f"<start_of_turn>context\n"
        f"{"\n\n".join(blocks)}\n"
        f"<end_of_turn>\n"
        f"<start_of_turn>user\n"
        f"{question}\n"
        "<end_of_turn>\n"
        "<start_of_turn>model\n"    )
    # Gemma 2 Instruct (GGUF) tolère très bien 1 seul message 'user'
    print(prompt)
    return [{"role": "user", "content": prompt}]

# =========================
# 3) Recherche + Q/R (utilise ton index E5 + DuckDB)
# =========================
def answer_with_gemma_llamacpp(db_path: str,
                               question: str,
                               model_path: str,
                               top_k: int = 5,
                               n_ctx: int = 8192,
                               n_threads: int = 4,
                               temperature: float = 0.2,
                               max_new_tokens: int = 512):
    """
    Chaîne complète : E5 (query) -> DuckDB (retrieve) -> Gemma 2 (CPU, llama.cpp)
    Retourne (réponse, sources)
    """
    import duckdb
    # 1) Retrieve via E5
    model_e5, _ = load_e5_model()
    con = duckdb.connect(db_path)
    try:
        con.execute("LOAD vss;")
    except Exception:
        pass
    hits = search(con, model_e5, question, top_k=top_k)  # [(id, doc_id, idx, text, meta_json, dist)]
    print(hits)
    con.close()
    if not hits:
        return "Aucun contexte pertinent trouvé.", []

    ctxs, metas = [], []
    for _, _, _, text, meta, _ in hits:
        m = meta if isinstance(meta, dict) else json.loads(meta)
        ctxs.append(text); metas.append(m)
    # print(ctxs)
    # 2) Préparer messages pour Gemma
    messages = build_rag_messages_for_gemma(question, ctxs, metas)
    # print(messages)
    # 3) Generer via llama.cpp (CPU)
    llm = load_gemma_llamacpp(model_path=model_path, n_ctx=n_ctx, n_threads=n_threads)
    out = llm.create_chat_completion(
        messages=messages,
        temperature=temperature,
        max_tokens=max_new_tokens,
        # n_batch=1024,
        repeat_penalty=1.1,     # recommandé pour Gemma 2
        # stops par défaut gérés par le chat_format "gemma" ; on peut ajouter:
        stop=["<end_of_turn>"]
    )
    answer = out["choices"][0]["message"]["content"].strip()
    print(out)
    # 4) Sources lisibles
    sources = []
    for i, m in enumerate(metas, start=1):
        p1, p2 = m.get("page_start"), m.get("page_end")
        pages = f"p.{p1}" + (f"–{p2}" if p2 and p2!=p1 else "")
        sources.append({"idx": i, "section_path": m.get("section_path",""), "pages": pages})
    return answer, sources


# =========================
# CLI
# =========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build local RAG index from PDF (E5 + DuckDB VSS)")
    parser.add_argument("--pdf", help="Chemin du PDF")
    parser.add_argument("--db", default="rag.duckdb", help="Fichier DuckDB de sortie")
    parser.add_argument("--doc-id", default=None, help="Identifiant logique du document (par défaut: nom de fichier)")
    parser.add_argument("--debug", action="store_true", help="Logs de debug")
    parser.add_argument("--test-query", default=None, help="Requête de test (optionnelle)")
    parser.add_argument("--build-index", default=None, help="Créer un RAG et stocker les index dans DuckDB")
    # … après l’argument --test-query
    parser.add_argument("--ask", default=None, help="Poser une question (Q/R RAG)")
    # parser.add_argument("--backend", choices=["hf","ollama"], default="hf", help="Backend Gemma 2 Instruct")
    parser.add_argument("--gemma-model", default=MODEL, help="Modèle HF (ex: google/gemma-2-9b-it)")
    parser.add_argument("--ollama-model", default=MODEL, help="Modèle Ollama (ex: gemma2:9b-instruct)")
    # ...
    args = parser.parse_args()

    if args.build_index:
        pdf_path = str(args.pdf)
        doc_id = args.doc_id or Path(pdf_path).stem
        n, dim = build_index(pdf_path, args.db, doc_id, debug=args.debug)
        print(f"OK: {n} chunks indexés dans {args.db} (dim={dim})")

    if args.test_query:
        model, _ = load_e5_model()
        con = duckdb.connect(args.db)
        con.execute("LOAD vss;")
        rows = search(con, model, args.test_query, top_k=5)
        print("\n=== Résultats (top-5) ===")
        for rid, did, cidx, text, meta, dist in rows:
            section = json.loads(meta).get("section_path", "")
            print(f"- [{did}#{cidx}] dist={dist:.4f} section={section}")
            print("  ", text[:160].replace("\n"," ⏎ "), "…")
        con.close()
    import gc
    gc.collect()
    # Build index (comme avant) si un PDF est fourni / si tu gardes ce flux
    # Sinon, saute cette partie si l'index est déjà prêt.
    # … après avoir construit ton index une fois pour toutes …
    GEMMA_GGUF = MODEL  # ou 2B si CPU modeste
    reponse, srcs = answer_with_gemma_llamacpp(
        db_path="rag.duckdb",
        question="Qui est Sara ?",
        model_path=GEMMA_GGUF,
        top_k=3,
        n_ctx=4192,
        n_threads=4,   # auto (ou fixe ex. 8/16)
        temperature=0.3,
        max_new_tokens=512
    )
    print("\n=== Réponse ===\n", reponse)
    print("\n=== Sources ===")
    for s in srcs:
        sec = f" — {s['section_path']}" if s["section_path"] else ""
        print(f"[{s['idx']}] {s['pages']}{sec}")


import gc
gc.collect()
GEMMA_GGUF = MODEL  # ou 2B si CPU modeste
reponse, srcs = answer_with_gemma_llamacpp(
    db_path="rag.duckdb",
    question="C'est qui Sara ALBASRY ?",
    model_path=GEMMA_GGUF,
    top_k=10,
    n_ctx=4192,
    n_threads=4,   # auto (ou fixe ex. 8/16)
    temperature=0.5,
    max_new_tokens=512
)
print("\n=== Réponse ===\n", reponse)
print("\n=== Sources ===")

### Action :
# Trouver le bon découpage des chunks avec le bon titre
# Les bon paramètres du SLM en sortie

# pdf_path= "/home/mamar/documents/document à relire 1 page.pdf"
# fitz.open(pdf_path).page_count
# db_path="rag.duckdb"
# doc_id=None
# debug=True
# t0 = time.time()
# pages_md = extract_markdown_pages(pdf_path)
# if debug:
#     print(f"[DEBUG] pages={len(pages_md)}; chars/page≈ {[len(p) for p in pages_md][:8]} ...")
# boiler = detect_boilerplate(pages_md)
# cleaned_pages = []
# for md in pages_md:
#     keep = []
#     for l in md.splitlines():
#         s = l.strip()
#         if not s: continue
#         if s.isdigit(): continue
#         if s[:160] in boiler: continue
#         keep.append(s)
#     cleaned_pages.append("\n".join(keep))
# if debug:
#     print("[DEBUG] boiler(normalisé):", sorted(list(boiler))[:3])
#     print("[DEBUG] first page sample (cleaned):", cleaned_pages[2].splitlines()[:5])

# # fallback si vidage total
# if sum(len(p) for p in cleaned_pages) == 0:
#     if debug: print("[WARN] Nettoyage trop agressif → on garde l'original Markdown.")
#     cleaned_pages = pages_md

# pages_elements = [split_by_structure(md) for md in cleaned_pages]
# chunks = chunk_pages_homogeneous(pages_elements, doc_id)
# if not chunks:
#     if debug: print("[WARN] 0 chunk après structuration → fallback texte brut.")
#     pages_text = extract_plain_text_pages(pdf_path)
#     chunks = naive_chunks_per_page(pages_text, doc_id, TOKEN_BUDGET)

# # Embeddings E5
# model, dim = load_e5_model()
# emb = embed_passages(model, [c["text"] for c in chunks])

# # Stockage + index
# con = init_duckdb(db_path, dim)
# upsert_chunks(con, doc_id, chunks, emb)
# con.close()

# if debug:
#     print(f"[DEBUG] Build complet en {time.time()-t0:.2f}s – {len(chunks)} chunks – dim={dim}")
