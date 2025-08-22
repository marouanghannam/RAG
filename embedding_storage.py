"""
1) Le modèle d’embeddings dépend-il du schéma DuckDB ?
Non, pas au sens “structure des tables” : un schéma bien pensé reste agnostique du modèle.
Les seuls points d’attention sont :
- la dimension du vecteur (dim) : elle varie selon le modèle → il faut la stocker par ligne ;
- le nom du modèle / l’origine → pour tracer et rechercher avec le bon espace vectoriel ;
- l’index vectoriel (HNSW via l’extension vss) : un index opère sur des vecteurs de même dimension. Donc si tu mixes plusieurs modèles, il faut un index par modèle (ou un fallback brute-force).
Dans le design que je t’ai donné, la table chunk_embeddings(chunk_id, model, dim, emb FLOAT[]) rend déjà le stockage multi-modèle possible. On peut aller plus loin et créer une table indexée par modèle pour accélérer vss.

***2) Rendre le modèle paramétrable (lien/ID Hugging Face, chemin local)***
Oui, c’est une bonne idée. On ajoute à DuckDBIndex :
- un argument embedder_spec (ex. "dangvantuan/sentence-camembert-base" ou "/chemin/local"),
- un loader CPU-only pour construire la fonction embedding_fn,
- un stockage par modèle optionnel : table dédiée + index VSS par modèle.
"""
# duck_index.py
from __future__ import annotations
import hashlib, time, os
from pathlib import Path
from typing import List, Dict
from Test.tracer import Tracer
import duckdb, re, json
from pathlib import Path
import duckdb
import numpy as np

# ---------- Helpers ----------
def file_md5(path: Path, bufsize: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def now_ms() -> int:
    return int(time.time() * 1000)

def tokenize_simple(text: str) -> List[str]:
    # léger & robuste (FR/EN) – même logique que ton extract_keywords
    import re, unicodedata
    def strip_accents(s: str) -> str:
        return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    WORD_RE = re.compile(r"[A-Za-zÀ-ÿ0-9][A-Za-zÀ-ÿ0-9\-']+")
    toks = [w.lower() for w in WORD_RE.findall(strip_accents(text))]
    return [t for t in toks if len(t) >= 3]

# ---------- Stockage / Index ----------
# class DuckDBIndex:
#     def __init__(self, db_path: Path | str = "rag.duckdb", try_vss: bool = True):
#         self.db_path = str(db_path)
#         self.con = duckdb.connect(self.db_path)
#         self.vss_enabled = False
#         # Active WAL & threads pour plus de robustesse
#         self.con.execute("PRAGMA wal_checkpoint;")
#         self.con.execute("PRAGMA threads=4;")
#         # Extensions facultatives
#         if try_vss:
#             try:
#                 self.con.execute("INSTALL vss;")
#                 self.con.execute("LOAD vss;")
#                 self.vss_enabled = True
#             except Exception:
#                 self.vss_enabled = False

#         self.init_schema()

#     def close(self):
#         self.con.close()

#     def init_schema(self):
#         self.con.execute("""
#         CREATE TABLE IF NOT EXISTS documents(
#           doc_id        TEXT PRIMARY KEY,
#           path          TEXT NOT NULL,
#           md5           TEXT NOT NULL,
#           created_ms    BIGINT NOT NULL,
#           meta          TEXT
#         );
#         """)
#         self.con.execute("""
#         CREATE TABLE IF NOT EXISTS elements(
#           id            TEXT PRIMARY KEY,
#           doc_id        TEXT NOT NULL,
#           idx           INTEGER NOT NULL,
#           type          TEXT NOT NULL,   -- 'heading' | 'paragraph'
#           level         INTEGER,
#           title         TEXT,
#           text          TEXT,
#           section_path  TEXT,
#           page_start    INTEGER,
#           page_end      INTEGER,
#           FOREIGN KEY(doc_id) REFERENCES documents(doc_id)
#         );
#         """)
#         self.con.execute("CREATE INDEX IF NOT EXISTS elements_doc_idx ON elements(doc_id);")

#         self.con.execute("""
#         CREATE TABLE IF NOT EXISTS chunks(
#           id              TEXT PRIMARY KEY,
#           doc_id          TEXT NOT NULL,
#           chunk_idx       INTEGER NOT NULL,
#           text            TEXT NOT NULL,
#           text_for_embedding TEXT NOT NULL,
#           section_path    TEXT,
#           page_start      INTEGER,
#           page_end        INTEGER,
#           chars           INTEGER,
#           approx_tokens   INTEGER,
#           hash            TEXT,
#           keywords        TEXT,
#           prev_id         TEXT,
#           next_id         TEXT,
#           FOREIGN KEY(doc_id) REFERENCES documents(doc_id)
#         );
#         """)
#         self.con.execute("CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks(doc_id);")
#         self.con.execute("CREATE INDEX IF NOT EXISTS chunks_hash_idx ON chunks(hash);")

#         # Embeddings: stockés en FLOAT[] (DuckDB), avec index VSS si dispo
#         self.con.execute("""
#         CREATE TABLE IF NOT EXISTS chunk_embeddings(
#           chunk_id   TEXT PRIMARY KEY,
#           model      TEXT NOT NULL,
#           dim        INTEGER NOT NULL,
#           emb        FLOAT[] NOT NULL,
#           FOREIGN KEY(chunk_id) REFERENCES chunks(id)
#         );
#         """)

#         # Index inversé (lexical)
#         self.con.execute("""
#         CREATE TABLE IF NOT EXISTS inverted_index(
#           token     TEXT NOT NULL,
#           chunk_id  TEXT NOT NULL,
#           tf        INTEGER NOT NULL,
#           PRIMARY KEY (token, chunk_id)
#         );
#         """)
#         self.con.execute("""
#         CREATE TABLE IF NOT EXISTS token_stats(
#           token     TEXT PRIMARY KEY,
#           df        INTEGER NOT NULL,
#           idf       DOUBLE NOT NULL
#         );
#         """)

#     # --------- Ingestion documentaire ---------
#     def upsert_document(self, pdf_path: Path | str, doc_id: Optional[str], chunks: List[Dict], elements: List[Dict], meta: Optional[dict] = None):
#         """
#         Stratégie robuste: on (re)remplit les tables pour doc_id dans une transaction
#         (DELETE then INSERT) – évite les surprises d'UPSERT multi-table.
#         """
#         pdf_path = Path(pdf_path)
#         if not doc_id:
#             doc_id = pdf_path.stem

#         md5 = file_md5(pdf_path)
#         created = now_ms()
#         meta_json = json.dumps(meta or {}, ensure_ascii=False)

#         with self.con:
#             # purge ancienne version
#             self.con.execute("DELETE FROM chunk_embeddings WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?);", [doc_id])
#             self.con.execute("DELETE FROM inverted_index WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?);", [doc_id])
#             self.con.execute("DELETE FROM elements WHERE doc_id = ?;", [doc_id])
#             self.con.execute("DELETE FROM chunks WHERE doc_id = ?;", [doc_id])
#             self.con.execute("DELETE FROM documents WHERE doc_id = ?;", [doc_id])

#             self.con.execute(
#                 "INSERT INTO documents(doc_id, path, md5, created_ms, meta) VALUES (?, ?, ?, ?, ?);",
#                 [doc_id, str(pdf_path), md5, created, meta_json]
#             )

#             # elements
#             el_rows = []
#             for i, el in enumerate(elements):
#                 el_rows.append((
#                     el.get("id") or f"{doc_id}:el:{i:05d}",
#                     doc_id,
#                     i,
#                     el["type"],
#                     el.get("level"),
#                     el.get("title"),
#                     el.get("text"),
#                     el.get("section_path"),
#                     el.get("page_start"),
#                     el.get("page_end"),
#                 ))
#             self.con.execute("""
#               INSERT INTO elements(id, doc_id, idx, type, level, title, text, section_path, page_start, page_end)
#               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
#             """, el_rows)

#             # chunks
#             ch_rows = []
#             for ch in chunks:
#                 meta = ch.get("meta", {})
#                 ch_rows.append((
#                     ch["id"], doc_id, ch["chunk_idx"],
#                     ch["text"], ch["text_for_embedding"],
#                     meta.get("section_path"),
#                     meta.get("page_start"),
#                     meta.get("page_end"),
#                     meta.get("chars"),
#                     meta.get("approx_tokens"),
#                     meta.get("hash"),
#                     json.dumps(meta.get("keywords", []), ensure_ascii=False),
#                     ch.get("prev_id"),
#                     ch.get("next_id"),
#                 ))
#             self.con.execute("""
#               INSERT INTO chunks(id, doc_id, chunk_idx, text, text_for_embedding, section_path, page_start, page_end,
#                                  chars, approx_tokens, hash, keywords, prev_id, next_id)
#               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
#             """, ch_rows)

#     # --------- Index inversé (lexical) ----------
#     def build_inverted_index(self, doc_id: Optional[str] = None):
#         """
#         Construit (ou reconstruit) l’index inversé + IDF.
#         Si doc_id=None, reconstruit pour tous les documents (plus lent).
#         """
#         with self.con:
#             if doc_id:
#                 self.con.execute("DELETE FROM inverted_index WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?);", [doc_id])
#                 chunks = self.con.execute("SELECT id, text FROM chunks WHERE doc_id = ?;", [doc_id]).fetchall()
#             else:
#                 self.con.execute("DELETE FROM inverted_index;")
#                 chunks = self.con.execute("SELECT id, text FROM chunks;").fetchall()

#             # Remplir inverted_index en Python (robuste) puis bulk insert
#             rows = []
#             for cid, text in chunks:
#                 toks = tokenize_simple(text or "")
#                 if not toks:
#                     continue
#                 # TF par chunk
#                 from collections import Counter
#                 tf = Counter(toks)
#                 for tok, cnt in tf.items():
#                     rows.append((tok, cid, int(cnt)))
#             if rows:
#                 self.con.execute("INSERT INTO inverted_index(token, chunk_id, tf) VALUES (?, ?, ?);", rows)

#             # Calcule df & idf
#             self.con.execute("DELETE FROM token_stats;")
#             # df = nombre de chunks distincts contenant le token
#             self.con.execute("""
#               INSERT INTO token_stats(token, df, idf)
#               SELECT token, COUNT(DISTINCT chunk_id) AS df,
#                      LOG( (SELECT COUNT(*) FROM chunks) / CAST(COUNT(DISTINCT chunk_id) AS DOUBLE) + 1 ) AS idf
#               FROM inverted_index
#               GROUP BY token;
#             """)

#     def search_lexical(self, query: str, topk: int = 20) -> List[Tuple[str, float]]:
#         """
#         Recherche BM25-like simple: score = somme(tf * idf) sur les tokens de la requête.
#         Retourne [(chunk_id, score), ...]
#         """
#         q_tokens = tokenize_simple(query)
#         if not q_tokens:
#             return []
#         # DuckDB ne supporte pas UNNEST(?) en paramètre directement : on construit une table temporaire
#         with self.con:
#             self.con.execute("CREATE TEMP TABLE qtok(token TEXT);")
#             self.con.execute("INSERT INTO qtok SELECT * FROM (VALUES " + ",".join(["(?)"] * len(q_tokens)) + ");", q_tokens)
#             res = self.con.execute("""
#               SELECT ii.chunk_id,
#                      SUM(ii.tf * ts.idf) AS score
#               FROM inverted_index AS ii
#               JOIN token_stats AS ts USING(token)
#               JOIN qtok ON qtok.token = ii.token
#               GROUP BY ii.chunk_id
#               ORDER BY score DESC
#               LIMIT ?;
#             """, [topk]).fetchall()
#             self.con.execute("DROP TABLE qtok;")
#         return res

#     # --------- Embeddings / VSS ----------
#     def upsert_embeddings(
#         self,
#         chunk_ids: List[str],
#         embedding_fn: Callable[[List[str]], np.ndarray],
#         model_name: str = "all-MiniLM-L6-v2",
#         batch_size: int = 128
#     ):
#         """
#         Calcule et insère les embeddings pour les chunks donnés.
#         `embedding_fn` doit prendre une liste de textes et renvoyer un ndarray (n, d).
#         """
#         # récupère text_for_embedding
#         rows = self.con.execute(
#             "SELECT id, text_for_embedding FROM chunks WHERE id IN (" + ",".join(["?"]*len(chunk_ids)) + ");",
#             chunk_ids
#         ).fetchall()
#         ids, texts = zip(*rows) if rows else ([], [])

#         vectors: List[np.ndarray] = []
#         for i in range(0, len(texts), batch_size):
#             batch = list(texts[i:i+batch_size])
#             vec = embedding_fn(batch)  # (b, d)
#             vectors.append(vec.astype("float32"))
#         if not vectors:
#             return
#         embs = np.vstack(vectors)
#         dim = embs.shape[1]

#         # transforme en listes Python (FLOAT[]) pour DuckDB
#         data = [(cid, model_name, dim, emb.tolist()) for cid, emb in zip(ids, embs)]

#         with self.con:
#             # purge remplacements
#             self.con.execute("DELETE FROM chunk_embeddings WHERE chunk_id IN (" + ",".join(["?"]*len(ids)) + ");", list(ids))
#             self.con.execute("INSERT INTO chunk_embeddings(chunk_id, model, dim, emb) VALUES (?, ?, ?, ?);", data)
#             # crée index VSS si dispo (ignore si déjà créé)
#             if self.vss_enabled:
#                 try:
#                     self.con.execute("""
#                       CREATE INDEX IF NOT EXISTS vss_chunks_emb
#                       ON chunk_embeddings USING HNSW (emb)
#                       WITH (metric = 'cosine');
#                     """)
#                 except Exception:
#                     # certaines versions réclament DROP+CREATE, on laisse tel quel
#                     pass

#     def search_embedding(self, query_vec: np.ndarray, topk: int = 20) -> List[Tuple[str, float]]:
#         """
#         Recherche vectorielle :
#         - si VSS dispo: on utilise ORDER BY distance(emb, [v,v,...])
#         - sinon: fallback brute-force cosine en SQL
#         Retourne [(chunk_id, score_cosine_desc)]
#         """
#         q = query_vec.astype("float32").tolist()
#         if self.vss_enabled:
#             # distance cosine descendante -> score = 1 - distance
#             res = self.con.execute("""
#               SELECT chunk_id, 1 - cosine_distance(emb, ?) AS score
#               FROM chunk_embeddings
#               ORDER BY cosine_distance(emb, ?)
#               LIMIT ?;
#             """, [q, q, topk]).fetchall()
#         else:
#             # Fallback: calcul en SQL (dot / (||a||*||b||))
#             res = self.con.execute("""
#               SELECT
#                 chunk_id,
#                 CASE
#                   WHEN list_norm(emb) = 0 OR list_norm(?) = 0 THEN 0
#                   ELSE list_dot(emb, ?) / (list_norm(emb) * list_norm(?))
#                 END AS score
#               FROM chunk_embeddings
#               ORDER BY score DESC
#               LIMIT ?;
#             """, [q, q, q, topk]).fetchall()
#         return res


# duck_index.py
def _sanitize_model_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_").lower()[:48] or "model"

# class DuckDBIndex:
#     def __init__(self, db_path: str | Path = "rag.duckdb", 
#                  try_vss: bool = True,
#                  embedder_spec: str | None = None,
#                  threads: int | None = None,
#                  debug: bool = False, 
#                  debug_json: str | None = None,
#                  tracer: Tracer | None = None):
#         self.db_path = str(db_path)
#         self.tr = tracer or Tracer(enabled=debug)
#         self._debug_json = debug_json

#         # Choix des threads : valeur fournie > CPU dispo > fallback 4
#         n_threads = threads or (os.cpu_count() or 4)

#         with self.tr.step("duckdb.connect", db_path=str(self.db_path)):
#             self.con = duckdb.connect(self.db_path)

#         # PRAGMAs “best effort”
#         def _safe(sql: str):
#             try:
#                 self.con.execute(sql); return True
#             except Exception:
#                 return False


#         with self.tr.step("duckdb.pragmas", threads=n_threads):
#             _safe(f"PRAGMA threads={n_threads};")
#             for stmt in ("PRAGMA force_checkpoint;", "PRAGMA checkpoint;", "PRAGMA wal_checkpoint;"):
#                 if _safe(stmt): break

#         with self.tr.step("duckdb.extensions.vss.try_load"):
#             # try:
#             self.vss_enabled =_safe("LOAD vss;")
#             print(self.vss_enabled)
#             if not self.vss_enabled:
#                 self.vss_enabled = _safe("INSTALL vss;") and _safe("LOAD vss;")


#         with self.tr.step("duckdb.init_schema"):
#             self.init_schema()

#         # Embedder par défaut (optionnel)
#         self._embedder = None
#         self._embedder_name = None
#         self._embedder_dim = None
#         if embedder_spec:
#             self.set_default_embedder(embedder_spec)

#     def init_schema(self):
#         self.con.execute("""
#         CREATE TABLE IF NOT EXISTS documents(
#           doc_id        TEXT PRIMARY KEY,
#           path          TEXT NOT NULL,
#           md5           TEXT NOT NULL,
#           created_ms    BIGINT NOT NULL,
#           meta          TEXT
#         );
#         """)
#         self.con.execute("""
#         CREATE TABLE IF NOT EXISTS elements(
#           id            TEXT PRIMARY KEY,
#           doc_id        TEXT NOT NULL,
#           idx           INTEGER NOT NULL,
#           type          TEXT NOT NULL,   -- 'heading' | 'paragraph'
#           level         INTEGER,
#           title         TEXT,
#           text          TEXT,
#           section_path  TEXT,
#           page_start    INTEGER,
#           page_end      INTEGER,
#           FOREIGN KEY(doc_id) REFERENCES documents(doc_id)
#         );
#         """)
#         self.con.execute("CREATE INDEX IF NOT EXISTS elements_doc_idx ON elements(doc_id);")

#         self.con.execute("""
#         CREATE TABLE IF NOT EXISTS chunks(
#           id              TEXT PRIMARY KEY,
#           doc_id          TEXT NOT NULL,
#           chunk_idx       INTEGER NOT NULL,
#           text            TEXT NOT NULL,
#           text_for_embedding TEXT NOT NULL,
#           section_path    TEXT,
#           page_start      INTEGER,
#           page_end        INTEGER,
#           chars           INTEGER,
#           approx_tokens   INTEGER,
#           hash            TEXT,
#           keywords        TEXT,
#           prev_id         TEXT,
#           next_id         TEXT,
#           FOREIGN KEY(doc_id) REFERENCES documents(doc_id)
#         );
#         """)
#         self.con.execute("CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks(doc_id);")
#         self.con.execute("CREATE INDEX IF NOT EXISTS chunks_hash_idx ON chunks(hash);")

#         # Embeddings: stockés en FLOAT[] (DuckDB), avec index VSS si dispo
#         self.con.execute("""
#         CREATE TABLE IF NOT EXISTS chunk_embeddings(
#           chunk_id   TEXT PRIMARY KEY,
#           model      TEXT NOT NULL,
#           dim        INTEGER NOT NULL,
#           emb        FLOAT[] NOT NULL,
#           FOREIGN KEY(chunk_id) REFERENCES chunks(id)
#         );
#         """)

#         # Index inversé (lexical)
#         self.con.execute("""
#         CREATE TABLE IF NOT EXISTS inverted_index(
#           token     TEXT NOT NULL,
#           chunk_id  TEXT NOT NULL,
#           tf        INTEGER NOT NULL,
#           PRIMARY KEY (token, chunk_id)
#         );
#         """)
#         self.con.execute("""
#         CREATE TABLE IF NOT EXISTS token_stats(
#           token     TEXT PRIMARY KEY,
#           df        INTEGER NOT NULL,
#           idf       DOUBLE NOT NULL
#         );
#         """)


#     def close(self):
#         if self._debug_json:
#             self.tr.dump_json(self._debug_json)
#         self.con.close()

#     # --- init_schema identique à ta version, inutile de la recopier ici ---
#     # ajoute éventuellement self.tr.log("...") à l’intérieur si tu veux plus de détails.

#     def set_default_embedder(self, spec: str):
#         from sentence_transformers import SentenceTransformer
#         with self.tr.step("embedder.load", spec=spec):
#             model = SentenceTransformer(spec, device="cpu")
#             self._embedder = lambda texts: model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True)
#             self._embedder_name = spec
#             self._embedder_dim = int(self._embedder(["__probe__"]).shape[1])

#     # def upsert_document(self, pdf_path: Path | str, doc_id: str | None,
#     #                     chunks: list[dict], elements: list[dict], meta: dict | None = None):
#     #     """
#     #     Transaction: purge doc puis (re)insert — tracée étape par étape.
#     #     """
#     #     from pathlib import Path
#     #     from hashlib import md5
#     #     import time

#     #     pdf_path = Path(pdf_path)
#     #     doc_id = doc_id or pdf_path.stem
#     #     with open(pdf_path, "rb") as f:
#     #         file_md5 = md5(f.read()).hexdigest()

#     #     meta_json = json.dumps(meta or {}, ensure_ascii=False)
#     #     created_ms = int(time.time() * 1000)

#     #     with self.tr.step("duckdb.upsert_document", doc_id=doc_id, pdf=str(pdf_path)):
#     #         with self.con:
#     #             # purge
#     #             self.con.execute("DELETE FROM chunk_embeddings WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?);", [doc_id])
#     #             self.con.execute("DELETE FROM inverted_index WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?);", [doc_id])
#     #             self.con.execute("DELETE FROM elements WHERE doc_id = ?;", [doc_id])
#     #             self.con.execute("DELETE FROM chunks WHERE doc_id = ?;", [doc_id])
#     #             self.con.execute("DELETE FROM documents WHERE doc_id = ?;", [doc_id])

#     #             # doc
#     #             self.con.execute(
#     #                 "INSERT INTO documents(doc_id, path, md5, created_ms, meta) VALUES (?, ?, ?, ?, ?);",
#     #                 [doc_id, str(pdf_path), file_md5, created_ms, meta_json]
#     #             )

#     #             # elements
#     #             if elements:
#     #                 rows = []
#     #                 for i, el in enumerate(elements):
#     #                     rows.append((
#     #                         el.get("id") or f"{doc_id}:el:{i:05d}",
#     #                         doc_id, i, el["type"],
#     #                         el.get("level"), el.get("title"), el.get("text"),
#     #                         el.get("section_path"), el.get("page_start"), el.get("page_end")
#     #                     ))

#     #                 self.con.execute("""
#     #                   INSERT INTO elements(id, doc_id, idx, type, level, title, text, section_path, page_start, page_end)
#     #                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
#     #                 """, rows)

#     #             # chunks
#     #             if chunks:
#     #                 rows = []
#     #                 for ch in chunks:
#     #                     m = ch.get("meta", {})
#     #                     rows.append((
#     #                         ch["id"], doc_id, ch["chunk_idx"], ch["text"], ch["text_for_embedding"],
#     #                         m.get("section_path"), m.get("page_start"), m.get("page_end"),
#     #                         m.get("chars"), m.get("approx_tokens"), m.get("hash"),
#     #                         json.dumps(m.get("keywords", []), ensure_ascii=False),
#     #                         ch.get("prev_id"), ch.get("next_id"),
#     #                     ))
#     #                 self.con.execute("""
#     #                   INSERT INTO chunks(id, doc_id, chunk_idx, text, text_for_embedding, section_path, page_start, page_end,
#     #                                      chars, approx_tokens, hash, keywords, prev_id, next_id)
#     #                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
#     #                 """, rows)

#     def upsert_document(self, pdf_path: Path | str, doc_id: str | None,
#                         chunks: list[dict], elements: list[dict], meta: dict | None = None):
#         """
#         Transaction: purge doc puis (re)insert — tracée étape par étape.
#         """
#         from pathlib import Path
#         from hashlib import md5
#         import time, json as _json

#         pdf_path = Path(pdf_path)
#         doc_id = doc_id or pdf_path.stem
#         with open(pdf_path, "rb") as f:
#             file_md5 = md5(f.read()).hexdigest()

#         meta_json = _json.dumps(meta or {}, ensure_ascii=False)
#         created_ms = int(time.time() * 1000)

#         with self.tr.step("duckdb.upsert_document", doc_id=doc_id, pdf=str(pdf_path)):
#             with self.con:
#                 # purge
#                 self.con.execute("DELETE FROM chunk_embeddings WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?);", [doc_id])
#                 self.con.execute("DELETE FROM inverted_index   WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?);", [doc_id])
#                 self.con.execute("DELETE FROM elements WHERE doc_id = ?;", [doc_id])
#                 self.con.execute("DELETE FROM chunks   WHERE doc_id = ?;", [doc_id])
#                 self.con.execute("DELETE FROM documents WHERE doc_id = ?;", [doc_id])

#                 # document
#                 self.con.execute(
#                     "INSERT INTO documents(doc_id, path, md5, created_ms, meta) VALUES (?, ?, ?, ?, ?);",
#                     [doc_id, str(pdf_path), file_md5, created_ms, meta_json]
#                 )

#                 # ---------- elements (10 colonnes) ----------
#                 if elements:
#                     el_rows = []
#                     for i, el in enumerate(elements):
#                         el_id         = el.get("id") or f"{doc_id}:el:{i:05d}"
#                         el_type       = el.get("type")
#                         el_level      = el.get("level")
#                         el_title      = el.get("title")
#                         el_text       = el.get("text")
#                         el_sec        = el.get("section_path")
#                         el_pstart     = el.get("page_start")
#                         el_pend       = el.get("page_end")
#                         el_rows.append((
#                             el_id, doc_id, i, el_type, el_level, el_title,
#                             el_text, el_sec, el_pstart, el_pend
#                         ))

#                     # garde-fou : 10 valeurs / tuple
#                     assert all(len(r) == 10 for r in el_rows), \
#                         f"Row elements malformed: lengths={[len(r) for r in el_rows[:5]]}"
#                     self.con.executemany("""
#                     INSERT INTO elements(
#                         id, doc_id, idx, type, level, title, text, section_path, page_start, page_end
#                     )
#                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
#                     """, el_rows)

#                 # ---------- chunks (14 colonnes) ----------
#                 if chunks:
#                     ch_rows = []
#                     for ch in chunks:
#                         m = ch.get("meta") or {}
#                         ch_id        = ch["id"]
#                         ch_idx       = ch["chunk_idx"]
#                         ch_text      = ch.get("text", "")
#                         ch_text_emb  = ch.get("text_for_embedding", ch_text)
#                         ch_sec       = m.get("section_path")
#                         ch_pstart    = m.get("page_start")
#                         ch_pend      = m.get("page_end")
#                         ch_chars     = m.get("chars")
#                         ch_tokens    = m.get("approx_tokens")
#                         ch_hash      = m.get("hash")
#                         ch_keywords  = _json.dumps(m.get("keywords", []), ensure_ascii=False)
#                         ch_prev      = ch.get("prev_id")
#                         ch_next      = ch.get("next_id")

#                         ch_rows.append((
#                             ch_id, doc_id, ch_idx, ch_text, ch_text_emb,
#                             ch_sec, ch_pstart, ch_pend,
#                             ch_chars, ch_tokens, ch_hash, ch_keywords,
#                             ch_prev, ch_next
#                         ))

#                     assert all(len(r) == 14 for r in ch_rows), \
#                         f"Row chunks malformed: lengths={[len(r) for r in ch_rows[:3]]}"
#                     self.con.executemany("""
#                     INSERT INTO chunks(
#                         id, doc_id, chunk_idx, text, text_for_embedding,
#                         section_path, page_start, page_end,
#                         chars, approx_tokens, hash, keywords, prev_id, next_id
#                     )
#                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
#                     """, ch_rows)

#     def build_inverted_index(self, doc_id: str | None = None):
#         with self.tr.step("duckdb.build_inverted_index", doc_id=doc_id or "*"):
#             if doc_id:
#                 self.con.execute("DELETE FROM inverted_index WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?);", [doc_id])
#                 chunks = self.con.execute("SELECT id, text FROM chunks WHERE doc_id = ?;", [doc_id]).fetchall()
#             else:
#                 self.con.execute("DELETE FROM inverted_index;")
#                 chunks = self.con.execute("SELECT id, text FROM chunks;").fetchall()

#             # tokenisation en Python (robuste)
#             rows = []
#             from collections import Counter
#             import unicodedata, re
#             WORD_RE = re.compile(r"[A-Za-zÀ-ÿ0-9][A-Za-zÀ-ÿ0-9\-']+")
#             def strip_acc(x): return "".join(c for c in unicodedata.normalize("NFD", x) if unicodedata.category(c) != "Mn")
#             for cid, text in chunks:
#                 toks = [w.lower() for w in WORD_RE.findall(strip_acc(text or ""))]
#                 toks = [t for t in toks if len(t) >= 3]
#                 if not toks: continue
#                 tf = Counter(toks)
#                 for tok, cnt in tf.items():
#                     rows.append((tok, cid, int(cnt)))
#             if rows:
#                 self.con.execute("INSERT INTO inverted_index(token, chunk_id, tf) VALUES (?, ?, ?);", rows)

#             # df/idf
#             self.con.execute("DELETE FROM token_stats;")
#             self.con.execute("""
#               INSERT INTO token_stats(token, df, idf)
#               SELECT token, COUNT(DISTINCT chunk_id) AS df,
#                      LOG( (SELECT COUNT(*) FROM chunks) / CAST(COUNT(DISTINCT chunk_id) AS DOUBLE) + 1 ) AS idf
#               FROM inverted_index
#               GROUP BY token;
#             """)

#     def _ensure_model_table(self, model_name: str):
#         if not self.vss_enabled: return
#         safe = _sanitize_model_name(model_name)
#         tbl = f"chunk_embeddings_{safe}"
#         idx = f"vss_{safe}"
#         with self.tr.step("duckdb.ensure_model_table", model=model_name):
#             self.con.execute(f"CREATE TABLE IF NOT EXISTS {tbl} AS SELECT * FROM chunk_embeddings WHERE model = ?;", [model_name])
#             self.con.execute(f"DELETE FROM {tbl};")
#             self.con.execute(f"INSERT INTO {tbl} SELECT * FROM chunk_embeddings WHERE model = ?;", [model_name])
#             try:
#                 self.con.execute(f"""
#                   CREATE INDEX IF NOT EXISTS {idx}
#                   ON {tbl} USING HNSW (emb) WITH (metric = 'cosine');
#                 """)
#             except Exception:
#                 pass

#     def upsert_embeddings(self, chunk_ids: list[str], embedding_fn=None,
#                           model_name: str | None = None, batch_size: int = 128):
#         if embedding_fn is None:
#             if self._embedder is None:
#                 raise ValueError("Passe 'embedding_fn' ou initialise set_default_embedder(embedder_spec).")
#             embedding_fn = self._embedder
#             model_name = model_name or self._embedder_name

#         with self.tr.step("duckdb.upsert_embeddings", n_chunks=len(chunk_ids), model=model_name):
#             rows = self.con.execute(
#                 "SELECT id, text_for_embedding FROM chunks WHERE id IN (" + ",".join(["?"]*len(chunk_ids)) + ");",
#                 chunk_ids
#             ).fetchall()
#             if not rows: return
#             ids, texts = zip(*rows)

#             vecs = []
#             for i in range(0, len(texts), batch_size):
#                 vecs.append(embedding_fn(list(texts[i:i+batch_size])).astype("float32"))
#             embs = np.vstack(vecs)
#             dim = int(embs.shape[1])

#             self.con.execute("DELETE FROM chunk_embeddings WHERE chunk_id IN (" + ",".join(["?"]*len(ids)) + ");", list(ids))
#             data = [(cid, model_name, dim, emb.tolist()) for cid, emb in zip(ids, embs)]
#             self.con.execute("INSERT INTO chunk_embeddings(chunk_id, model, dim, emb) VALUES (?, ?, ?, ?);", data)

#             self._ensure_model_table(model_name)

#     def search_embedding(self, query_vec: np.ndarray, model_name: str, topk: int = 20) -> List[Tuple[str, float]]:
#         q = query_vec.astype("float32").tolist()
#         if self.vss_enabled:
#             safe = _sanitize_model_name(model_name)
#             tbl = f"chunk_embeddings_{safe}"
#             # does the per-model table exist?
#             exists = self.con.execute(
#                 "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?;", [tbl]
#             ).fetchone()[0] > 0
#             if exists:
#                 # cosine_distance -> lower is better; we return score = 1 - distance
#                 return self.con.execute(f"""
#                     SELECT chunk_id, 1 - cosine_distance(emb, ?) AS score
#                     FROM {tbl}
#                     ORDER BY cosine_distance(emb, ?)
#                     LIMIT ?;""", [q, q, topk]).fetchall()

#         # fallback: brute-force cosine over the global table filtered by model
#         return self.con.execute("""
#           SELECT chunk_id,
#                  CASE
#                    WHEN list_norm(emb)=0 OR list_norm(?)=0 THEN 0
#                    ELSE list_dot(emb, ?) / (list_norm(emb) * list_norm(?))
#                  END AS score
#           FROM chunk_embeddings
#           WHERE model = ?
#           ORDER BY score DESC
#           LIMIT ?;""", [q, q, q, model_name, topk]).fetchall()

# duckdb_index.py


# # If you use the Tracer from earlier:
# try:
#     from tracer import Tracer
# except Exception:
#     class Tracer:
#         def __init__(self, enabled=False, stream=None): self.enabled=enabled
#         def step(self, *a, **k): 
#             from contextlib import contextmanager
#             @contextmanager
#             def _cm(): yield
#             return _cm()
#         def log(self, *a, **k): pass
#         def dump_json(self, *a, **k): pass

def _sanitize_model_name(name: str) -> str:
    return (re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_") or "model").lower()[:48]

class DuckDBIndex:
    _VSS_READY = False  # process-wide cache (avoid re-install attempts)

    def __init__(self,
                 db_path: str | Path = "rag.duckdb",
                 try_vss: bool = True,
                 embedder_spec: str | None = None,
                 threads: int | None = None,
                 debug: bool = False,
                 debug_json: str | None = None,
                 tracer: Tracer | None = None):
        self.db_path = str(db_path)
        self.tr = tracer or Tracer(enabled=debug)
        self._debug_json = debug_json

        n_threads = threads or (os.cpu_count() or 4)

        with self.tr.step("duckdb.connect", db_path=self.db_path):
            self.con = duckdb.connect(self.db_path)

        # PRAGMAs (tolerant to version differences)
        def _safe(sql: str) -> bool:
            try:
                self.con.execute(sql); return True
            except Exception:
                return False

        with self.tr.step("duckdb.pragmas", threads=n_threads):
            _safe(f"PRAGMA threads={n_threads};")
            for stmt in ("PRAGMA force_checkpoint;", "PRAGMA checkpoint;", "PRAGMA wal_checkpoint;"):
                if _safe(stmt): break

        # vss: load if available (install once if requested and not present)
        if try_vss:
            with self.tr.step("duckdb.extensions.vss.ensure"):
                self.vss_enabled = self._ensure_vss_once()
        else:
            self.vss_enabled = False

        with self.tr.step("duckdb.init_schema"):
            self.init_schema()

        # optional default embedder
        self._embedder = None
        self._embedder_name = None
        self._embedder_dim = None
        if embedder_spec:
            self.set_default_embedder(embedder_spec)

    # ---------- lifecycle ----------
    def close(self):
        if self._debug_json:
            self.tr.dump_json(self._debug_json)
        self.con.close()

    # ---------- schema ----------
    def init_schema(self):
        self.con.execute("""
        CREATE TABLE IF NOT EXISTS documents(
          doc_id        TEXT PRIMARY KEY,
          path          TEXT NOT NULL,
          md5           TEXT NOT NULL,
          created_ms    BIGINT NOT NULL,
          meta          TEXT
        );""")
        self.con.execute("""
        CREATE TABLE IF NOT EXISTS elements(
          id            TEXT PRIMARY KEY,
          doc_id        TEXT NOT NULL,
          idx           INTEGER NOT NULL,
          type          TEXT NOT NULL,   -- 'heading' | 'paragraph'
          level         INTEGER,
          title         TEXT,
          text          TEXT,
          section_path  TEXT,
          page_start    INTEGER,
          page_end      INTEGER,
          FOREIGN KEY(doc_id) REFERENCES documents(doc_id)
        );""")
        self.con.execute("CREATE INDEX IF NOT EXISTS elements_doc_idx ON elements(doc_id);")

        self.con.execute("""
        CREATE TABLE IF NOT EXISTS chunks(
          id               TEXT PRIMARY KEY,
          doc_id           TEXT NOT NULL,
          chunk_idx        INTEGER NOT NULL,
          text             TEXT NOT NULL,
          text_for_embedding TEXT NOT NULL,
          section_path     TEXT,
          page_start       INTEGER,
          page_end         INTEGER,
          chars            INTEGER,
          approx_tokens    INTEGER,
          hash             TEXT,
          keywords         TEXT,
          prev_id          TEXT,
          next_id          TEXT,
          FOREIGN KEY(doc_id) REFERENCES documents(doc_id)
        );""")
        self.con.execute("CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks(doc_id);")
        self.con.execute("CREATE INDEX IF NOT EXISTS chunks_hash_idx ON chunks(hash);")

        self.con.execute("""
        CREATE TABLE IF NOT EXISTS chunk_embeddings(
          chunk_id   TEXT PRIMARY KEY,
          model      TEXT NOT NULL,
          dim        INTEGER NOT NULL,
          emb        FLOAT[] NOT NULL,
          FOREIGN KEY(chunk_id) REFERENCES chunks(id)
        );""")

        self.con.execute("""
        CREATE TABLE IF NOT EXISTS inverted_index(
          token     TEXT NOT NULL,
          chunk_id  TEXT NOT NULL,
          tf        INTEGER NOT NULL,
          PRIMARY KEY (token, chunk_id)
        );""")
        self.con.execute("""
        CREATE TABLE IF NOT EXISTS token_stats(
          token     TEXT PRIMARY KEY,
          df        INTEGER NOT NULL,
          idf       DOUBLE NOT NULL
        );""")

        # Helpful secondary indexes for lexical retrieval
        self.con.execute("CREATE INDEX IF NOT EXISTS inverted_idx_token ON inverted_index(token);")
        self.con.execute("CREATE INDEX IF NOT EXISTS inverted_idx_chunk ON inverted_index(chunk_id);")
        self.con.execute("CREATE INDEX IF NOT EXISTS token_stats_idx ON token_stats(token);")

    # ---------- vss handling ----------
    def _ensure_vss_once(self) -> bool:
        if DuckDBIndex._VSS_READY:
            try:
                self.con.execute("LOAD vss;")
                return True
            except Exception:
                return False

        def _installed_loaded() -> tuple[bool,bool]:
            try:
                row = self.con.execute(
                    "SELECT installed, loaded FROM duckdb_extensions() WHERE name = 'vss';"
                ).fetchone()
                return (bool(row[0]), bool(row[1])) if row else (False, False)
            except Exception:
                return (False, False)

        installed, loaded = _installed_loaded()
        if loaded:
            DuckDBIndex._VSS_READY = True
            return True

        if installed:
            try:
                self.con.execute("LOAD vss;")
                DuckDBIndex._VSS_READY = True
                return True
            except Exception:
                pass

        # last resort: install then load (only once per machine/version)
        try:
            self.con.execute("INSTALL vss;")
            self.con.execute("LOAD vss;")
            DuckDBIndex._VSS_READY = True
            return True
        except Exception as e:
            self.tr.log(f"[vss] not available, using SQL fallback: {e}")
            return False

    def _ensure_model_table(self, model_name: str):
        if not self.vss_enabled:
            return
        safe = _sanitize_model_name(model_name)
        tbl = f"chunk_embeddings_{safe}"
        idx = f"vss_{safe}"
        # materialize a per-model table (refresh it)
        self.con.execute(f"CREATE TABLE IF NOT EXISTS {tbl} AS SELECT * FROM chunk_embeddings WHERE model = ?;", [model_name])
        self.con.execute(f"DELETE FROM {tbl};")
        self.con.execute(f"INSERT INTO {tbl} SELECT * FROM chunk_embeddings WHERE model = ?;", [model_name])
        try:
            self.con.execute(f"""
              CREATE INDEX IF NOT EXISTS {idx}
              ON {tbl} USING HNSW (emb) WITH (metric = 'cosine');
            """)
        except Exception:
            pass

    # ---------- embedder ----------
    def set_default_embedder(self, spec: str):
        from sentence_transformers import SentenceTransformer
        with self.tr.step("embedder.load", spec=spec):
            model = SentenceTransformer(spec, device="cpu")
            self._embedder = lambda texts: model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True)
            self._embedder_name = spec
            self._embedder_dim = int(self._embedder(["__probe__"]).shape[1])

    # ---------- ingestion ----------
    def upsert_document(self, pdf_path: Path | str, doc_id: Optional[str],
                        chunks: List[dict], elements: List[dict], meta: Optional[dict] = None):
        from hashlib import md5
        import time

        pdf_path = Path(pdf_path)
        doc_id = doc_id or pdf_path.stem
        with open(pdf_path, "rb") as f:
            file_md5 = md5(f.read()).hexdigest()
        meta_json = json.dumps(meta or {}, ensure_ascii=False)
        created_ms = int(time.time() * 1000)

        with self.tr.step("duckdb.upsert_document", doc_id=doc_id, pdf=str(pdf_path)):
            with self.con:
                # purge
                self.con.execute("DELETE FROM chunk_embeddings WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?);", [doc_id])
                self.con.execute("DELETE FROM inverted_index   WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?);", [doc_id])
                self.con.execute("DELETE FROM elements WHERE doc_id = ?;", [doc_id])
                self.con.execute("DELETE FROM chunks   WHERE doc_id = ?;", [doc_id])
                self.con.execute("DELETE FROM documents WHERE doc_id = ?;", [doc_id])

                # document
                self.con.execute(
                    "INSERT INTO documents(doc_id, path, md5, created_ms, meta) VALUES (?, ?, ?, ?, ?);",
                    [doc_id, str(pdf_path), file_md5, created_ms, meta_json]
                )

                # elements (10 cols)
                if elements:
                    el_rows = []
                    for i, el in enumerate(elements):
                        el_rows.append((
                            el.get("id") or f"{doc_id}:el:{i:05d}",
                            doc_id, i,
                            el.get("type"),
                            el.get("level"),
                            el.get("title"),
                            el.get("text"),
                            el.get("section_path"),
                            el.get("page_start"),
                            el.get("page_end"),
                        ))
                    assert all(len(r)==10 for r in el_rows), "elements row arity mismatch"
                    self.con.executemany("""
                      INSERT INTO elements(id, doc_id, idx, type, level, title, text, section_path, page_start, page_end)
                      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """, el_rows)

                # chunks (14 cols)
                if chunks:
                    ch_rows = []
                    for ch in chunks:
                        m = ch.get("meta") or {}
                        ch_rows.append((
                            ch["id"], doc_id, ch["chunk_idx"],
                            ch.get("text", ""),
                            ch.get("text_for_embedding", ch.get("text","")),
                            m.get("section_path"),
                            m.get("page_start"),
                            m.get("page_end"),
                            m.get("chars"),
                            m.get("approx_tokens"),
                            m.get("hash"),
                            json.dumps(m.get("keywords", []), ensure_ascii=False),
                            ch.get("prev_id"),
                            ch.get("next_id"),
                        ))
                    assert all(len(r)==14 for r in ch_rows), "chunks row arity mismatch"
                    self.con.executemany("""
                      INSERT INTO chunks(
                        id, doc_id, chunk_idx, text, text_for_embedding,
                        section_path, page_start, page_end,
                        chars, approx_tokens, hash, keywords, prev_id, next_id
                      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """, ch_rows)

    # ---------- lexical index ----------
    def build_inverted_index(self, doc_id: Optional[str] = None):
        with self.tr.step("duckdb.build_inverted_index", doc_id=(doc_id or "*")):
            if doc_id:
                self.con.execute("DELETE FROM inverted_index WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?);", [doc_id])
                rows = self.con.execute("SELECT id, text FROM chunks WHERE doc_id = ?;", [doc_id]).fetchall()
            else:
                self.con.execute("DELETE FROM inverted_index;")
                rows = self.con.execute("SELECT id, text FROM chunks;").fetchall()

            # tokenization in Python (robust, language-agnostic)
            import unicodedata
            WORD_RE = re.compile(r"[A-Za-zÀ-ÿ0-9][A-Za-zÀ-ÿ0-9\-']+")
            def strip_acc(s: str) -> str:
                return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c)!="Mn")

            inv_rows = []
            from collections import Counter
            for cid, text in rows:
                toks = [w.lower() for w in WORD_RE.findall(strip_acc(text or ""))]
                toks = [t for t in toks if len(t) >= 3]
                if not toks: continue
                tf = Counter(toks)
                for tok, cnt in tf.items():
                    inv_rows.append((tok, cid, int(cnt)))

            if inv_rows:
                self.con.executemany("INSERT INTO inverted_index(token, chunk_id, tf) VALUES (?, ?, ?);", inv_rows)

            self.con.execute("DELETE FROM token_stats;")
            self.con.execute("""
              INSERT INTO token_stats(token, df, idf)
              SELECT token, COUNT(DISTINCT chunk_id) AS df,
                     LOG( (SELECT COUNT(*) FROM chunks) / CAST(COUNT(DISTINCT chunk_id) AS DOUBLE) + 1 ) AS idf
              FROM inverted_index
              GROUP BY token;
            """)

    def search_lexical(self, query: str, topk: int = 20) -> List[Tuple[str, float]]:
        # simple tf-idf sum over query tokens
        import unicodedata
        WORD_RE = re.compile(r"[A-Za-zÀ-ÿ0-9][A-Za-zÀ-ÿ0-9\-']+")
        def strip_acc(s: str) -> str:
            return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c)!="Mn")
        q_tokens = [w.lower() for w in WORD_RE.findall(strip_acc(query or ""))]
        q_tokens = [t for t in q_tokens if len(t) >= 3]
        if not q_tokens:
            return []

        # temp table for query tokens
        self.con.execute("CREATE TEMP TABLE qtok(token TEXT);")
        self.con.executemany("INSERT INTO qtok VALUES (?);", [(t,) for t in q_tokens])
        res = self.con.execute("""
          SELECT ii.chunk_id, SUM(ii.tf * ts.idf) AS score
          FROM inverted_index AS ii
          JOIN token_stats AS ts USING(token)
          JOIN qtok ON qtok.token = ii.token
          GROUP BY ii.chunk_id
          ORDER BY score DESC
          LIMIT ?;""", [topk]).fetchall()
        self.con.execute("DROP TABLE qtok;")
        return res

    # ---------- embeddings / vss ----------
    def upsert_embeddings(self,
                          chunk_ids: List[str],
                          embedding_fn: Callable[[List[str]], np.ndarray] | None = None,
                          model_name: Optional[str] = None,
                          batch_size: int = 128):
        if embedding_fn is None:
            if self._embedder is None:
                raise ValueError("Provide 'embedding_fn' or call set_default_embedder(embedder_spec).")
            embedding_fn = self._embedder
            model_name = model_name or self._embedder_name

        with self.tr.step("duckdb.upsert_embeddings", n_chunks=len(chunk_ids), model=model_name):
            placeholders = ",".join(["?"] * len(chunk_ids))
            rows = self.con.execute(
                f"SELECT id, text_for_embedding FROM chunks WHERE id IN ({placeholders});",
                chunk_ids
            ).fetchall()
            if not rows:
                return

            ids, texts = zip(*rows)
            vecs = []
            for i in range(0, len(texts), batch_size):
                vecs.append(embedding_fn(list(texts[i:i+batch_size])).astype("float32"))
            embs = np.vstack(vecs)
            dim = int(embs.shape[1])

            # replace rows for these chunk_ids
            self.con.execute(
                f"DELETE FROM chunk_embeddings WHERE chunk_id IN ({placeholders});",
                list(ids)
            )
            data = [(cid, model_name, dim, emb.tolist()) for cid, emb in zip(ids, embs)]
            self.con.executemany(
                "INSERT INTO chunk_embeddings(chunk_id, model, dim, emb) VALUES (?, ?, ?, ?);",
                data
            )

            # build/refresh per-model HNSW if vss enabled
            self._ensure_model_table(model_name)

    def search_embedding(self, query_vec: np.ndarray, model_name: str, topk: int = 20) -> List[Tuple[str, float]]:
        q = query_vec.astype("float32").tolist()
        if self.vss_enabled:
            safe = _sanitize_model_name(model_name)
            tbl = f"chunk_embeddings_{safe}"
            # does the per-model table exist?
            exists = self.con.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?;", [tbl]
            ).fetchone()[0] > 0
            if exists:
                # cosine_distance -> lower is better; we return score = 1 - distance
                return self.con.execute(f"""
                    SELECT chunk_id, 1 - cosine_distance(emb, ?) AS score
                    FROM {tbl}
                    ORDER BY cosine_distance(emb, ?)
                    LIMIT ?;""", [q, q, topk]).fetchall()

        # fallback: brute-force cosine over the global table filtered by model
        return self.con.execute("""
          SELECT chunk_id,
                 CASE
                   WHEN list_norm(emb)=0 OR list_norm(?)=0 THEN 0
                   ELSE list_dot(emb, ?) / (list_norm(emb) * list_norm(?))
                 END AS score
          FROM chunk_embeddings
          WHERE model = ?
          ORDER BY score DESC
          LIMIT ?;""", [q, q, q, model_name, topk]).fetchall()



# =========================
# Test 
# =========================
# 3) (optionnel) un embedder – ici sentence-transformers
def make_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name)
        return lambda texts: model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    except Exception:
        # fallback neutre, pour tester le pipeline sans modèle
        return lambda texts: np.zeros((len(texts), 384), dtype="float32")


# =========================
# Test 
# =========================

# # from duck_index import DuckDBIndex
# from sentence_transformers import SentenceTransformer
# import numpy as np

# # 1) Index + embedder par défaut (HF repo ID FR)
# idx = DuckDBIndex("rag.duckdb", try_vss=True,
#                   embedder_spec="BAAI/bge-m3", tracer=True)  # CPU-only

# # 2) Après ingestion des chunks…
# chunk_ids = [c["id"] for c in chunks]  # depuis ton pipeline
# idx.upsert_embeddings(chunk_ids)       # utilise l'embedder par défaut + crée table/index pour ce modèle

# # 3) Recherche
# model = SentenceTransformer("BAAI/bge-m3", device="cpu")
# qv = model.encode(["plafond d'aide rénovation"], normalize_embeddings=True)[0]
# hits = idx.search_embedding(qv, model_name="dangvantuan/sentence-camembert-base", topk=10)



# import glob
# MODEL_SLM_DIR = "/bigdata/UC_agent_augment%C3%A9_GPD/connaissance"
# pdf_path = sorted(glob.glob(os.path.join(MODEL_SLM_DIR, "*.pdf")))[0]
# chunks, elements = pdf_to_vector_chunks(
#     pdf_path,
#     max_chars=1000,
#     overlap=200,
#     table_aware_br=not True
# )
# ingest_pdf(pdf_path: str, db_path: str = "rag.duckdb", embed: bool = True)

# # 1) Lexical
# hits_lex = store.search_lexical("barème MPR résidence principale", topk=10)
# # -> [(chunk_id, score), ...]

# # 2) Sémantique (vectorielle)
# # (ex: query embedding via le même modèle que l’index)
# from sentence_transformers import SentenceTransformer
# model = SentenceTransformer("BAAI/bge-m3")
# qv = model.encode(["plafond d'aide rénovation"], normalize_embeddings=True)[0]
# hits_vec = store.search_embedding(qv, topk=10)

# # 3) Récupérer le texte des meilleurs chunks
# chunk_ids = [cid for cid, _ in hits_vec[:5]]
# rows = store.con.execute("SELECT id, section_path, text FROM chunks WHERE id IN (" + ",".join(["?"]*len(chunk_ids)) + ");", chunk_ids).fetchall()
# for r in rows:
#     print(r)

# store.close()



# from sentence_transformers import SentenceTransformer

# # Option 1 : BGE-M3 (multilingue)
# model = SentenceTransformer("BAAI/bge-m3")
# # Ou Option 2 : E5 (multilingue)
# # model = SentenceTransformer("intfloat/multilingual-e5-base")

# queries = ["Quelles aides pour la rénovation énergétique ?"]
# docs = ["MaPrimeRénov’ finance l’isolation et le chauffage...", "Guide fiscal 2024...", "Tutoriel menuiserie..."]

# q_emb = model.encode(queries, normalize_embeddings=True)
# d_emb = model.encode(docs, normalize_embeddings=True)

# # cosine similarities
# import numpy as np
# sims = np.dot(q_emb, d_emb.T)[0]
# best = docs[int(np.argmax(sims))]
# print(best)
