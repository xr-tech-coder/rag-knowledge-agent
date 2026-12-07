"""手写检索 vs LangChain + Chroma：对照实验。

只比检索层，不比生成层——生成层的代码两边完全一样，多比一次只是多烧一次 API 钱。

四套管线：
  A  手写 BM25                （retrieval.search）
  B  手写向量                 （hybrid.search_vec，余弦暴力算）
  C  手写混合 RRF             （hybrid.search_hybrid，BM25 + 向量，只看排名）
  D  LangChain + Chroma       （向量检索，同一个 embedding，同一个 top_k）

片段、题目、embedding、top_k 全部一致，唯一变量是「谁在管索引」。
所以这张表能回答一个问题：**手写和框架，效果差多少、依赖重多少、快慢差多少。**

跑法：
    .venv-bench/Scripts/python.exe bench/framework_compare.py
"""

import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

import hybrid as H
import retrieval as R

PERSIST = os.path.join(ROOT, "bench", ".chroma")


class SameEmbedding(Embeddings):
    """复用主项目的 embedding，保证两边向量逐位相同。

    刻意不用 Chroma 自带的 ONNX MiniLM：换一套向量之后，比出来的是
    「哪个 embedding 好」，而不是「哪个检索管线好」。两个变量不能一起动。
    """

    def embed_documents(self, texts):
        return [v.tolist() for v in H.embed(list(texts), quiet=True)]

    def embed_query(self, text):
        return H.embed([text], quiet=True)[0].tolist()


def build_chroma(chunks):
    """建索引。片段数对得上就复用，对不上就重建——避免每次跑都重烧 embedding。"""
    db = Chroma(
        collection_name="bench_chunks",
        embedding_function=SameEmbedding(),
        persist_directory=PERSIST,
        collection_metadata={"hnsw:space": "cosine"},
        client_settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )

    existing = 0
    try:
        existing = db._collection.count()
    except Exception:
        existing = 0

    if existing != len(chunks):
        db.reset_collection()
        db.add_texts(
            texts=[t for _, t in chunks],
            metadatas=[{"source": s} for s, _ in chunks],
            ids=[f"c{i}" for i in range(len(chunks))],
        )
    return db, existing == len(chunks)


def search_chroma(db, top_k=None):
    """把 Chroma 包成 evaluate() 认的签名：(bm25, chunks, q, vecs, qv) -> [(来源, 分数, 文本)]。

    Chroma 返回的是余弦距离（越小越近），这里转成相似度（越大越近），
    好让四套管线的分数方向一致，库外题的分数才能横向比。
    """
    k = top_k or R.TOP_K

    def _search(bm25, chunks, q, vecs, qv):
        rows = db.similarity_search_with_score(q, k=k)
        return [(d.metadata["source"], 1.0 - float(score), d.page_content) for d, score in rows]

    return _search


def main():
    chunks = R.load_chunks()
    bm25 = R.build_index(chunks)
    cases = json.load(open(R.GOLDEN, encoding="utf-8"))
    print(f"知识库 {len(set(s for s, _ in chunks))} 份文档 / {len(chunks)} 片段 | "
          f"题目 {len(cases)} | top_k {R.TOP_K}")

    t = time.time()
    db, reused = build_chroma(chunks)
    t_chroma = time.time() - t
    print(f"Chroma 索引{'复用' if reused else '重建'}完成，{t_chroma:.1f}s")

    t = time.time()
    vecs = H.embed([t_ for _, t_ in chunks])
    qvecs = H.embed([c["question"] for c in cases])
    t_embed = time.time() - t
    print(f"主项目 embedding 就绪，{t_embed:.1f}s（命中缓存时接近 0）\n")

    pipelines = [
        ("A 手写 BM25", lambda b, c, q, v, qv: R.search(b, c, q)),
        ("B 手写向量", H.search_vec),
        ("C 手写混合 RRF", H.search_hybrid),
        ("D LangChain Chroma", search_chroma(db)),
    ]

    rows = []
    for name, fn in pipelines:
        t = time.time()
        r = H.evaluate(fn, cases, chunks, bm25, vecs, qvecs)
        per_q = (time.time() - t) / max(r["n_in"], 1) * 1000
        rows.append((name, r, per_q))
        print(f"[{name}] 库内 {r['ok_in']}/{r['n_in']} | top1 {r['top1']}/{r['n_in']} | "
              f"平均取回 {r['vol']} 字 | 单题 {per_q:.0f}ms")
        if r["fails"]:
            print(f"    失败题：{r['fails']}")
        if r["top1_miss"]:
            print(f"    靠后位兜住：{r['top1_miss']}")
        print()

    print("=" * 72)
    print("| 管线 | 库内通过 | top1 | 平均取回字数 | 单题耗时 |")
    print("|---|---|---|---|---|")
    for name, r, per_q in rows:
        print(f"| {name} | {r['ok_in']}/{r['n_in']} | {r['top1']}/{r['n_in']} | "
              f"{r['vol']} | {per_q:.1f}ms |")
    print("=" * 72)
    print("注：单题耗时不含 embedding 调用（四套用的是同一批向量），只算检索本身。")


if __name__ == "__main__":
    main()
