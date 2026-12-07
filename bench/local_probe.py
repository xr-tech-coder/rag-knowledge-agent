"""本地 Ollama 三项实测：装得下吗、多快、跟线上差多少。

只测三件事，因为面试只问这三件：
  1. 显存够不够     -> `ollama ps` 的 SIZE / PROCESSOR（100% GPU 才是真跑在卡上）
  2. 多快           -> 首 token 延迟 + 生成 tok/s（都取服务端自报的计数，不靠秒表估）
  3. 本地 vs 线上   -> 同一道题两边各答一次，摆在一起看

用法：
    python bench/local_probe.py                # 只测速度和显存
    python bench/local_probe.py --compare       # 额外跑一次线上对照（要花几厘钱）

为什么不用 `ollama run` 掐秒表：那测的是"打字机显示完"的时间，含终端渲染。
这里读 /api/chat 的 eval_count / eval_duration，是模型自己报的 token 数与耗时。
"""

import argparse
import json
import os
import subprocess
import sys
import time

import requests

OLLAMA = os.getenv("OLLAMA_BASE", "http://localhost:11434")
MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

# 定长输出，否则 tok/s 没法比：同一句 prompt、同一个 max token
PROMPT = "用一句话解释什么是检索增强生成。"
NUM_PREDICT = 64


def api(path, **kw):
    return requests.post(f"{OLLAMA}{path}", timeout=600, **kw)


def version():
    try:
        r = requests.get(f"{OLLAMA}/api/version", timeout=5)
        return r.json().get("version", "?")
    except Exception as e:
        return f"连不上（{type(e).__name__}）"


def loaded():
    """`ollama ps` 才说得出「是不是真在 GPU 上」。/api/chat 不告诉你。"""
    try:
        out = subprocess.run(
            ["ollama", "ps"], capture_output=True, text=True, timeout=20
        ).stdout
    except Exception:
        return None
    lines = [l for l in out.strip().splitlines() if l.strip()]
    if len(lines) < 2:
        return None
    # 表头固定四列，末两列可能带空格（处理器 48%/52% CPU/GPU）
    return lines[1]


def speed():
    """流式请求，量首 token 与生成速度。"""
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": True,
        "think": False,          # qwen3 那类思考模型别在这里开，会算进输出
        "options": {"num_predict": NUM_PREDICT, "temperature": 0},
    }
    t0 = time.perf_counter()
    ttft = None
    text, last = [], {}
    with api("/api/chat", json=body, stream=True) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            piece = (chunk.get("message") or {}).get("content") or ""
            if piece and ttft is None:
                ttft = time.perf_counter() - t0
            text.append(piece)
            if chunk.get("done"):
                last = chunk

    n_out = last.get("eval_count") or 0
    dur = (last.get("eval_duration") or 0) / 1e9
    n_in = last.get("prompt_eval_count") or 0
    pdur = (last.get("prompt_eval_duration") or 0) / 1e9
    load = (last.get("load_duration") or 0) / 1e9
    return {
        "answer": "".join(text).strip(),
        "ttft": ttft,
        "tok_s": (n_out / dur) if dur else None,
        "prefill_tok_s": (n_in / pdur) if pdur else None,
        "n_in": n_in,
        "n_out": n_out,
        "load_s": load,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true", help="额外跑一次线上模型对照")
    a = ap.parse_args()

    v = version()
    print(f"Ollama  {v}   模型 {MODEL}")
    if v.startswith("连不上"):
        print("  先启动服务：ollama serve")
        return 1

    # 第一次调用含模型加载，单独跑一次预热，不把 load_duration 混进速度里
    print("预热（首次加载模型，可能几秒到几十秒）…")
    warm = speed()
    print(f"  加载耗时 {warm['load_s']:.1f}s")

    s = speed()
    print()
    print("── 1. 速度 ─────────────────────────────")
    print(f"  首 token      {s['ttft']:.2f}s")
    print(f"  生成          {s['tok_s']:.1f} tok/s" if s['tok_s'] else "  生成          ?")
    print(f"  预填充        {s['prefill_tok_s']:.0f} tok/s（{s['n_in']} token）"
          if s['prefill_tok_s'] else "  预填充        ?")
    print(f"  输出          {s['n_out']} token")

    ps = loaded()
    print()
    print("── 2. 显存 ─────────────────────────────")
    print(f"  ollama ps: {ps}" if ps else "  ollama ps 读不到（PATH 里没有 ollama？）")
    print("  要看的是最后一列：100% GPU 才算真跑在显卡上；")
    print("  出现 CPU/GPU 混合 = 显存装不下，已溢出到内存。")

    print()
    print("── 3. 答的是什么 ───────────────────────")
    print("  " + s["answer"][:200].replace("\n", " "))

    if a.compare:
        print()
        print("── 4. 线上对照 ─────────────────────────")
        sys.path.insert(0, os.getcwd())
        import rag
        rag.ensure_index()
        rag.NO_CACHE = True
        info = rag.ask(PROMPT, show_retrieval=False)
        ans = (info.get("answer") or "").strip()
        print(f"  线上 {rag.MODEL}  {info.get('latency', 0):.2f}s  ￥{info.get('cost', 0):.4f}")
        print("  " + ans[:400].replace("\n", " "))
        print()
        print("  同一道题，本地只答一句、线上带 RAG 资料 —— 不是同一个比法。")
        print("  要比就比「本地能过的题线上会不会挂」，不是比谁答得好。")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
