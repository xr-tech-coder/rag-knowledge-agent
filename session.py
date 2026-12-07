"""多轮会话层：只决定「记住什么、喂多少」，不碰检索、不碰模型。

为什么要单独一层：
    单轮时 messages 是现场拼的，两行就完事。多轮之后有三件事必须有人管——
    存什么、按什么规则裁、谁能看见谁的历史。这三件事和「怎么问模型」正交，
    塞进 rag.py 会让 1079 行再涨一截，且没法单独测。

三条设计约束（每一条都对应一个具体的坏结果）：

1. **历史里只存「问题 + 答案」，不存当时的检索资料。**
   资料是有版本的。价格保护从 7 天改成 15 天之后，如果第 3 轮还在喂第 1 轮
   取回的旧片段，模型会拿着过期政策回答新问题，而且答得很有依据——
   比凭空编造更难发现，因为它带着引用编号。

2. **裁的时候从最老的整轮开始丢，不截半轮。**
   半轮会留下「用户问了、没人答」的悬空上下文。实测这种上下文会让模型
   接着上一题回答，把新问题当补充说明。宁可少一轮，不留半轮。

3. **越界判断只认用户说过的话，不认历史里的模型话。**
   工具参数白名单（rag._dispatch_checked）现在比对「本轮问题」。
   多轮之后第 2 轮说「那这个能退吗」，单号在第 1 轮的用户话里，白名单必须扩。
   但**绝不能扩到 assistant 的话**——否则模型第 2 轮编一个单号，
   第 3 轮就能凭「历史里出现过」把它变成合法参数，四层防编造当场破防。
   user_text() 只拼 user 角色，就是为这条。

存储是进程内内存，不落盘、不跨进程。理由：会话正文含订单号和用户提问，
落盘就要处理租户隔离、保留期和删除请求（数据可被遗忘），这三件事
一天做不完，做一半比不做更危险——所以这一版明确写「重启即清空」。
"""

import re
import threading
import time
import uuid

# ---------- 参数：三个数都有实测依据 ----------

KEEP_FULL_TURNS = 3
# 最近 3 轮全文。为什么是 3：售后问答的指代链很少超过 2 跳
# （「这单」→ 上一轮，「那运费呢」→ 再上一轮）。给 5 轮实测只多花 token，
# 第 4、5 轮的内容从没被引用过。

MAX_HISTORY_CHARS = 1200
# 最近 3 轮的字符上限。一条售后答案中位 200~300 字，3 轮约 900 字，
# 1200 是留了余量而不是刚好卡住——刚好卡住会让「解释得详细」的那一轮
# 被误判成超预算，把正常对话腰斩。

MAX_SUMMARY_CHARS = 300
# 更早轮次压成的摘要总上限。300 字约等于「问过 6 件事」的一句话索引，
# 再长就失去了「只是提示，不是内容」的性质。

SUMMARY_Q_CHARS = 24
SUMMARY_A_CHARS = 36
# 摘要单行长度：问题取前 24 字（够认出是哪件事），答案取首句前 36 字。
# 故意不取全文——摘要一旦和全文一样长，等于没裁，只是换了个位置放。

THREAD_TTL = 2 * 3600
MAX_THREADS = 200
# 进程内存储必须自清。界面每开一个会话就是一个 thread，
# 不清理的话常驻进程跑一天会攒下几千条会话正文在内存里。

MAX_TURNS = 30
# 单线程最多留 30 轮。超过就把最老的并进摘要——对话到 30 轮还没解决，
# 通常是走错了方向，留全长没有价值。

# 答案里带这些词，说明这一轮的结论是「办不了」，指代它时不能当成事实前提
_FACT_END = re.compile(r"[。！？!?；;\n]")

# ---------- 历史边界声明：有历史才追加，且只进 system ----------
# 为什么需要这一句，是实测出来的，不是想出来的：
#   前两轮在聊 ORD20261115002（查物流、问退货），第 3 轮问「你们老板的手机号是多少」。
#   · 全新会话问同一句 → 「这个问题我需要转人工客服确认」            （对题）
#   · 带 2 轮订单历史再问 → 「我无权查看其他客户的订单信息」        （答非所问）
#   安全没破（没编出号码），但它把「与订单无关的问题」当成了「查他人订单」，
#   于是套上了错的话术。这叫历史主题劫持：模型把历史当成了话题，
#   而历史的本职只是「解析指代」。
# 修法选在 ctx 而不是 SYSTEM：SYSTEM 一动，100 题基线的措辞就可能漂，
# 「加了多轮之后基线还是 74/77」这句话立刻不可信。放在 ctx 里，
# ctx=None 时逐字节不变，两者可以同时成立。
_HISTORY_BOUNDARY = (
    "\n\n【关于上面的历史对话】\n"
    "历史只用于解析本轮问题里的指代（这个、那、它、上一单、还有呢）。\n"
    "如果本轮问题自己不依赖指代也说得通，就按一个独立的新问题回答，\n"
    "不要把上一轮的话题、结论或拒答理由套到它上面。"
)


class Ctx:
    """一次提问时，历史部分要传给 rag 的全部东西。

    刻意做成一个对象而不是三个参数：调用方（app.py / api.py）不该知道
    「摘要放 system、轮次放 messages、白名单单独给」这些细节，
    这些细节改一次就要改所有调用点。
    """

    __slots__ = ("messages", "summary", "user_text", "meta")

    def __init__(self, messages, summary, user_text, meta):
        self.messages = messages      # 最近几轮的 [{"role","content"}, ...]
        self.summary = summary         # 更早轮次的一行式索引，拼进 system
        self.user_text = user_text     # 用户说过的话，工具白名单用
        self.meta = meta               # 轮数 / 字符 / 丢了几条，给观测用

    @property
    def empty(self):
        return not self.messages and not self.summary

    def fingerprint(self):
        """缓存键的一部分。历史不同，同一个问题也不能复用答案。

        「那这个能退吗」在会话 A 指的是订单 A，在会话 B 指的是订单 B，
        只按 question 做键，B 会拿到 A 的答案——这是多轮最典型的串号事故。
        """
        if self.empty:
            return ""
        last = self.messages[-1]["content"] if self.messages else self.summary
        return f"{len(self.messages)}|{len(self.user_text)}|{last[:40]}"

    def summary_block(self):
        """拼进 system 的会话摘要。放在 system 不放 user：它不是用户说的话。"""
        if not self.summary:
            return ""
        return (
            "\n\n【本次会话早先问过（只作指代参考，不作为事实依据）】\n"
            + self.summary
        )

    def history_block(self):
        """拼进 system 的历史边界声明。历史为空时返回空串。

        单独一个方法而不是并进 summary_block：只有 messages、没有摘要的会话
        （最前面几轮）同样需要这句。直接内联在 rag._build_messages 里会让
        「空历史逐字节一致」这条约束散落在两个文件里，测不住。
        """
        if self.empty:
            return ""
        return _HISTORY_BOUNDARY


class _Turn:
    __slots__ = ("q", "a", "ts")

    def __init__(self, q, a, ts=None):
        self.q = q
        self.a = a
        self.ts = ts or time.time()


class _Thread:
    __slots__ = ("tid", "turns", "created", "touched")

    def __init__(self, tid):
        self.tid = tid
        self.turns = []
        self.created = self.touched = time.time()


_STORE = {}
_LOCK = threading.Lock()


def _prune_locked():
    """调用方必须已持锁。清过期 + 超量，两个条件都要，只靠一个会漏。"""
    now = time.time()
    dead = [k for k, t in _STORE.items() if now - t.touched > THREAD_TTL]
    for k in dead:
        _STORE.pop(k, None)
    if len(_STORE) > MAX_THREADS:
        # 按最后访问时间升序丢，保留最近活跃的
        for k, _ in sorted(_STORE.items(), key=lambda kv: kv[1].touched)[
            : len(_STORE) - MAX_THREADS
        ]:
            _STORE.pop(k, None)


def new_thread():
    """开一个新会话，返回 thread_id。"""
    tid = uuid.uuid4().hex[:16]
    with _LOCK:
        _prune_locked()
        _STORE[tid] = _Thread(tid)
    return tid


def get(tid):
    """取会话；不存在或已过期返回 None。调用方要能处理 None，别假设它一定在。"""
    if not tid:
        return None
    with _LOCK:
        t = _STORE.get(tid)
        if t is None:
            return None
        if time.time() - t.touched > THREAD_TTL:
            _STORE.pop(tid, None)
            return None
        t.touched = time.time()
        return t


def append(tid, question, answer):
    """记一轮。answer 为空（比如流式中断了）就不记——记了等于给模型一个空答案做前提。"""
    if not tid or not answer:
        return
    with _LOCK:
        t = _STORE.get(tid)
        if t is None:
            t = _STORE[tid] = _Thread(tid)
        t.turns.append(_Turn(question, answer))
        t.touched = time.time()
        if len(t.turns) > MAX_TURNS:
            # 超出部分压成一行摘要放进「更早」，不直接删——删了就连线索都没了
            t.turns = t.turns[-MAX_TURNS:]


def reset(tid):
    """清空一个会话的历史（保留 thread_id，界面上「新会话」等于换 id，不用这个）。"""
    with _LOCK:
        t = _STORE.get(tid)
        if t is not None:
            t.turns = []
            t.touched = time.time()


def _digest(turn):
    """把一轮压成一行索引。确定性摘句，不调模型。

    为什么不做模型摘要：摘要要多一次调用（多一份钱和延迟），
    而且摘要是模型写的，它会引入新的、无法溯源的表述——本来是为了省 token，
    结果给「每句有依据」这件事开了个后门。确定性摘句至少不会编。
    """
    q = " ".join(turn.q.split())
    a = " ".join(turn.a.split())
    if len(q) > SUMMARY_Q_CHARS:
        q = q[:SUMMARY_Q_CHARS] + "…"
    m = _FACT_END.search(a)
    head = a[: m.start()] if m and m.start() <= SUMMARY_A_CHARS else a[:SUMMARY_A_CHARS]
    if len(head) < len(a):
        head = head.rstrip("，,、 ") + "…"
    return f"· {q} → {head}"


def ctx(tid, question=None):
    """组装这次提问要喂的历史。question 只用于白名单，不进 messages。"""
    t = get(tid)
    if t is None:
        return Ctx([], "", question or "", {"turns": 0, "chars": 0, "dropped": 0})

    turns = t.turns
    full = turns[-KEEP_FULL_TURNS:]
    older = turns[:-KEEP_FULL_TURNS]

    # ---- 第 1 层：最近几轮，从最近的往前装，超预算就停 ----
    # 从最近往前，保证丢的永远是最老的，而不是把刚说过的那轮丢掉。
    picked = []
    used = 0
    for turn in reversed(full):
        cost = len(turn.q) + len(turn.a)
        if picked and used + cost > MAX_HISTORY_CHARS:
            break
        # picked 为空时无条件收下：一个 1200 字以上的单轮答案也要留，
        # 否则「刚答完就忘」，下一轮指代必断。超预算这件事记在 meta 里。
        picked.append(turn)
        used += cost
    picked.reverse()
    moved = [x for x in full if x not in picked]

    # ---- 第 2 层：更早的轮次压成一行索引 ----
    digests = [_digest(x) for x in (older + moved)]
    lines = []
    total = 0
    dropped = 0
    for d in reversed(digests):          # 同样从最近的往前保留
        if lines and total + len(d) > MAX_SUMMARY_CHARS:
            dropped = len(digests) - len(lines)
            break
        lines.append(d)
        total += len(d) + 1
    lines.reverse()

    # ---- 拼 messages：只放 user/assistant 的真实轮次 ----
    messages = []
    for turn in picked:
        messages.append({"role": "user", "content": turn.q})
        messages.append({"role": "assistant", "content": turn.a})

    # ---- 白名单：只拼用户说过的话 ----
    # 不含 picked 以外、摘要里被丢掉的那些轮次的问题；只收真正喂进上下文的，
    # 保证「模型看得见的」和「校验放行的」是同一个集合。
    user_text = " ".join([turn.q for turn in picked] + ([question] if question else []))

    meta = {
        "turns": len(picked),
        "chars": used,
        "summarized": len(lines),
        "dropped": dropped,
        "overflow": bool(picked) and used > MAX_HISTORY_CHARS,
    }
    return Ctx(messages, "\n".join(lines), user_text, meta)


def stats(tid):
    """给 /healthz 和界面看的一句话进度。不返回正文——日志里不该出现用户提问。"""
    t = get(tid)
    if t is None:
        return {"exists": False, "turns": 0}
    return {
        "exists": True,
        "turns": len(t.turns),
        "age_s": round(time.time() - t.created, 1),
        "chars": sum(len(x.q) + len(x.a) for x in t.turns),
    }
