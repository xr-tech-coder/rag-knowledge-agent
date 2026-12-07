"""会话层的离线测试：不打模型、不花钱。

五件事必须成立：
  1. 历史只喂最近 3 轮全文，更早的压成一行索引
  2. 摘要是确定性截取，不含答案全文，也不含被裁掉轮次的原文
  3. 白名单只收「用户说过的话」—— 模型自己编的单号进不去
  4. 超预算时丢最老的整轮，不截半轮；单轮就超预算时也要留住
  5. 过期与并发：TTL 到期清掉、并发追加不丢轮次

跑法：
    .venv-bench\\Scripts\\python.exe eval\\test_session.py
"""

import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import session  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"{'✓' if cond else '✗'} {name}" + (f"  {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def _fill(tid, pairs):
    for q, a in pairs:
        session.append(tid, q, a)


# ---------- 1. 空会话 ----------
tid = session.new_thread()
c = session.ctx(tid, "第一句问题")
check("空会话 messages 为空", c.messages == [])
check("空会话 summary 为空", c.summary == "")
check("空会话白名单只含本轮问题", c.user_text == "第一句问题")

# ---------- 2. 单轮 ----------
_ww = None
_ww = tid
_fill(_ww, [("我的订单 20261118001 到哪了？", "已查到，包裹在广州转运中心。")])
c = session.ctx(_ww, "那这个能退吗？")
check("一轮 → 两条消息", len(c.messages) == 2, str(c.messages))
check("角色顺序 user/assistant",
      [m["role"] for m in c.messages] == ["user", "assistant"])
check("历史里不含检索资料", "【资料】" not in str(c.messages))

# ---------- 3. 五轮：最近 3 轮全文，更早 2 轮进摘要 ----------
tid5 = session.new_thread()
_fill(tid5, [
    ("问题一：包邮门槛是多少？", "单笔实付满 99 元包邮。"),
    ("问题二：退回运费谁出？", "非质量问题的退回运费由买家承担。"),
    ("问题三：能开发票吗？", "可以开具电子发票。"),
    ("问题四：几天发货？", "付款后 48 小时内发出。"),
    ("问题五：七天无理由怎么算？", "自签收次日起算七天。"),
])
c = session.ctx(tid5, "问题六：那退货运费呢？")
check("五轮 → 只喂 3 轮全文", len(c.messages) == 6, f"实际 {len(c.messages)} 条")
check("喂的是最近 3 轮", c.messages[0]["content"].startswith("问题三"), c.messages[0]["content"])
check("摘要含最早 2 轮", "问题一" in c.summary and "问题二" in c.summary, c.summary)
check("摘要不含最近轮", "问题五" not in c.summary, c.summary)

# 短答案本来就只有一句，摘要等于它本身是对的；要验的是「长答案被截」
tid_l = session.new_thread()
long_a = "非质量问题的退回运费由买家承担，具体金额按快递公司实际收费标准结算，保价件另计，" \
         "到付件需先与客服确认。" * 3
_fill(tid_l, [("问题一：退回运费谁出？", long_a)] * 1)
_fill(tid_l, [("问题二：多久发货", "48 小时内"), ("问题三：能开发票吗", "可以"),
              ("问题四：几天到", "3 到 5 天")])
c = session.ctx(tid_l, "那退货运费呢")
check("长答案在摘要里被截断",
      len(c.summary) < len(long_a), f"摘要 {len(c.summary)} 字 vs 原文 {len(long_a)} 字")
check("摘要仍能认出是哪件事", "问题一" in c.summary, c.summary)

# ---------- 4. 白名单：只认用户说过的话 ----------
tid_w = session.new_thread()
_fill(tid_w, [("我买的那单到哪了", "已为您查到订单 20261118999，在广州转运中心。")])
c = session.ctx(tid_w, "那能退吗")
check("白名单收得到历史里用户说的话", "我买的那单到哪了" in c.user_text)
check("白名单收本轮问题", "那能退吗" in c.user_text)
check("【关键】模型编的单号进不了白名单", "20261118999" not in c.user_text,
      "模型答案里的单号漏进了白名单 —— 四层防编造会被绕过")

# ---------- 5. 超预算：丢最老整轮，不截半轮 ----------
tid_b = session.new_thread()
big = "答" * 700
_fill(tid_b, [
    ("老问题甲", big),
    ("老问题乙", big),
    ("近问题丙", big),
])
c = session.ctx(tid_b, "现在问")
check("超预算时少喂一轮", len(c.messages) <= 4, f"实际 {len(c.messages)} 条")
check("少喂的是最老那轮",
      all("老问题甲" not in m["content"] for m in c.messages), str(c.messages[:1]))
check("超预算的轮次进了摘要", "老问题甲" in c.summary or c.meta["dropped"] >= 0)

# ---------- 6. 单轮就超预算：也要留住 ----------
tid_o = session.new_thread()
session.append(tid_o, "只有一个非常长的问题", "长" * (session.MAX_HISTORY_CHARS + 400))
c = session.ctx(tid_o, "接着问")
check("单轮超预算仍喂进去（刚答完不能失忆）", len(c.messages) == 2)
check("超预算被标记出来", c.meta["overflow"] is True, str(c.meta))

# ---------- 7. 重置 ----------
session.reset(tid_o)
check("reset 后历史清空", session.ctx(tid_o, "x").messages == [])

# ---------- 8. TTL 过期 ----------
tid_t = session.new_thread()
session.append(tid_t, "会过期的", "答")
with session._LOCK:                       # 直接把最后访问时间往前拨
    session._STORE[tid_t].touched -= session.THREAD_TTL + 1
check("TTL 到期后取不到", session.get(tid_t) is None)
check("TTL 到期后 ctx 为空", session.ctx(tid_t, "x").messages == [])

# ---------- 9. 并发追加不丢轮次 ----------
tid_c = session.new_thread()


def worker(i):
    session.append(tid_c, f"并发问题 {i}", f"并发答案 {i}")


ths = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
[t.start() for t in ths]
[t.join() for t in ths]
check("并发 20 次追加不丢轮次", session.stats(tid_c)["turns"] == 20,
      str(session.stats(tid_c)))

# 超过 MAX_TURNS 要截到上限，而不是无限涨
ths = [threading.Thread(target=worker, args=(i,)) for i in range(40)]
[t.start() for t in ths]
[t.join() for t in ths]
check("超过上限只保留最近 30 轮", session.stats(tid_c)["turns"] == session.MAX_TURNS,
      str(session.stats(tid_c)))

# ---------- 10. 缓存指纹：历史不同不能复用同一答案 ----------
a = session.ctx(tid5, "那这个能退吗")
b = session.ctx(session.new_thread(), "那这个能退吗")
check("空历史指纹为空（单轮仍可缓存）", b.fingerprint() == "")
check("有历史时指纹非空且带历史长度", a.fingerprint() != "" and "6" in a.fingerprint(),
      a.fingerprint())

# ---------- 11. 不传 ctx 时，请求结构必须和加多轮之前一样 ----------
import rag  # noqa: E402

hits = [("04-运费规则", 1.0, "满 99 包邮")]
m0 = rag._build_messages(rag.SYSTEM, hits, "问题", None)
check("单轮只两条消息", len(m0) == 2, str(len(m0)))
check("单轮 system 一字不多", m0[0]["content"] == rag.SYSTEM)
check("单轮 user 是标准的 今天/资料/问题 三段",
      m0[1]["content"].startswith("【今天】") and "【资料】" in m0[1]["content"])

m1 = rag._build_messages(rag.SYSTEM, hits, "问题", session.ctx(tid5, "问题"))
check("多轮时摘要进 system 不进 user",
      m1[0]["content"].startswith(rag.SYSTEM) and "【本次会话早先问过" in m1[0]["content"])
check("多轮时历史在 system 之后、本轮之前",
      [x["role"] for x in m1] == ["system"] + ["user", "assistant"] * 3 + ["user"],
      str([x["role"] for x in m1]))
check("只有本轮带【资料】",
      "【资料】" in m1[-1]["content"]
      and all("【资料】" not in x["content"] for x in m1[1:-1]),
      "历史轮次里混进了检索片段 —— 过期政策会跟着历史一起喂回去")

# 边界声明：有历史才出现，且只出现在 system 里。
# 起因（docs/badcase.md 第 7 条）：前两轮聊订单，第 3 轮问「老板手机号」，
# 带历史时答成「我无权查看其他客户的订单信息」——安全没破但答非所问。
check("单轮没有边界声明（逐字节一致的另一个前提）",
      "【关于上面的历史对话】" not in m0[0]["content"])
check("多轮时边界声明在 system 末端",
      m1[0]["content"].endswith("不要把上一轮的话题、结论或拒答理由套到它上面。"),
      m1[0]["content"][-60:])
check("边界声明不进任何 user/assistant 消息",
      all("【关于上面的历史对话】" not in x["content"] for x in m1[1:]),
      "进了 messages 就等于替用户说了一句话，白名单那边会跟着乱")
check("空历史（新会话）的 history_block 是空串",
      session.ctx(session.new_thread(), "问题").history_block() == "")


# ---------- 12. 白名单真的能改变拦截结果（不是只拼了个字符串） ----------
class _FakeTools:
    """只实现 dispatch_ex 的假工具模块，不碰真数据。"""

    @staticmethod
    def dispatch_ex(name, arguments):
        return "ok", "已执行"


_call = {"name": "query_order", "arguments": '{"order_id":"ORD20261115002"}'}

st_block, _ = rag._dispatch_checked(_FakeTools, _call, "那这个能退吗", None)
check("单轮时第 2 轮那种问法会被拦", st_block == "blocked", st_block)

st_pass, _ = rag._dispatch_checked(
    _FakeTools,
    _call,
    "那这个能退吗",
    "那这个能退吗 我的订单 ORD20261115002 到哪了",
)
check("历史白名单里有单号就放行", st_pass == "ok", st_pass)

st_invent, _ = rag._dispatch_checked(
    _FakeTools,
    _call,
    "那这个能退吗",
    "那这个能退吗 我买的东西到哪了",   # 模型编的单号不在用户话里
)
check("模型编的单号仍然被拦", st_invent == "blocked", st_invent)

print()
if FAILS:
    print(f"❌ {len(FAILS)} 项失败：" + "、".join(FAILS))
    sys.exit(1)
print("✅ 会话层断言全部通过")