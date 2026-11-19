# -*- coding: utf-8 -*-
"""
03LCEL.py —— LangChain LCEL 表达式语言入门讲解
==============================================================================
这个文件把 LangChain 里最常用的 6 种 Runnable（可组合运行单元）串了一遍。
每一行后面都跟了详细注释，刚入门 Python 的同学可以当"带注释的语法书"看。

【本文件涉及的核心概念】
1. Runnable            —— 一个"能跑起来"的单元，接口统一：invoke / batch / stream
2. RunnableLambda      —— 把普通 Python 函数（含 lambda）包装成 Runnable
3. RunnableParallel    —— 并行跑多个分支，各分支输出拼成一个字典
4. RunnablePassthrough —— 透传器，本身什么都不做，把输入原样交给下一环节
5. 管道符 |            —— 被重载成"串联"：前一个 Runnable 的输出 = 后一个的输入
6. assign / pick       —— 在链中途合并字典 / 挑选字典里的某些 key

【运行环境】
项目自带虚拟环境里执行：
    D:\\workspace\\PythonProject\\.venv\\Scripts\\python.exe D:\\workspace\\PythonProject\\直播1\\03LCEL.py

【本文件的最终输出】
    {'key1': 2, 'new_key': 12}
==============================================================================
"""

# ① 导入三个最常用的 Runnable 类（都以 from 模块 import 名字 的形式引入）
#    RunnableLambda      : 把任意 Python 函数包装成 Runnable，
#                           包装后就多了 invoke/batch/stream 方法，还能用 | 串进链里
#    RunnableParallel    : 并行执行多个 Runnable，把各分支的输出合并成一个字典
#    RunnablePassthrough : 透传器，本身什么都不做，把输入原样交给下一环节
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

# ② 导入 Run 类型，它属于 LangChain 的"追踪器（tracer）"体系。
#    用途是记录链上每一步的输入 / 输出 / 耗时，方便调试。
#    本文件目前还没实际用到，先把位置留在这儿（导入不报错，只是没用而已）。
from langchain_core.tracers import Run


# ③ 定义一个普通的 Python 函数：接收一个整数 x，返回 x + 10。
#    注意缩进：函数体（return 那行）必须比 def 缩进 4 个空格，这是 Python 的硬性语法。
def test1(x: int):
    # x: int 是"类型提示"(type hint)，告诉 IDE 和读者"x 预期是个整数"。
    # 它只是给人看的提示，不写代码照样能跑，写错了 Python 运行时也不会报错。
    return x + 10  # 把 x 加 10 再返回


# ④ 用 RunnableLambda 把上面那个普通函数 test1 包装成一个 Runnable。
#    这一步是关键转折：包装之前它只是个"函数"，包装之后它成了"链上的一节"。
r1 = RunnableLambda(test1)


# ==================================================================
# 1、单次调用 invoke
# ==================================================================
# invoke 的用法最简单：把一个输入丢进去，拿回一个输出。
# res = r1.invoke(4)   # 取消注释运行：r1 内部就是 test1，所以 4 + 10 = 14
# print(res)           # 取消注释打印：14

# ==================================================================
# 2、批量调用 batch
# ==================================================================
# batch 一次性喂进一个列表，LangChain 在内部批量处理，返回一个同长度的结果列表。
res = r1.batch([4, 5])  # [4, 5] 依次进 test1 -> 得到 [14, 15]（顺序和输入一一对应）
# print(res)            # 取消注释打印：[14, 15]

# ==================================================================
# 3、流式调用 stream
# ==================================================================
# 流式用于大模型"一个字一个字往外蹦"的场景：不等全部生成完，边生成边返回。
def test2(prompt: str):
    # prompt: str 同样是类型提示，表示这里期望传进来一个字符串
    for item in prompt.split(' '):  # 按空格切句：'This is a dog.' -> ['This', 'is', 'a', 'dog.']
        yield item  # yield = 生成器。每次只吐一个词，调用方随取随用，不会一次性全算完


# ⑤ 生成器函数同样能被 RunnableLambda 包装，包装后照样支持 stream
r1 = RunnableLambda(test2)
# stream 返回的是一个"惰性迭代器"，不会立刻计算；下面 for 循环取值时才一个个产出
res = r1.stream('This is a dog.')

# for item in res:   # 取消注释即可看到逐词输出
#     print(item)   # 依次打印：This / is / a / dog.


# ==================================================================
# 4、组合链：用 | 把多个 Runnable 串起来
# ==================================================================
r1 = RunnableLambda(test1)          # 重新拿一份 r1（还是 test1，也就是 +10）
r2 = RunnableLambda(lambda x: x*2)  # 匿名函数写法：lambda 参数: 返回值，这里是 x 乘 2
# 关键点：| 运算符被 Runnable 重载成了"串联"语义
# chain1 = 先执行 r1，再把 r1 的输出当作 r2 的输入
chain1 = r1 | r2
# print(chain1.invoke(2))  # 取消注释：2 ->(+10) 12 ->(*2) 24


# ==================================================================
# 5、并行运行 RunnableParallel
# ==================================================================
# RunnableParallel 会同时跑多个分支，每个分支拿到的都是"同一个输入"，
# 各分支的输出最后被收集成一个字典，字典的 key 就是你在参数里写的那个名字。
chain2 = RunnableParallel(r1=r1, r2=r2)  # 两个分支并行：r1 负责 +10，r2 负责 *2
# print(chain1.invoke(2, config={'max_concurrency': 2}))
#     ↑ 这行原样跑不会报错，但打印的是 chain1（串行链）的结果 24，
#       想看并行的结果应该改成 chain2.invoke(2)，会得到 {'r1': 12, 'r2': 4}
#       config={'max_concurrency': 2} 表示并发上限为 2
new_chain = chain1 | chain2  # 先串行再并行：chain1 的输出(24) 作为 chain2 的输入
# new_chain.get_graph().print_ascii()  # 打印这条链的 ASCII 结构图，调链时非常有用


# ==================================================================
# 6、合并输入，并处理中间数据
# ==================================================================
# assign 的语义是 {**原字典, **新算出来的键值}，也就是"往当前字典里合并新字段"。
# ⚠️ 硬性前提：喂给 assign 的输入必须已经是 dict，否则会直接报：
#       ValueError: The input to RunnablePassthrough.assign() must be a dict.
#    （下面几个例子里 r1 输出的是 int，所以全部被这条规则拦下，属于故意留的"坑"）
# chain = r1 | RunnablePassthrough.assign(new_key=r2)
#     ↑ new_key 是你自定义的输出键名，随便起；这里 r2 收到的输入是 r1 的输出
# chain = r1 | RunnablePassthrough() | RunnablePassthrough.assign(new_key=r2)
#     ↑ 中间多插一个"什么都不做"的透传环节，作用是保持输入形状不变
# chain = r1 | RunnableParallel(foo=RunnablePassthrough(), new_key=RunnablePassthrough.assign(key2=r2))
#     ↑ 在并行分支里同时保留原输入(foo)和加工结果(new_key)
# chain = r1 | RunnableParallel(foo=RunnablePassthrough(), new_key=RunnablePassthrough.assign(key2=r2)) | RunnablePassthrough().pick(['new_key']) | r3
#     ↑ pick(['new_key']) 从字典里只挑出 new_key 这一个 key，丢掉其余部分
# print(chain.invoke(2))


# ==================================================================
# 正式跑起来的最终版本（上面那些坑都绕开了）
# ==================================================================
# 核心思路：先想办法让链上的输出是一个"字典"，才能用 assign 往里面塞新字段。
r1 = RunnableParallel(key1=RunnableLambda(lambda x: x))
#     ↑ RunnableParallel 的第一个位置参数必须是一个"映射"（步骤名 -> Runnable），
#       不能直接塞一个裸 lambda，否则会报 TypeError: 'function' object is not a mapping。
#       这里用 key1=... 给步骤命名，跑完输出就是 {'key1': 2}
r2 = RunnableLambda(lambda  x: x['key1'] + 10)
#     ↑ r2 收到的是上一步那个字典，所以要用 d['key1'] 取值再加 10，结果是 12
r3 = RunnableLambda(lambda x: x['new_key']['key2'])
#     ↑ r3 从嵌套结构里取值：先取 new_key，再从它里面取 key2
#       （原文件这里写成了 x['new_key'['key2']]，少了一个右括号，
#        Python 会报 SyntaxWarning，且永远取不到值，这里已修正）
chain1 = r1 | RunnablePassthrough.assign(new_key=r2)
#     ↑ 把 r1 的输出字典和 r2 算出的新值合并，new_key 是新加进去的键
#        （注意：这里合并出来的是 {'key1': 2, 'new_key': 12}，
#          new_key 直接就是数字 12，并不是嵌套字典；
#          想让 r3 的 x['new_key']['key2'] 能取到值，
#          需要再套一层 assign：RunnablePassthrough.assign(new_key=RunnablePassthrough.assign(key2=r2))）
print(chain1.invoke(2))
#     ↑ 触发执行：2 -> r1 得 {'key1': 2} -> r2 得 12 -> 合并得 {'key1': 2, 'new_key': 12}
