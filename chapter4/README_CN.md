# Chapter 4：布朗桥与虚拟布朗树

这是一套可独立运行的教学复现，对应 Li et al. (2020), *Scalable Gradients for Stochastic Differential Equations*，第四节、公式 (8) 和 Algorithm 1。使用 NumPy 实现核心机制，没有直接调用 TorchSDE 的布朗路径对象。全部数据由模拟生成，不需要外部训练集或 GPU。

## 1. 运行

推荐 Python 3.10 或以上。在 chapter4 目录执行：

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s . -v
python experiments.py
```

完整实验默认为 10,000 条统计验证路径，性能实验步数 128、512、2048、8192，每组运行 3 次。较慢的电脑可先运行：

```bash
python experiments.py --paths 3000 --steps 128 512 2048 --repeats 1
```

脚本输出写入自身目录的 outputs，可重复运行覆盖。已有输出是本次真实运行结果，环境与配置记录在 outputs/results.json。依赖范围用于安装；跨 NumPy 版本的逐位复现不作保证，应参考记录的环境固定版本。

## 2. 要解决的问题

随机伴随法的反向求解，需要再次访问前向使用的同一条 Wiener 路径。直接保存 L 个增量会占用 O(L) 内存。虚拟布朗树从一个固定根种子和端点出发，需要哪个时间点，就重新生成通往该节点的布朗桥中点。

注意：只在程序开始时设置一次全局随机种子，不能保证任意查询顺序都能得到同一条路径。这里每个节点的种子取决于固定树位置，与查询顺序无关。

## 3. 数学与实现

给定区间端点 (a, W_a)、(b, W_b)，a < t < b：

- 条件均值：((b-t) W_a + (t-a) W_b)/(b-a)
- 条件方差：(b-t)(t-a)/(b-a)

因此，brownian_bridge 用上述均值、方差生成一个正态样本。向量的每个坐标表示独立路径/独立噪声坐标。

VirtualBrownianTree 初始化时设 W(t0)=0，并采样 W(t1) ~ N(0,t1-t0)。根种子拆成端点种子和树种子，避免端点和根中点直接复用同一个随机流。

value(t) 的过程：

1. 从根区间开始，使用当前节点种子生成中点。
2. 如果中点时间距 t 不超过 tol，就返回中点值。
3. 否则根据 t 在左侧还是右侧，更新当前区间和种子，继续二分。

采用迭代循环，只保存当前两端，不缓存节点、不使用递归栈。返回的 value 是新数组，调用者修改它不会改变内部端点。

split_seed 使用固定的 64 位混合与不同分支标签生成子种子，节点样本由 NumPy Philox 产生。这是对可拆分随机数机制的实用教学实现，不声称逐位复现作者原始 PRNG，也不提供随机流独立性的形式化证明；统计实验用于基本经验核验。

### 容差与复杂度

- tol 是时间误差容差，不是路径值误差上界。
- 非二分网格时返回第一个落在时间容差内的中点值，是近似查询。
- dW(a,b) = value(b) - value(a)，因此增量可加（浮点舍入误差除外），反向增量取负。
- 距离小于容差的不同时间可能映射到同一节点，因此不能宣称任意小区间都有精确的布朗增量分布。
- 实验主要用二分网格时间，节点可以精确访问；另外用非二分时间验证重复性。
- 对固定批大小 B，生成器空间为 O(B)，不随步数 L 增长；单次查询约 O(B log((t1-t0)/tol))。
- 在 tol 随 1/L 缩小、B 固定时，每次查询约 O(log L)，L 步合计约 O(L log L)。
- 性能实验的 tol 固定为 1e-10，所有测试点都是可精确命中的二分节点；图用于观察该配置的实际开销，不是通用渐近复杂度证明。
- 绘图与 CSV 保存需要保留输出数组，这些数组不算生成器的常数内存状态。性能实验采用流式消费，不保留查询结果。

## 4. 接口及组员接入

```python
from virtual_brownian_tree import VirtualBrownianTree

bm = VirtualBrownianTree(t0=0., t1=1., shape=(), seed=5600, tol=1e-9)
w = bm(0.5)                 # W(0.5)
dw = bm.dW(0.25, 0.5)      # W(0.5)-W(0.25)
reverse_dw = bm.dW(0.5, 0.25)
```

对 chapter2/gbm_reverse.py，原本先生成 dw 数组再索引；可以将每步的 dw[i] 换成 bm.dW(time[i], time[i+1]).item()，正向反向查询同一个对象。只需把噪声来源替换，原有 Itô / Stratonovich 更新公式仍需各自保留。

两种方式比较时，应先从同一个 bm 提取参考增量数组，再与实时查询比较。不要用相同整数种子分别调用 NumPy 默认 RNG 和这个模块，就假定二者是同一条路径。

徐的 adjoint_compare.py 使用 PyTorch 的 BrownianInterval。本模块返回 NumPy 数组，不是可直接传入 torchsde.sdeint 的对象。独立完成第四章机制与实验后，可以保留他的库实现。若后续需要真正替换，需另写满足 TorchSDE 的形状、设备、dtype 和噪声接口的适配器；当前交付没有测试这种集成。

## 5. 实验与结果文件

| 实验 | 文件 | 验证内容 |
|---|---|---|
| 查询顺序 | query_order.csv / .png | 顺序、倒序、乱序及新对象重建完全一致 |
| 统计性质 | brownian_statistics.csv / .png | 均值约为 0，方差约为 t，不重叠增量相关性约为 0 |
| 增量统计 | increment_statistics.csv | 各区间增量均值、方差与理论比较 |
| GBM 接入 | gbm_replay.csv / .png | 同一路径下的精确指数更新正反向，以及 Euler 存储/查询对照 |
| 性能 | benchmark.csv / .png | 完整前向+倒序访问的运行时间、tracemalloc 峰值 |
| 汇总 | results.json | 参数、版本和原始指标 |

性能比较的 baseline 保存独立正态增量；VBT 重建路径值。二者模拟的是同一分布的不同路径，不做逐点数值比较。二者均处理标量噪声、均匀网格和正反向访问；实现常数差别较大，纯 Python 重建明显更慢是合理结果。计时不启用 tracemalloc；内存另跑一次，避免把追踪开销混入计时。tracemalloc 为当前运行时可追踪的分配，不是整个进程 RSS，不包含已加载 Python/NumPy 的全部内存。不要据此直接声称完整神经 SDE 训练也具有相同节省比例。

GBM 使用 mu=0.18, sigma=0.35, X0=1, T=1，以贴近徐的参数。往返验证采用精确指数更新，因此可在舍入误差内恢复原路径。这个结果只验证随机路径回放，不证明一般 Euler 反向积分可精确恢复，也不替代第三章 adjoint 梯度收敛实验。

## 6. 你需要准备什么

不需要数据，也不需要先写代码。交给组员前建议：

1. 在自己电脑运行单元检查与 experiments.py，确认环境可用。
2. 能说明布朗桥公式、节点种子为什么不能依赖访问顺序，以及内存/时间取舍。
3. 把目录放入小组仓库的 chapter4 下，避免覆盖 chapter2 或 JingXiang_Xu。
4. 与焦核对图表、实验配置和报告格式。提供 CSV，方便重新制图。
5. 明确报告区分“论文算法”“本实现选择”“实际测得的结果”，不要把 GBM 回放说成梯度验证。

文件是独立交付，未推送或改动远程 GitHub 仓库。REPORT_SECTION.md 提供英文报告草稿。

## 参考

- Li et al. (2020), Scalable Gradients for Stochastic Differential Equations, Section 4, Eq. (8), Algorithm 1: https://proceedings.mlr.press/v108/li20i.html
- 组员 Chapter 2: https://github.com/JackLeeWhu/scalable_gradients/blob/xjx/chapter2/gbm_reverse.py
- 组员 Chapter 3: https://github.com/JackLeeWhu/scalable_gradients/blob/xjx/JingXiang_Xu/adjoint_compare.py

## 本次实际运行结果

5 项自动检查通过；查询顺序最大差异为 0；10,000 条路径的协方差最大绝对误差约 0.00592；不重叠增量最大绝对相关系数约 0.01828；精确 GBM 往返最大误差约 3.11e-15。

步数从 128 增加到 8192 时，存储增量的可追踪峰值从 2,825 增至 67,337 字节，虚拟树约保持在 3.5 KB。8192 步的正反向访问中，存储方式约 0.0011 秒、虚拟树约 2.82 秒；这是节省内存但明显增加重算开销的教学实现。精确计时以 CSV 为准。
