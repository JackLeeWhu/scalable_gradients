# Chapter 5：用神经漂移模型重建潜在状态

本实验用带测量噪声的模拟数据训练先验与后验漂移网络。给定完整观测序列 $X$，后验网络生成多条候选状态路径，用路径均值估计隐藏状态 $Z$，并与原始观测和已知真实模型的高斯平滑结果比较。

## 1. 模拟数据与候选路径

真实状态用 Euler–Maruyama 法生成。设 $t_k=k\Delta t$，从 $Z_0=z_0$ 出发：

$$
Z_{k+1}=Z_k+\kappa(\mu-Z_k)\Delta t+\sigma\Delta W_k,\qquad
\Delta W_k\sim\mathcal N(0,\Delta t).
$$

每次状态更新后加入独立测量误差，得到 $X_{k+1}=Z_{k+1}+\varepsilon_{k+1}$，其中 $\varepsilon_{k+1}\sim\mathcal N(0,v)$，$v$ 是观测噪声方差。默认 $T=16$、$\Delta t=0.1$、$z_0=0$、$\kappa=1.2$、$\mu=0.35$、$\sigma=0.55$、$v=0.0784$。每条真实路径有 17 个状态，观测从 $X_1$ 开始，共 16 个。

先验漂移 $f_\theta$ 接收当前状态和时间 $[z,t]$。后验漂移 $g_\phi$ 还接收整段 $x_{1:T}$ 和单独取出的接下来两个观测，末步重复最后一个观测。两个网络各有 32 个隐藏单元、一个 Tanh 激活层和一个标量输出。它们分别在同一个候选状态上计算漂移。给定一条观测 $x_b$，第 $m$ 条候选路径用后验漂移推进：

$$
z_{bm,k+1}=z_{bmk}+g_\phi(z_{bmk},t_k,x_b)\Delta t+\sigma\Delta W_{bmk}.
$$

同一观测的各条候选路径共享 $x_b$，各自抽取布朗增量。使用整段观测意味着这里做的是**平滑**。

## 2. ELBO 与批次损失

给定一条观测序列和一条候选路径，$\texttt{path\_scores}$ 计算观测对数似然 $A$ 和漂移惩罚 $B$：

$$
\begin{aligned}
A_{bm}
&=-\frac12\sum_{k=1}^{T}
\left[\log(2\pi v)+\frac{(x_{bk}-z_{bmk})^2}{v}\right],\\
B_{bm}
&=\frac{\Delta t}{2\sigma^2}\sum_{k=0}^{T-1}
\left[g_\phi(z_{bmk},t_k,x_b)-f_\theta(z_{bmk},t_k)\right]^2.
\end{aligned}
$$

对固定的 $x_b$，两项期望均通过在同一批 $M$ 条后验候选路径上取样本平均估计。因为先验与后验的 Euler 转移具有相同方差 $\sigma^2\Delta t$，$B$ 的条件期望对应离散路径分布的 KL 项。对批次中的 $N$ 条观测再取平均：

$$
\widehat{\mathrm{ELBO}}_{\mathrm{batch}}
=\frac{1}{NM}\sum_{b=1}^{N}\sum_{m=1}^{M}(A_{bm}-B_{bm}),
\qquad
L=-\widehat{\mathrm{ELBO}}_{\mathrm{batch}}.
$$

训练时 $N=32$、$M=8$。时间轴求和，路径和观测轴取平均。

## 3. 反向传播

先验网络第一层权重形状为 $32\times2$。令 $\xi_{bmk}=(z_{bmk},t_k)$，$h_{bmk,r}=\tanh(w_{r1}z_{bmk}+w_{r2}t_k+a_r)$，$u_r$ 是隐藏单元 $r$ 对应的输出层权重。用 $f_{bmk},g_{bmk}$ 简记两种漂移，先验第一层单个权重的梯度为：

$$
\frac{\partial L}{\partial w_{rj}}
=\frac{\Delta t}{NM\sigma^2}
\sum_{b=1}^{N}\sum_{m=1}^{M}\sum_{k=0}^{T-1}
(f_{bmk}-g_{bmk})\,u_r(1-h_{bmk,r}^2)\,\xi_{bmk,j}.
$$

默认训练中候选状态由后验漂移推进，所以先验权重通过 $B$ 接收梯度。后验权重通过 $A$ 和 $B$ 接收梯度，还会通过 Euler 递推影响后续状态。PyTorch 的反向传播把所有样本、候选路径和时间步对共享权重的贡献汇总，Adam 每个批次更新一次。脚本固定布朗增量，用中心差分核对两个网络最后一层各一个权重的自动梯度。

## 4. 训练、验证与测试

| 阶段 | 观测序列 | 每条序列的候选路径 | 用途 |
|---|---:|---:|---|
| 训练 | 512 | 8 | 每次从训练集有放回抽 32 条，重新抽布朗增量。Adam 学习率 0.003，共更新 800 次。 |
| 验证 | 96 | 32 | 固定布朗增量，每 40 次更新评估一次，另记录第 0 步。保留验证 ELBO 最高的模型。 |
| 测试 | 160 | 128 | 用选定权重在独立生成的测试数据上评估。 |

训练只用带噪观测。真实潜在状态用于测试评分。训练、验证和测试序列使用不同的随机数流，默认基础种子为 2026。

## 5. 评估与结果

三种方法使用同一份测试观测和真实状态。对估计 $\widehat z$，评分为所有 $160\times16$ 个位置上的均方根误差：

$$
\mathrm{RMSE}(\widehat z)=
\sqrt{\frac1{160T}\sum_{b=1}^{160}\sum_{k=1}^{T}(\widehat z_{bk}-z_{bk})^2}.
$$

| 方法 | 状态估计 | 测试 RMSE |
|---|---|---:|
| 原始观测 | $\widehat z_{bk}=x_{bk}$ | 0.2788 |
| 神经漂移模型 | 128 条后验候选路径的逐时点均值 | **0.1641** |
| Oracle 平滑 | 用真实生成参数计算 $\mathbb E[Z_k\mid X_{1:T}]$ | 0.1586 |

Oracle 用线性高斯模型的条件均值 $\boldsymbol m+C(C+vI)^{-1}(x-\boldsymbol m)$，其中 $\boldsymbol m,C$ 是真实状态路径的均值和协方差。它与相同模型下的卡尔曼平滑均值一致，提供期望平方误差的参考基准。

验证 ELBO 从 **−41.32** 提升至 **−8.03**，最佳检查点在第 **640** 次更新。测试平均 $A=-3.9111$，平均 $B=3.9599$，平均 ELBO 为 **−7.8709**。候选状态的第 5 与第 95 百分位形成逐时点区间，测试覆盖率为 **93.79%**，平均宽度为 **0.6358**。模型相对直接使用观测降低了约 **41%** 的 RMSE。

![验证 ELBO 随 Adam 更新次数的变化](chapter5_results/ELBO训练曲线.png)

![第一条测试序列的观测、真实状态、后验均值和逐时点 90% 区间](chapter5_results/重构线.png)

## 6. 运行与输出

从仓库根目录运行。依赖为 PyTorch、NumPy 和 Matplotlib。

~~~bash
python -m pip install torch numpy matplotlib
python chapter5/chapter5_synthetic.py
~~~

[Python 脚本](chapter5_synthetic.py) 将输出写入同级的 $\texttt{chapter5\_results}$。仓库展示的部分结果采用中文文件名，重新运行会按脚本使用英文文件名。

| 已保存的结果 | 内容 |
|---|---|
| [实验总结.json](chapter5_results/实验总结.json) | 配置、验证集最佳步数、梯度检查和测试指标 |
| [验证集ELBO迭代.csv](chapter5_results/验证集ELBO迭代.csv) | 验证步数和 ELBO |
| [simulation.npz](chapter5_results/simulation.npz) | 模拟观测、真实状态、测量误差、随机增量、训练索引和测试候选路径 |
| [神经网络权重.pt](chapter5_results/神经网络权重.pt) | 验证 ELBO 最优时的先验和后验网络权重 |

重新运行还会生成 $\texttt{path\_scores.csv}$，保存每条测试候选路径的 $A$、$B$ 和 $A-B$。
