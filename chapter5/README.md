# Chapter 5：用神经漂移模型重建潜在状态

本实验用带测量噪声的模拟数据训练先验与后验漂移网络。给定完整观测序列 X，后验网络生成多条候选状态路径，用路径均值估计隐藏状态 Z，并与原始观测和已知真实模型的高斯平滑结果比较。

**本次结果。** 在 160 条独立测试序列上，用后验路径均值估计隐状态，RMSE 从直接使用观测的 0.2788 降至 0.1641。已知真实参数的高斯平滑得到 0.1586。所有方法都用同一批观测评分。

## 实现路径：从观测到状态重建

```mermaid
flowchart TD
    A["Simulate latent paths and noisy observations"] --> B["Create train, validation, and test sets"]
    B --> C["Sample posterior paths with Euler steps"]
    C --> D["Score likelihood A and drift penalty B"]
    D --> E["Average ELBO and backpropagate"]
    E --> F["Select weights by validation ELBO"]
    F --> G["Reconstruct held-out states and compare RMSE"]
    E -->|Next training batch| C
```

入口是 [`main()`](chapter5_synthetic.py)。完整实现按下面的顺序运行；图中的反向箭头表示训练阶段反复抽取新批次和新布朗增量。

| 顺序 | 代码 | 具体做法 |
|---|---|---|
| 1. 模拟并划分 | `brownian`、`make_data` | 为训练、验证、测试分别生成 OU 型潜在状态 Z，再加独立高斯测量误差得到观测 X；训练只读取 X。 |
| 2. 建立两个漂移网络 | `drift_net`、`Drifts` | 先验网络输入 (z, t)，后验网络输入 (z, t) 与整段观测及局部观测；两者都是 32 个 Tanh 隐藏单元。 |
| 3. 构造候选路径 | `sample_paths` | 对 32 条训练观测各采 8 条路径，逐步使用后验漂移和新的布朗增量推进；同一步在同一状态上记录后验与先验漂移之差。 |
| 4. 计算目标 | `path_scores`、`objective` | 逐路径累加 16 步观测对数似然 A 和漂移惩罚 B，对路径与观测求均值，损失为 −(A − B) 的均值。 |
| 5. 核对与优化 | `check_gradients`、`fit` | 固定噪声做中心差分检查；每批沿 Euler 递推反向传播，用 Adam 更新两个网络，共 800 次。 |
| 6. 选择模型 | `fit` | 每 40 次在固定噪声的验证集上计算 ELBO，保存最佳权重。 |
| 7. 独立评估 | `evaluate`、`oracle_mean` | 为每条测试观测采 128 条候选路径，逐时点求均值和 5%–95% 分位区间，与真实状态、原始观测及已知参数的高斯平滑基准比较。 |

## 1. 模拟数据与候选路径

真实状态用 Euler–Maruyama 法生成。从固定初始值出发，每一步按下式更新：

$$
Z_{k+1}=Z_k+\kappa(\mu-Z_k)\Delta t+\sigma\Delta W_k,\qquad
\Delta W_k\sim\mathcal N(0,\Delta t).
$$

每次状态更新后加入独立高斯测量误差，得到观测 X。误差的均值为 0，方差为 v。默认设置为 16 步、每步时长 0.1、初始值 0、均值回复速度 1.2、长期均值 0.35、扩散系数 0.55、观测噪声方差 0.0784。每条真实路径有 17 个状态；从第一次更新后开始记录观测，共 16 个。

先验网络接收当前状态与时间 (z, t)。后验网络还接收整段观测 X，以及单独取出的接下来两个观测；最后一步重复末次观测。两个网络各有 32 个隐藏单元、一个 Tanh 激活层和一个标量输出。它们分别在同一个候选状态上计算漂移。给定一条观测序列，第 m 条候选路径用后验漂移推进：

$$
z_{bm,k+1}=z_{bmk}+g_\phi(z_{bmk},t_k,x_b)\Delta t+\sigma\Delta W_{bmk}.
$$

同一观测对应的候选路径共享这条观测序列，各自抽取布朗增量。使用整段观测意味着这里做的是**平滑**。

## 2. ELBO 与批次损失

给定一条观测序列和一条候选路径，`path_scores` 计算观测对数似然 A 和漂移惩罚 B：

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

对固定的一条观测序列，两项期望均通过多条后验候选路径的样本均值估计。先验与后验的 Euler 转移具有相同方差，因此漂移惩罚的条件期望对应离散路径分布的 KL 项。再对批次中的观测取平均：

$$
\widehat{\mathrm{ELBO}}_{\mathrm{batch}}
=\frac{1}{NM}\sum_{b=1}^{N}\sum_{m=1}^{M}(A_{bm}-B_{bm}),
\qquad
L=-\widehat{\mathrm{ELBO}}_{\mathrm{batch}}.
$$

训练批次含 32 条观测，每条抽取 8 条候选路径。时间轴求和，路径和观测轴取平均。初始状态固定且先验、后验使用同一个初始值，因此初始分布的 KL 为零。本实验将扩散系数和观测方差固定在造数据时的已知值。

### 单步得分如何进入目标函数

在第 k 步，`sample_paths` 从同一个当前状态分别计算先验和后验漂移，记录两者之差，再用后验漂移推进到下一状态。`path_scores` 用漂移差计算这一时段的 B，用下一状态与对应观测计算 A。沿 16 步求和后，对同一条观测的候选路径求平均，再对批次观测求平均。这与代码中的 `(a - b).mean(dim=1).mean()` 对应。

## 3. 反向传播

```python
loss = -objective(model, train_x[indices], dw, c)
loss.backward()
opt.step()
```

一次更新内固定抽到的布朗增量，每个 Euler 步因此都是网络参数的可微函数。改变后验网络参数会改变当前及后续候选状态，进而影响观测似然和漂移惩罚。改变先验网络参数会改变参照漂移，其梯度由漂移惩罚传回。这里使用 PyTorch 沿离散步直接反向传播，实验范围是第 5 节的变分训练目标。

先验网络第一层权重形状为 32 × 2。下式中，输入向量由当前状态和时间组成；h 表示 Tanh 隐层激活，u 是隐单元的输出层权重，f 和 g 分别表示先验与后验漂移。单个先验权重的梯度为：

$$
\frac{\partial L}{\partial w_{rj}}
=\frac{\Delta t}{NM\sigma^2}
\sum_{b=1}^{N}\sum_{m=1}^{M}\sum_{k=0}^{T-1}
(f_{bmk}-g_{bmk})\,u_r(1-h_{bmk,r}^2)\,\xi_{bmk,j}.
$$

默认训练中候选状态由后验漂移推进，所以先验权重通过 B 接收梯度。后验权重通过 A 和 B 接收梯度，还会通过 Euler 递推影响后续状态。PyTorch 的反向传播把所有样本、候选路径和时间步对共享权重的贡献汇总，Adam 每个批次更新一次。脚本固定布朗增量，用中心差分核对两个网络最后一层各一个权重的自动梯度。

## 4. 训练、验证与测试

| 阶段 | 观测序列 | 每条序列的候选路径 | 用途 |
|---|---:|---:|---|
| 训练 | 512 | 8 | 每次从训练集有放回抽 32 条，重新抽布朗增量。Adam 学习率 0.003，共更新 800 次。 |
| 验证 | 96 | 32 | 固定布朗增量，每 40 次更新评估一次，另记录第 0 步。保留验证 ELBO 最高的模型。 |
| 测试 | 160 | 128 | 用选定权重在独立生成的测试数据上评估。 |

训练只用带噪观测。真实潜在状态用于测试评分。训练、验证和测试序列使用不同的随机数流，默认基础种子为 2026。

## 5. 评估与结果

三种方法使用同一份测试观测和真实状态。对任一状态估计，计算全部 160 × 16 个位置的均方根误差：

$$
\mathrm{RMSE}(\widehat z)=
\sqrt{\frac1{160T}\sum_{b=1}^{160}\sum_{k=1}^{T}(\widehat z_{bk}-z_{bk})^2}.
$$

| 方法 | 状态估计 | 测试 RMSE |
|---|---|---:|
| 原始观测 | 直接以观测 X 作为估计 | 0.2788 |
| 神经漂移模型 | 128 条后验候选路径的逐时点均值 | **0.1641** |
| Oracle 平滑 | 用真实生成参数计算条件均值 | 0.1586 |

Oracle 基于线性高斯模型求条件均值，其中 m 和 C 分别是真实状态路径的均值向量与协方差矩阵：

$$
\mathbb E[Z\mid X=x]=m+C(C+vI)^{-1}(x-m).
$$

它与相同模型下的卡尔曼平滑均值一致，提供期望平方误差的参考基准。

验证 ELBO 从 **−41.32** 提升至 **−8.03**，最佳检查点在第 **640** 次更新。测试平均 A = −3.9111，平均 B = 3.9599，平均 ELBO 为 **−7.8709**。候选状态的第 5 与第 95 百分位形成逐时点区间，测试覆盖率为 **93.79%**，平均宽度为 **0.6358**。模型相对直接使用观测降低了约 **41%** 的 RMSE。

![验证 ELBO 随 Adam 更新次数的变化](chapter5_results/ELBO训练曲线.png)

![第一条测试序列的观测、真实状态、后验均值和逐时点 90% 区间](chapter5_results/重构线.png)

## 6. 运行与输出

从仓库根目录运行。依赖为 PyTorch、NumPy 和 Matplotlib。

~~~bash
python -m pip install torch numpy matplotlib
python chapter5/chapter5_synthetic.py
~~~

[Python 脚本](chapter5_synthetic.py) 将输出写入同级的 `chapter5_results`。仓库展示的部分结果采用中文文件名，重新运行会按脚本使用英文文件名。

| 已保存的结果 | 内容 |
|---|---|
| [实验总结.json](chapter5_results/实验总结.json) | 配置、验证集最佳步数、梯度检查和测试指标 |
| [验证集ELBO迭代.csv](chapter5_results/验证集ELBO迭代.csv) | 验证步数和 ELBO |
| [神经网络权重.pt](chapter5_results/神经网络权重.pt) | 验证 ELBO 最优时的先验和后验网络权重 |

[代码说明及文件说明（Word）](代码说明及文件说明.docx) 包含配套说明。保存的环境为 PyTorch 2.7.1、NumPy 1.26.4、Matplotlib 3.10.9，脚本默认使用 CPU。测试展示的是给定整段观测的隐状态平滑；未来预测需要另行设计只提供历史观测的实验。

重新运行还会生成 `path_scores.csv`，保存每条测试候选路径的 A、B 和 A − B。
