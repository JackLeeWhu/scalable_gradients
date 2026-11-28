"""用一维合成数据验证潜在 SDE 的 ELBO。运行 python chapter5_synthetic.py。"""

from copy import deepcopy
from dataclasses import asdict, dataclass
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


# Part 1  实验设置和随机数。N 是时间步数，M 是每组观测的后验样本数。
@dataclass
class Config:
    steps: int = 16
    dt: float = 0.1
    z0: float = 0.0
    kappa: float = 1.2
    mu: float = 0.35
    sigma: float = 0.55
    obs_var: float = 0.28 ** 2
    n_train: int = 512
    n_val: int = 96
    n_test: int = 160
    batch: int = 32
    train_paths: int = 8
    val_paths: int = 32
    test_paths: int = 128
    updates: int = 800
    check_every: int = 40
    lr: float = 0.003
    seed: int = 2026



#生成dw序列
def brownian(shape, c, generator):
    """生成指定形状的布朗运动增量 ΔW。
    shape:(c.n_test, c.test_paths, c.steps)，每个测试样本对应多组增量，用来模拟多条路径。
    c:配置对象,c.dt,也就是每一步的时间长度,默认 0.1
    generator:控制抽样的 PyTorch 随机数生成器。
    return:形状为 shape 的张量
    """
    # 直接保存 ΔW，其方差为 Δt；Euler 更新时不用再乘 sqrt(Δt)。
    return torch.randn(shape, generator=generator) * math.sqrt(c.dt)


#模拟真实但不可直接观测的状态Z，再给每一步的状态加上测量误差，得到模型能看到的观测X。
def make_data(c, count, generator):
    """模拟真实状态路径和对应的带噪声观测。

    参数
        c：模拟配置，包含初始值、时间步长和噪声参数。
        count：要生成的路径条数。
        generator：抽取布朗增量和测量误差的随机数生成器。

    模拟步骤
        1. 为每条路径生成 steps 个布朗增量 dw。
        2. 从 z0 出发，用 Euler 法更新真实状态。
           下一状态 = 当前状态 + kappa * (mu - z) * dt + sigma * dw。
        3. 每次更新后，加上均值为 0、方差为 obs_var 的测量误差，
           得到观测。下一次更新仍从真实状态出发。

    返回值（按顺序）
        truth (count, steps + 1)：真实状态，第 0 列为初始值 z0。
        obs (count, steps)：带噪声的观测，从第一次更新后开始记录。
        dw (count, steps)：布朗增量，第 i 列用于从状态 i 更新到 i+1。
        error (count, steps)：测量误差，与 obs 逐项对应。

    索引示例
        dw[0, 0] 用于把 truth[0, 0] 更新为 truth[0, 1]。
        obs[0, 0] = truth[0, 1] + error[0, 0]。
    """
    dw = brownian((count, c.steps), c, generator)
    truth = torch.full((count, c.steps + 1), c.z0)
    for i in range(c.steps):
        z = truth[:, i]
        truth[:, i + 1] = z + c.kappa * (c.mu - z) * c.dt + c.sigma * dw[:, i]
    error = torch.randn((count, c.steps), generator=generator) * math.sqrt(c.obs_var)
    return truth, truth[:, 1:] + error, dw, error


# 漂移网络
def drift_net(input_size):
    """
    input_size: 输入层的维度，通常是 (time, state)。
                对于prior来说就是(t,z)
                对于posterior来说就是(t,z,context)

    神经网络结构
        输入层 -> 隐藏层 32 -> 输出层 1
        激活函数：Tanh
    """
    return nn.Sequential(nn.Linear(input_size, 32), nn.Tanh(), nn.Linear(32, 1))


class Drifts(nn.Module):
    def __init__(self, steps):
        super().__init__()
        #先验就是(t,z)，输入层是(t,z)
        self.prior = drift_net(2)
        #后验就是(t,z,context)，输入层是(t,z,context)
        #2 + steps + 2 是输入层的维度，第一个2是(t,z)，第二个2是整个steps，第三个2两个即将到达的观测
        self.posterior = drift_net(2 + steps + 2)


# 采样路径
#给定一条观测序列X,用后验漂移网络模拟多条可能的潜在状态路径Z
#记录每一步后验漂移和先验漂移的差，供后面的损失计算使用。
def sample_paths(model, x, dw, c, equal_drifts=False):
    """根据观测模拟潜在状态的候选路径。

    参数
        model:包含先验漂移网络 prior 和后验漂移网络 posterior。
        x:观测张量，形状为 (batch, steps)，例如 (32, 16)。
        dw:布朗增量，形状为 (batch, draws, steps)，例如 (32, 8, 16)。
        c:模拟配置。z0 是初始状态,dt 是时间步长,sigma 是扩散系数。
        equal_drifts:默认为 False,使用后验漂移推进。设为 True 时，使用先验漂移推进，记录的漂移差为零。
    """
    batch, draws, steps = dw.shape
    z = x.new_full((batch, draws), c.z0)
    states = [z]
    gaps = []
    for i in range(steps):
        time = torch.full_like(z, i * c.dt)
        state_time = torch.stack((z, time), dim=-1)
        prior = model.prior(state_time).squeeze(-1)

        # 整段 X 用于平滑。另把即将到达的两个观测放在固定列，
        # 同一组网络权重在各个时点都能直接读到它们。末端重复最后一项。
        context = torch.cat((x, x[:, i:i+1], x[:, [min(i + 1, steps - 1)]]), dim=1)
        context = context[:, None, :].expand(-1, draws, -1)
        inputs = torch.cat((state_time, context), dim=-1)
        posterior = prior if equal_drifts else model.posterior(inputs).squeeze(-1)

        # 两个漂移都在当前的同一个 z 上评价，再走到下一时点。
        gaps.append(posterior - prior)
        z = z + posterior * c.dt + c.sigma * dw[:, :, i]
        states.append(z)
    return torch.stack(states, dim=-1), torch.stack(gaps, dim=-1)


#计算ELBO中的两部分
def path_scores(x, states, gaps, c):
    # X_1 对齐 Z_1。第 0 列是给定的初值，没有对应观测。
    residual = x[:, None, :] - states[:, :, 1:]
    log_density = -0.5 * (math.log(2 * math.pi * c.obs_var) + residual.square() / c.obs_var)
    a = log_density.sum(dim=-1)
    b = 0.5 * (gaps / c.sigma).square().sum(dim=-1) * c.dt
    return a, b

#计算ELBO的期望
def objective(model, x, dw, c):
    states, gaps = sample_paths(model, x, dw, c)
    a, b = path_scores(x, states, gaps, c)
    return (a - b).mean(dim=1).mean()  # 先平均同一 X 的路径，再平均不同 X


# Part 6  在小样本上复算，并用中心差分核对两个网络各一个权重的梯度。
def check_gradients(model, x, dw, c):
    net = deepcopy(model).double()
    x, dw = x.double(), dw.double()
    states, gaps = sample_paths(net, x, dw, c, equal_drifts=True)
    _, b = path_scores(x, states, gaps, c)
    assert b.abs().max().item() == 0
    value = objective(net, x, dw, c)
    assert value.item() == objective(net, x, dw, c).item()
    value.backward()
    checks = {}
    for name, layer in (("phi", net.posterior[-1]), ("theta", net.prior[-1])):
        weight = layer.weight
        column = weight.grad[0].abs().argmax().item()
        analytic = weight.grad[0, column].item()
        with torch.no_grad():
            initial = weight[0, column].item()
            eps = 1e-5
            weight[0, column] = initial + eps
            plus = objective(net, x, dw, c).item()
            weight[0, column] = initial - eps
            minus = objective(net, x, dw, c).item()
            weight[0, column] = initial
        numeric = (plus - minus) / (2 * eps)
        assert math.isclose(numeric, analytic, rel_tol=1e-6, abs_tol=1e-8)
        checks[name] = dict(column=column, autodiff=analytic, finite_difference=numeric)
    return checks


# Part 7  训练。固定验证集的 ΔW，以同样的随机扰动比较不同版本的网络。
def fit(model, train_x, val_x, val_dw, c, generator):
    opt = torch.optim.Adam(model.parameters(), lr=c.lr)
    history, batch_ids, noises = [], [], []
    with torch.no_grad():
        best = objective(model, val_x, val_dw, c).item()
    best_weights = deepcopy(model.state_dict())
    best_step = 0
    history.append((0, best))
    for step in range(1, c.updates + 1):
        indices = torch.randint(len(train_x), (c.batch,), generator=generator)
        dw = brownian((c.batch, c.train_paths, c.steps), c, generator)
        batch_ids.append(indices)
        noises.append(dw)
        opt.zero_grad()
        loss = -objective(model, train_x[indices], dw, c)
        loss.backward()  # 通过每一个 Euler 步，把梯度传回漂移网络。
        opt.step()
        if step % c.check_every == 0 or step == c.updates:
            with torch.no_grad():
                score = objective(model, val_x, val_dw, c).item()
            history.append((step, score))
            if score > best:
                best, best_step = score, step
                best_weights = deepcopy(model.state_dict())
    model.load_state_dict(best_weights)
    return history, best_step, torch.stack(batch_ids), torch.stack(noises)


# Part 8  样本外平滑。用真参数计算高斯条件均值，作为已知模型的对照。
def oracle_mean(x, c):
    # Euler 后的真模型是线性的。L 的第 i 行把历次独立标准正态冲击映射到 Z_i。
    rho = 1 - c.kappa * c.dt
    n = c.steps
    mean = c.mu + (c.z0 - c.mu) * rho ** np.arange(1, n + 1)
    lag = np.arange(n)[:, None] - np.arange(n)[None, :]
    L = c.sigma * math.sqrt(c.dt) * np.tril(rho ** np.maximum(lag, 0))
    cov = L @ L.T
    gain = np.linalg.solve(cov + c.obs_var * np.eye(n), cov)
    return mean + (x - mean) @ gain


@torch.no_grad()
def evaluate(model, x, truth, dw, c):
    states, gaps = sample_paths(model, x, dw, c)
    a, b = path_scores(x, states, gaps, c)
    mean = states[:, :, 1:].mean(dim=1)
    low, high = torch.quantile(states[:, :, 1:], torch.tensor([0.05, 0.95]), dim=1)
    target = truth[:, 1:]
    oracle = torch.from_numpy(oracle_mean(x.numpy(), c))
    def rmse(estimate):
        return (estimate - target).square().mean().sqrt().item()
    stats = dict(a=a.mean().item(), b=b.mean().item(), elbo=(a-b).mean().item(),
                 raw_rmse=rmse(x), model_rmse=rmse(mean), oracle_rmse=rmse(oracle),
                 coverage90=((low <= target) & (target <= high)).float().mean().item(),
                 width90=(high-low).mean().item())
    return states, a, b, mean, low, high, stats


# Part 9  保存可复算的输入和结果，画出预先选定的测试集第 1 条序列。
def main():
    c = Config()
    out = Path(__file__).resolve().parent / "chapter5_results"
    out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(c.seed)
    def stream(offset):
        return torch.Generator().manual_seed(c.seed + offset)

    data = {}
    for j, (name, count) in enumerate((("train", c.n_train), ("val", c.n_val), ("test", c.n_test))):
        truth, obs, dw, error = make_data(c, count, stream(1 + j))
        data.update({name+"_z": truth, name+"_x": obs, name+"_dw": dw, name+"_error": error})
    model = Drifts(c.steps)
    val_dw = brownian((c.n_val, c.val_paths, c.steps), c, stream(4))
    test_dw = brownian((c.n_test, c.test_paths, c.steps), c, stream(5))
    check_dw = brownian((2, 3, c.steps), c, stream(6))
    checks = check_gradients(model, data["train_x"][:2], check_dw, c)
    history, best_step, ids, train_dw = fit(
        model, data["train_x"], data["val_x"], val_dw, c, stream(7))
    states, a, b, mean, low, high, stats = evaluate(
        model, data["test_x"], data["test_z"], test_dw, c)

    torch.save(model.state_dict(), out / "weights.pt")
    np.savez_compressed(out / "simulation.npz", **data, train_ids=ids, train_q_dw=train_dw,
                        val_q_dw=val_dw, test_q_dw=test_dw, check_dw=check_dw, test_paths=states)
    with (out / "path_scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test_id", "draw_id", "A", "B", "A_minus_B"])
        for j in range(c.n_test):
            for m in range(c.test_paths):
                av, bv = a[j,m].item(), b[j,m].item()
                writer.writerow([j, m, av, bv, av-bv])
    with (out / "validation.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["update", "val_elbo"])
        writer.writerows(history)
    result = dict(config=asdict(c), best_step=best_step, checks=checks, test=stats,
                  versions=dict(torch=str(torch.__version__), numpy=np.__version__, matplotlib=matplotlib.__version__))
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    time = np.arange(1, c.steps + 1) * c.dt
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.fill_between(time, low[0], high[0], color="#98c8db", alpha=0.55, label="90% posterior interval")
    ax.scatter(time, data["test_x"][0], color="#ad6033", s=20, label="Observed X", zorder=3)
    ax.plot(time, data["test_z"][0, 1:], color="#20262a", label="True latent state")
    ax.plot(time, mean[0], color="#08789b", lw=2.3, label="Posterior mean")
    ax.set(xlabel="Time", ylabel="State", title="Held-out sequence 0")
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(out / "reconstruction.png", dpi=155)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 2.8), layout="constrained")
    ax.plot(*zip(*history), color="#08789b", marker=".", lw=1.8)
    ax.scatter([best_step], [max(v for _, v in history)], color="#ad6033", label="Selected model")
    ax.set(xlabel="Adam update", ylabel="Mean validation ELBO")
    ax.legend(fontsize=8)
    fig.savefig(out / "training.png", dpi=155)
    plt.close(fig)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
