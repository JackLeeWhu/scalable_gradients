# Section 4: Virtual Brownian Tree — Report Draft

## Method

Following Section 4, Eq. (8), and Algorithm 1 of Li et al. (2020), we implemented a NumPy virtual Brownian tree to reconstruct a fixed Brownian sample path on demand. The initial Brownian value is zero and the terminal value is sampled from the appropriate Gaussian distribution. Intermediate nodes are generated from conditional Brownian bridges. Each node has a deterministic position-dependent key, so reconstruction does not depend on query order. Our implementation uses fixed-width SplitMix64-style key mixing and NumPy Philox rather than attempting bitwise reproduction of the authors' original implementation. It is an educational implementation of the mechanism, not a formal verification of pseudorandom-stream independence.

Queries descend iteratively from the root and retain only the current interval, its endpoints, and its key. For a fixed path batch size, generator storage is independent of the number of solver steps. A query stops when a midpoint is within a time tolerance of the requested time. Thus non-dyadic queries are approximate in time; the tolerance does not bound Brownian-value error. The main quantitative experiments use dyadic grids, whose nodes are reached exactly. Increments are defined as differences between reconstructed path values.

## Validation

Five automated checks passed: order/fresh-object reproducibility, increment algebra and endpoints, invalid input handling, conditional bridge moments, and Brownian covariance. Statistics were further evaluated with 10,000 parallel pseudorandom paths. The maximum absolute discrepancy between the empirical covariance matrix and min(s,t) over the tested nonzero times was 0.005919; the largest absolute off-diagonal correlation among disjoint increments was 0.018278. These finite-sample diagnostics support basic distributional correctness without constituting a proof.

Forward, reverse, and shuffled queries, including a newly constructed tree with the same configuration, gave identical path values (maximum discrepancy 0.0). In a 256-step GBM example with mu=0.18, sigma=0.35, X0=1 and T=1, exact exponential forward/reverse updates using reconstructed noise agreed to 3.109e-15. Euler forward updates using on-demand increments matched the same updates using stored increments (maximum discrepancy 0.0). The exact-update roundtrip validates path replay; it does not establish exact reversal of a general numerical SDE scheme or adjoint-gradient accuracy.

## Runtime and Memory

The benchmark performed a forward and backward traversal without retaining queried outputs. Timing used the median of three runs without memory tracing; peak allocations were measured in a separate tracemalloc run. A baseline generated and retained L independent Gaussian increments. The baseline and virtual tree represent different Brownian realizations and were compared for resource usage, not pointwise equality.

| Steps | Method | Median seconds | Traced peak bytes |
|---:|---|---:|---:|
| 128 | stored_increments | 0.000030 | 2825 |
| 128 | virtual_tree | 0.021318 | 3526 |
| 512 | stored_increments | 0.000064 | 5897 |
| 512 | virtual_tree | 0.117620 | 3518 |
| 2048 | stored_increments | 0.000269 | 18185 |
| 2048 | virtual_tree | 0.557883 | 3470 |
| 8192 | stored_increments | 0.001068 | 67337 |
| 8192 | virtual_tree | 2.818625 | 3454 |

The measured virtual-tree allocation stayed approximately constant across the tested step counts, whereas the stored-increment allocation increased with L. This came at a substantial runtime cost in the Python implementation because tree nodes and random generators were reconstructed repeatedly. The purpose is to demonstrate a memory/computation tradeoff, not to claim a faster implementation. For a resolution proportional to 1/L, the theoretical per-query work is O(log L) and a full L-step traversal is O(L log L), for fixed batch size. The benchmark uses a fixed tolerance of 1e-10 and exact dyadic queries; it is not a general complexity proof.

## Scope and Limitations

Tracemalloc measures traced allocations, not full process RSS. Saved figures and CSV arrays consume additional output memory and are excluded from the streaming benchmark. This work does not implement Levy areas, full adaptive SDE integration, PyTorch differentiation, a TorchSDE-compatible adapter, or latent-SDE training. The existing Chapter 3 code can continue using its tested BrownianInterval implementation; our NumPy module demonstrates the mechanism separately. Reproducibility is tied to the recorded NumPy environment and fixed shape, root seed, endpoints, and tolerance.

## Suggested Figures

1. query_order.png: identical reconstructed Brownian paths under reordered queries.
2. brownian_statistics.png: empirical variance and disjoint-increment correlations.
3. gbm_replay.png: exact GBM path replay and Euler forward comparison.
4. benchmark.png: streaming memory and runtime measurements.

## References

Li, X., Wong, T.-K. L., Chen, R. T. Q., and Duvenaud, D. (2020). Scalable Gradients for Stochastic Differential Equations. AISTATS, PMLR 108. Section 4, Eq. (8), Algorithm 1. https://proceedings.mlr.press/v108/li20i.html
