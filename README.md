# 外卖配送订单分配 AutoSolver

针对外卖配送场景的多目标优化求解器，支持拒单、合单配送、一单多派（抢单模式）等复杂业务规则。

## 项目结构

```
├── auto_solver.py       # 通用求解器（矩阵数据模型）
├── adapted_solver.py    # 适配脱敏 TSV 数据的求解器（比赛接口）
└── README.md
```

## 问题建模

| 要素 | 说明 |
|---|---|
| 任务 | 将 N 个配送订单分配给 M 个可用骑手 |
| 约束 | 允许拒单、一单多派、合单配送 |
| 输入 | 预计算的分数矩阵（成本）与骑手接单概率矩阵 |
| 目标 A | 最大化接单数量 |
| 目标 B | 最小化总分数（系统成本） |
| 时限 | 10 秒内返回 |

## 算法架构

采用**三阶段分层调度**策略，按剩余时间预算动态分配算力：

```
Phase 1 (≤20% 预算)  贪心策略
  ├── ratio 模式：按 收益×概率/成本 性价比排序
  └── score 模式：按全局最低成本排序（baseline）

Phase 2 (≤50% 预算)  合单贪心
  ├── generate_combinations() 生成可行合单订单组合
  ├── 约束：距离阈值 + 时间窗重叠 + 骑手运力上限
  └── 合单成本估算：枚举最优取送顺序 × 隐含成本率

Phase 3 (剩余时间)    ILS 迭代局部搜索
  ├── 5 种邻域操作：Swap / Reassign / Merge-Split / Reject-Flip / Replace-Group
  ├── 回滚模式（Rollback Pattern）：原地修改 + 操作日志逆序恢复
  └── 早停：连续 300~500 轮无改进
```

### ILS 回滚模式

避免 `deepcopy` 开销，每次邻域操作仅记录被修改字段的旧值：

```python
# 原地修改 + 记录日志
log.append({"t": "assign", "i": idx, "old": old_assignment})
sol.assignments[idx] = new_assignment  # 直接修改

# 若不接受 → 逆序回滚
for record in reversed(log):
    sol.assignments[record["i"]] = record["old"]
```

### 合单成本估算

基于真实路径距离而非简单线性模型：

1. 从 `score_matrix` 推算出骑手的隐含成本率（元/km）
2. 对双订单场景枚举 4 条取送路线，取最短距离
3. 合单成本 = 最短距离 × 成本率，并设上界保护 ≤ 独立配送成本之和

## 综合评价函数 (Fitness)

```
fitness =   α × accept_rate          ← 基础分：接单越多越好
          - β × norm_cost            ← 成本惩罚：成本越低越好
          + γ × merge_bonus          ← 合单奖励：合单率超阈值时加分
          - δ × rejection_penalty    ← 拒单惩罚：接单率低于阈值时扣分
```

四项独立相加，互不耦合。权重可通过类属性调整以适应不同业务场景：

| 场景 | α | β | γ | δ |
|---|---|---|---|---|
| 用户增长优先 | 2.0 | 1.0 | 0.2 | 2.0 |
| 盈利优先 | 0.5 | 2.0 | 0.1 | 0.5 |
| 平衡（默认） | 1.0 | 2.0 | 0.15 | 1.5 |

## 快速开始

### auto_solver.py（通用矩阵接口）

```python
from auto_solver import *

# 构造数据
orders = [Order(...) for _ in range(n_orders)]
riders = [Rider(...) for _ in range(n_riders)]
score_matrix = np.random.uniform(10, 200, (n_riders, n_orders))
prob_matrix = np.clip(np.random.normal(0.6, 0.2, (n_riders, n_orders)), 0.05, 0.95)

# 求解
solution, solver = solve_from_matrices(orders, riders, score_matrix, prob_matrix,
                                        time_budget_ms=10_000)
print(solver.summary())
print(f"接单量: {solution.num_accepted}, 总分数: {solution.total_score:.2f}")
```

### adapted_solver.py（比赛 TSV 接口）

```python
from adapted_solver import solve

with open("data.txt", "r") as f:
    input_text = f.read()

# input_text: tab-separated, header = "task_id_list\tcourier_id\ttotal_score\twillingness"
output = solve(input_text, time_budget_ms=9_500)
# output: [(task_id_list_str, [courier_id, ...]), ...]
```

## 关键设计决策

| 决策 | 说明 |
|---|---|
| 回滚模式替代 deepcopy | ILS 迭代中仅 deepcopy 发现更优解时，其余全程原地修改 + 日志回滚 |
| Pareto 存档 | 多目标优化维护非支配解集，最终按理想点距离选取 |
| 骑手/任务唯一性校验 | 所有邻域操作均检查骑手占用，最终解经 `_validate()` 校验 |
| 双策略初始解 | 同时运行 ratio 贪心和 score 贪心，选 fitness 更高者作为 ILS 起点 |

## 依赖

- Python 3.10+
- NumPy
