"""
外卖配送订单分配 —— AutoSolver 自主求解器
============================================
核心目标：
  目标A — 最大化接单数量
  目标B — 最小化总分数（最大化系统收益）
约束与特性：
  - 允许拒单、一单多派（抢单模式）、合单配送
  - 有预计算的"分数矩阵"和"骑手接单概率"预测
  - 运行时限 10 秒

算法组合策略（由快到精，按剩余时间分层调度）：
  Phase 1 — 贪心（毫秒级，快速填充基线解）
  Phase 2 — 最小费用流 / 合单贪心（秒级，提升品质）
  Phase 3 — 迭代局部搜索（用剩余时间精修）
"""

from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np


# ============================================================================
# 数据类定义
# ============================================================================


@dataclass
class Order:
    """订单数据结构（字段脱敏友好，仅保留算法必需字段）。"""

    order_id: int
    pickup_loc: Tuple[float, float]  # 取货坐标 (lat, lng)
    delivery_loc: Tuple[float, float]  # 送货坐标 (lat, lng)
    time_window: Tuple[float, float]  # 时间窗 (最早, 最晚)，单位分钟
    revenue: float  # 订单收益（可视为优先级权重）
    volume: float = 1.0  # 订单体积 / 重量（影响合单判断）


@dataclass
class Rider:
    """骑手数据结构。"""

    rider_id: int
    current_loc: Tuple[float, float]  # 当前位置
    max_capacity: float  # 最大运力（能同时携带的订单体积上限）
    max_orders: int  # 最大同时配送订单数
    available: bool = True  # 是否可接单


@dataclass
class Assignment:
    """
    一个指派单元。
    表示：将订单 order_id 指派给骑手 rider_id，附带该指派对应的 cost 和 accept_prob。
    """

    order_id: int
    rider_id: int
    cost: float  # 该指派对应的分数（越低越好）
    accept_prob: float  # 骑手接单概率 [0, 1]


@dataclass
class Solution:
    """
    一次完整的分配方案。

    assignments   — 所有指派的列表（含一单多派产生的多条记录）
    rejected       — 被拒绝的订单 ID 集合
    merged_groups  — 合单组，每个元素是 (主骑手ID, [order_id, ...])
    """

    assignments: List[Assignment] = field(default_factory=list)
    rejected: set = field(default_factory=set)
    merged_groups: List[Tuple[int, List[int]]] = field(default_factory=list)

    # ---------- 缓存评估结果（由 evaluate_solution 填充）----------
    num_accepted: int = 0  # 预期接单数
    total_score: float = float("inf")  # 总分数（成本）


# ============================================================================
# 辅助工具函数
# ============================================================================


def haversine_distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """
    计算两个 (lat, lng) 之间的球面距离（km）。
    如果数据已脱敏为欧式坐标，直接替换为 np.linalg.norm 。
    """
    lat1, lng1 = math.radians(a[0]), math.radians(a[1])
    lat2, lng2 = math.radians(b[0]), math.radians(b[1])
    dlat, dlng = lat2 - lat1, lng2 - lng1
    a_val = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2) ** 2
    )
    return 6371.0 * 2.0 * math.atan2(math.sqrt(a_val), math.sqrt(1 - a_val))


def time_window_overlap(
    tw1: Tuple[float, float], tw2: Tuple[float, float]
) -> bool:
    """
    判断两个时间窗是否有交集。
    用于合单约束：两个订单时间窗必须存在重合才能考虑合单。
    """
    return tw1[0] <= tw2[1] and tw2[0] <= tw1[1]


def compute_overlap_ratio(
    tw1: Tuple[float, float], tw2: Tuple[float, float]
) -> float:
    """
    计算两个时间窗的重叠比例（0~1）。
    值越大说明时间契合度越高，合单越合理。
    """
    overlap_start = max(tw1[0], tw2[0])
    overlap_end = min(tw1[1], tw2[1])
    if overlap_start >= overlap_end:
        return 0.0
    overlap_len = overlap_end - overlap_start
    len1 = tw1[1] - tw1[0] or 1.0
    len2 = tw2[1] - tw2[0] or 1.0
    return overlap_len / min(len1, len2)


# ============================================================================
# AutoSolver 主类
# ============================================================================


class AutoSolver:
    """
    自主探索-评估-迭代的求解器。

    设计哲学（三层架构）：
      Layer 1 — 策略层：根据数据特征自动选择/切换策略
      Layer 2 — 求解器层：贪心、合单贪心、ILS 三种求解器
      Layer 3 — 评估层：多目标评估 + Pareto 存档

    使用方式:
        solver = AutoSolver(orders, riders, score_matrix, prob_matrix)
        best_solution = solver.solve(time_budget_ms=10_000)

    Parameters
    ----------
    orders : List[Order]
        订单列表。
    riders : List[Rider]
        骑手列表。
    score_matrix : np.ndarray, shape (n_riders, n_orders)
        预计算的分数矩阵，score_matrix[i][j] 表示骑手 i 配送订单 j 的成本/分数。
        如果订单 j 被分配给多个骑手（一单多派），取最小值或按期望计算。
    prob_matrix : np.ndarray, shape (n_riders, n_orders)
        预计算的接单概率矩阵，prob_matrix[i][j] ∈ [0, 1]。
    distance_cache : np.ndarray or None, shape (n_orders, n_orders)
        预计算的订单间距离矩阵（用于合单约束判断）。若为 None 则按订单坐标在线计算。
    """

    # ---------- 可调超参数 ----------
    DISTANCE_THRESHOLD_KM: float = 3.0  # 合单距离阈值
    MAX_MERGE_SIZE: int = 3  # 合单组最大订单数
    MAX_DISPATCH_PER_ORDER: int = 3  # 一单多派时最多同时派给几位骑手
    DEFAULT_TIME_BUDGET_MS: int = 10_000  # 默认 10 秒时间预算

    # 贪心策略的超参 —— 分数阈值（低于此值视为"值得派送"）
    SCORE_THRESHOLD_LOW: float = 50.0  # 激进阈值
    SCORE_THRESHOLD_HIGH: float = 200.0  # 保守阈值（回退时使用）

    # ========== fitness 函数超参数 ==========
    # 四大组件权重（所有项均已归一化到 0~1 量级，权重直接表示相对重要性）
    ALPHA: float = 1.0   # 基础分权重 —— 接单量（越高越重视"尽量接单"）
    BETA: float = 1.0    # 成本惩罚权重 —— 归一化总分数（越高越重视"降低成本"）
    GAMMA: float = 0.3   # 合单奖励权重（越高越鼓励合单配送）
    DELTA: float = 1.5   # 拒单惩罚权重（越高越严厉惩罚低接单率方案）

    # 阈值参数
    ACCEPT_RATE_FLOOR: float = 0.80    # 接单率下限（低于此值触发拒单惩罚）
    MERGE_RATE_FLOOR: float = 0.15     # 合单率下限（超过此值触发合单奖励）
    MERGE_REWARD_STRENGTH: float = 0.5 # 合单奖励强度（每超过阈值 1% 的奖励幅度）

    def __init__(
        self,
        orders: List[Order],
        riders: List[Rider],
        score_matrix: np.ndarray,
        prob_matrix: np.ndarray,
        distance_cache: Optional[np.ndarray] = None,
    ):
        self.orders = orders
        self.riders = riders
        self.score_matrix = score_matrix
        self.prob_matrix = prob_matrix
        self.distance_cache = distance_cache
        self.n_orders = len(orders)
        self.n_riders = len(riders)

        # ---------- 运行时状态 ----------
        self.start_time: float = 0.0  # solve() 调用时刻
        self.time_budget_ms: int = self.DEFAULT_TIME_BUDGET_MS
        self.pareto_archive: List[Solution] = []  # Pareto 前沿存档
        self.strategy_history: List[Dict] = []  # 策略执行历史记录

        # ---------- 预处理 ----------
        self._precompute_order_priority()
        self._precompute_merge_candidates()

    # ========================================================================
    # 预处理层
    # ========================================================================

    def _precompute_order_priority(self) -> None:
        """
        计算每个订单的综合优先级分。
        优先级 = revenue × (1 + 平均接单概率)，目的是优先处理高价值+高可接率的订单。
        """
        avg_probs = self.prob_matrix.mean(axis=0)  # 每个订单的平均接单概率
        min_costs = self.score_matrix.min(axis=0)  # 每个订单的最低配送成本
        # 防止除零
        min_costs = np.where(min_costs == 0, 1e-6, min_costs)

        priorities = []
        for j in range(self.n_orders):
            rev = self.orders[j].revenue
            p = avg_probs[j]
            c = min_costs[j]
            # 核心公式：性价比 = 收益 × (1+概率) / 成本
            priority = rev * (1.0 + p) / c
            priorities.append(priority)
        self.order_priority = np.array(priorities)
        # 按优先级降序排列的订单索引
        self.order_indices_by_priority = np.argsort(-self.order_priority)

    def _precompute_merge_candidates(self) -> None:
        """
        预计算所有可行的"合单候选对"。
        合单约束：
          1. 两个订单取送货点之间的距离不超过阈值
          2. 时间窗存在重叠
          3. 合并后总体积不超过骑手最大运力

        输出: self.merge_candidates — 元素为 (order_i, order_j, affinity_score) 的列表
        """
        self.merge_candidates: List[Tuple[int, int, float]] = []

        # 找到骑手最大运力（用于全局筛选）
        max_rider_capacity = max(r.max_capacity for r in self.riders)

        for i in range(self.n_orders):
            oi = self.orders[i]
            for j in range(i + 1, self.n_orders):
                oj = self.orders[j]

                # 体积约束：合单后体积不能超过最大运力
                if oi.volume + oj.volume > max_rider_capacity:
                    continue

                # 时间窗约束
                if not time_window_overlap(oi.time_window, oj.time_window):
                    continue

                # 距离约束
                if self.distance_cache is not None:
                    dist = self.distance_cache[i][j]
                else:
                    dist = min(
                        haversine_distance(oi.pickup_loc, oj.pickup_loc),
                        haversine_distance(oi.delivery_loc, oj.delivery_loc),
                    )

                if dist > self.DISTANCE_THRESHOLD_KM:
                    continue

                # 亲合度分：距离越近、时间重叠越多，亲合度越高
                overlap = compute_overlap_ratio(oi.time_window, oj.time_window)
                affinity = overlap / (dist + 1e-3)
                self.merge_candidates.append((i, j, affinity))

    # ========================================================================
    # 主入口
    # ========================================================================

    def solve(self, time_budget_ms: int = DEFAULT_TIME_BUDGET_MS) -> Solution:
        """
        主入口：在给定时间预算内，自主探索策略并返回最优解。

        执行流程（时间预算分层）：
          Phase 1 (≤20% 预算)  → 贪心策略（含阈值切换）
          Phase 2 (≤50% 预算)  → 合单贪心 / MCMF 代理
          Phase 3 (剩余时间)   → ILS 迭代局部搜索精修

        Parameters
        ----------
        time_budget_ms : int
            运行时间预算（毫秒），默认 10_000。

        Returns
        -------
        Solution
            Pareto 前沿中选出的最优解。
        """
        self.start_time = time.perf_counter()
        self.time_budget_ms = time_budget_ms
        self.pareto_archive.clear()
        self.strategy_history.clear()

        # ---------- Phase 1: 贪心基线 ----------
        sol_greedy = self._solve_greedy(score_threshold=self.SCORE_THRESHOLD_LOW)
        self._add_to_pareto_archive(sol_greedy)
        self.strategy_history.append(
            {"phase": 1, "strategy": "greedy_low_threshold", "num_accepted": sol_greedy.num_accepted}
        )

        # 检查：如果贪心效果不佳（接单率 < 30%），切换阈值再试
        if sol_greedy.num_accepted < 0.3 * self.n_orders:
            sol_greedy_high = self._solve_greedy(
                score_threshold=self.SCORE_THRESHOLD_HIGH
            )
            self._add_to_pareto_archive(sol_greedy_high)
            self.strategy_history.append(
                {"phase": 1, "strategy": "greedy_high_threshold", "num_accepted": sol_greedy_high.num_accepted}
            )

        # 如果时间已耗尽，直接返回当前最优
        if self._is_timeout(phase_ratio=0.20):
            return self._select_from_pareto_archive()

        # ---------- Phase 2: 合单贪心 ----------
        sol_merged = self._solve_merged_greedy()
        self._add_to_pareto_archive(sol_merged)
        self.strategy_history.append(
            {"phase": 2, "strategy": "merged_greedy", "num_accepted": sol_merged.num_accepted}
        )

        if self._is_timeout(phase_ratio=0.50):
            return self._select_from_pareto_archive()

        # ---------- Phase 3: ILS 精修（使用剩余时间） ----------
        initial_for_ils = self._get_best_so_far()
        # 清理初始解中不一致的合单组（防御性措施）
        self._cleanup_merged_groups(initial_for_ils)
        sol_ils = self._solve_ils(initial_for_ils)
        self._add_to_pareto_archive(sol_ils)
        self.strategy_history.append(
            {"phase": 3, "strategy": "ils", "num_accepted": sol_ils.num_accepted}
        )

        return self._select_from_pareto_archive()

    # ========================================================================
    # 合单组合生成
    # ========================================================================

    def generate_combinations(
        self,
        distance_threshold_km: Optional[float] = None,
        time_overlap_min: float = 0.3,
    ) -> List[List[int]]:
        """
        生成可行的订单合单组合。

        业务逻辑：
          合单配送是指将多个空间邻近、时间窗重叠的订单合并，交由同一位骑手配送。
          这能减少总行驶里程，从而降低总分数（成本）。

        约束条件（通过接口参数注入）：
          - 距离阈值：合单组内任意两订单取/送货点距离不超过阈值
          - 时间窗重叠：全局阈值，避免时间过紧导致超时
          - 体积上限：不超过骑手最大运力
          - 数量上限：MAX_MERGE_SIZE（默认 3 单）

        Parameters
        ----------
        distance_threshold_km : float or None
            距离阈值。若为 None 则使用默认值 DISTANCE_THRESHOLD_KM。
        time_overlap_min : float
            时间窗最小重叠比例 [0, 1]。

        Returns
        -------
        List[List[int]]
            每个元素是一个可合单的订单 ID 列表（长度 2 ~ MAX_MERGE_SIZE）。
        """
        threshold = distance_threshold_km or self.DISTANCE_THRESHOLD_KM
        max_capacity = max(r.max_capacity for r in self.riders)

        # 第 1 步：从预计算的候选对出发
        valid_pairs: List[Tuple[int, int]] = []
        for i, j, aff in self.merge_candidates:
            # 检查时间重叠比例
            tw_i = self.orders[i].time_window
            tw_j = self.orders[j].time_window
            if compute_overlap_ratio(tw_i, tw_j) < time_overlap_min:
                continue
            valid_pairs.append((i, j))

        # 第 2 步：构建邻接图，用贪心扩展生成 K-团（K ≤ MAX_MERGE_SIZE）
        adjacency = {i: set() for i in range(self.n_orders)}
        for i, j in valid_pairs:
            adjacency[i].add(j)
            adjacency[j].add(i)

        used = [False] * self.n_orders
        all_groups: List[List[int]] = []

        for seed in range(self.n_orders):
            if used[seed] or not adjacency[seed]:
                continue

            group = [seed]
            for neighbor in sorted(
                adjacency[seed],
                key=lambda x: -self._pair_affinity(seed, x),  # 按亲合度降序
            ):
                if used[neighbor]:
                    continue
                if len(group) >= self.MAX_MERGE_SIZE:
                    break

                # 检查 neighbor 是否与 group 中所有已有订单兼容
                compatible = all(
                    neighbor in adjacency[m] for m in group
                )
                if not compatible:
                    continue

                # 检查体积约束
                total_vol = sum(self.orders[g].volume for g in group) + self.orders[
                    neighbor
                ].volume
                if total_vol > max_capacity:
                    continue

                # 全局时间窗重叠检查
                tw_all = self.orders[neighbor].time_window
                ok_time = all(
                    compute_overlap_ratio(
                        self.orders[g].time_window, tw_all
                    )
                    >= time_overlap_min
                    for g in group
                )
                if not ok_time:
                    continue

                group.append(neighbor)

            if len(group) >= 2:
                for m in group:
                    used[m] = True
                all_groups.append(group)

        return all_groups

    def _pair_affinity(self, i: int, j: int) -> float:
        """返回两个订单之间的合单亲合度分，用于排序。"""
        tw_i = self.orders[i].time_window
        tw_j = self.orders[j].time_window
        overlap = compute_overlap_ratio(tw_i, tw_j)

        if self.distance_cache is not None:
            dist = self.distance_cache[i][j]
        else:
            dist = haversine_distance(
                self.orders[i].pickup_loc, self.orders[j].pickup_loc
            )
        return overlap / (dist + 1e-3)

    # ========================================================================
    # 评估函数
    # ========================================================================

    def evaluate_solution(self, solution: Solution) -> Tuple[int, float]:
        """
        评估一个分配方案，返回 (预期接单量, 总分数)。

        接单量计算逻辑：
          对于一单多派场景，一个订单可能被指派给多位骑手。
          假设骑手 i 以概率 p_i 接单，且各骑手独立，则：
              订单被接起的概率 = 1 - Π(1 - p_i)
          预期接单量 = Σ 订单被接起的概率。

        总分数计算逻辑：
          - 如果骑手的指派被接起（以概率加权），取该骑手对应的成本。
          - 使用期望成本：Σ p_i × cost_i / Σ p_i（概率加权平均成本）。
          - 如果订单无人指派或已拒绝，不计入成本。

        Parameters
        ----------
        solution : Solution
            待评估的分配方案。

        Returns
        -------
        (int, float)
            (num_accepted, total_score)
        """
        # 按订单聚合所有指派
        order_assignments: Dict[int, List[Assignment]] = {j: [] for j in range(self.n_orders)}
        for a in solution.assignments:
            order_assignments[a.order_id].append(a)

        total_accepted = 0.0
        total_cost = 0.0

        for j in range(self.n_orders):
            # 已拒单不计
            if j in solution.rejected:
                continue

            assigns = order_assignments[j]
            if not assigns:
                continue

            # 订单被接起的概率（多个骑手独立抢单）
            prob_fail = 1.0
            prob_sum = 0.0
            cost_weighted = 0.0

            for a in assigns:
                prob_fail *= 1.0 - a.accept_prob
                prob_sum += a.accept_prob
                cost_weighted += a.accept_prob * a.cost

            prob_accepted = 1.0 - prob_fail
            total_accepted += prob_accepted

            if prob_sum > 0:
                # 按概率加权的期望成本
                expected_cost = cost_weighted / prob_sum
                # 只有被接起时才产生成本
                total_cost += prob_accepted * expected_cost

        # 处理合单组：用合单成本替换组内各订单的独立配送成本
        processed_orders: set = set()
        for rider_id, group in solution.merged_groups:
            # 跳过重复合单（同一个订单只能属于一个合单组）
            if any((rider_id, oj) in processed_orders for oj in group):
                continue
            merge_cost = self._estimate_merge_cost(rider_id, group)
            for oj in group:
                assigns = order_assignments[oj]
                for a in assigns:
                    if a.rider_id == rider_id:
                        prob = a.accept_prob
                        total_cost -= prob * a.cost  # 撤销独立成本
                        total_cost += prob * (merge_cost / len(group))  # 加上分摊成本
                        processed_orders.add((rider_id, oj))

        # 接单量向上取整（因为计数期望接近整数）
        num_accepted = int(round(total_accepted))
        solution.num_accepted = num_accepted
        solution.total_score = total_cost
        return num_accepted, total_cost

    def _estimate_merge_cost(self, rider_id: int, group: List[int]) -> float:
        """
        基于真实路径距离估算合单配送成本。

        核心思路：
          对每个订单 j，从 score_matrix 已知骑手 i 单独配送的成本 C_ij。
          同时可计算出单独配送的几何距离 D_ij = |rider→pu| + |pu→del|。
          由此得到该骑手的"隐含成本率": rate = C_ij / D_ij（元/km）。

          合单时，枚举可行的取送顺序（先取完所有货，再依次送达），
          计算合单路径总距离 D_merged，乘以平均成本率得到合单成本。

        双订单场景（group 长度 = 2）：
          路线枚举 4 种取送顺序:
            ① rider → A_pu → B_pu → A_del → B_del
            ② rider → A_pu → B_pu → B_del → A_del  (用户指定逻辑)
            ③ rider → B_pu → A_pu → A_del → B_del
            ④ rider → B_pu → A_pu → B_del → A_del
          取最短距离作为合单距离。

        多订单场景（group 长度 ≥ 3）：
          使用最近邻贪心 TSP 近似（先取后送约束）。

        返回值量纲与 score_matrix 一致，可直接比较。
        """
        rider_loc = self.riders[rider_id].current_loc
        group_size = len(group)

        # ---------- 辅助函数：计算两点距离 ----------
        def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
            if self.distance_cache is not None:
                # distance_cache 是订单间距离矩阵，不适用于骑手坐标
                # 仅在两点都是订单索引时可用
                pass
            return haversine_distance(a, b)

        # ---------- 第 1 步：计算每个订单的隐含成本率 ----------
        individual_costs = []
        individual_dists = []
        for j in group:
            o = self.orders[j]
            cost = self.score_matrix[rider_id][j]
            # 单独配送距离 = 骑手到取货点 + 取货点到送货点
            dist_val = _dist(rider_loc, o.pickup_loc) + _dist(o.pickup_loc, o.delivery_loc)
            if dist_val < 1e-6:
                dist_val = 1e-6
            individual_costs.append(cost)
            individual_dists.append(dist_val)

        # 平均成本率（元 / km）
        avg_cost_rate = sum(individual_costs) / (sum(individual_dists) + 1e-6)

        # ---------- 第 2 步：枚举合单路径，取最短距离 ----------
        if group_size == 2:
            merged_dist = self._best_merge_distance_2(
                rider_loc,
                self.orders[group[0]],
                self.orders[group[1]],
            )
        else:
            merged_dist = self._best_merge_distance_n(
                rider_loc,
                [self.orders[j] for j in group],
            )

        # ---------- 第 3 步：距离 → 成本，并设上界保护 ----------
        merged_cost = avg_cost_rate * merged_dist

        # 合单不应比单独配送更差（若路径更差，说明这两个订单不应合单）
        sum_individual = sum(individual_costs)
        if merged_cost > sum_individual:
            merged_cost = sum_individual

        return merged_cost

    def _best_merge_distance_2(
        self,
        rider_loc: Tuple[float, float],
        oa: Order,
        ob: Order,
    ) -> float:
        """
        双订单合单：枚举 4 种"先全部取货、再全部送货"的访问顺序，
        返回最短路径总距离（km）。

        4 条候选路线：
          ① rider → A_pu → B_pu → A_del → B_del
          ② rider → A_pu → B_pu → B_del → A_del
          ③ rider → B_pu → A_pu → A_del → B_del
          ④ rider → B_pu → A_pu → B_del → A_del
        """
        A_pu, A_del = oa.pickup_loc, oa.delivery_loc
        B_pu, B_del = ob.pickup_loc, ob.delivery_loc

        def _d(a, b):
            return haversine_distance(a, b)

        routes = [
            _d(rider_loc, A_pu) + _d(A_pu, B_pu) + _d(B_pu, A_del) + _d(A_del, B_del),
            _d(rider_loc, A_pu) + _d(A_pu, B_pu) + _d(B_pu, B_del) + _d(B_del, A_del),
            _d(rider_loc, B_pu) + _d(B_pu, A_pu) + _d(A_pu, A_del) + _d(A_del, B_del),
            _d(rider_loc, B_pu) + _d(B_pu, A_pu) + _d(A_pu, B_del) + _d(B_del, A_del),
        ]
        return min(routes)

    def _best_merge_distance_n(
        self,
        rider_loc: Tuple[float, float],
        orders: List[Order],
    ) -> float:
        """
        多订单（≥3）合单路径：最近邻贪心 TSP 近似。

        约束：必须先取完所有货，再依次送达（pickup-first, deliver-after）。
              取货阶段和送货阶段各自使用最近邻贪心。
        返回近似最短路径总距离（km）。
        """
        n = len(orders)

        # ---- 取货阶段：从骑手位置出发，每次去最近的未取订单取货 ----
        pickup_points = [o.pickup_loc for o in orders]
        visited = [False] * n
        current = rider_loc
        pickup_dist = 0.0

        for _ in range(n):
            # 找最近的未访问取货点
            best_idx = -1
            best_d = float("inf")
            for idx in range(n):
                if not visited[idx]:
                    d = haversine_distance(current, pickup_points[idx])
                    if d < best_d:
                        best_d = d
                        best_idx = idx
            pickup_dist += best_d
            current = pickup_points[best_idx]
            visited[best_idx] = True

        # ---- 送货阶段：从最后一个取货点出发，每次去最近的未送订单送货 ----
        delivery_points = [o.delivery_loc for o in orders]
        visited = [False] * n
        delivery_dist = 0.0

        for _ in range(n):
            best_idx = -1
            best_d = float("inf")
            for idx in range(n):
                if not visited[idx]:
                    d = haversine_distance(current, delivery_points[idx])
                    if d < best_d:
                        best_d = d
                        best_idx = idx
            delivery_dist += best_d
            current = delivery_points[best_idx]
            visited[best_idx] = True

        return pickup_dist + delivery_dist

    # ========================================================================
    # 策略一：基于分数阈值的贪心
    # ========================================================================

    def _solve_greedy(self, score_threshold: float = 50.0) -> Solution:
        """
        基于分数阈值的贪心策略。

        核心思想：
          1. 按订单优先级（收益/成本比）降序处理每个订单。
          2. 对每个订单，选择满足 cost < threshold 且 accept_prob 最高的骑手。
          3. 一单多派：最多同时派给 MAX_DISPATCH_PER_ORDER 位骑手。
          4. 若无骑手满足阈值，该订单进入"拒绝候选"。

        Parameters
        ----------
        score_threshold : float
            分数阈值。低于此值的 (骑手, 订单) 对才被考虑。
            较低的阈值 → 更保守（只接"好"单）→ 接单量可能低、成本低。
            较高的阈值 → 更激进（尽量接单）→ 接单量高、成本可能高。

        Returns
        -------
        Solution
        """
        sol = Solution()
        rider_load: Dict[int, int] = {r.rider_id: 0 for r in self.riders}  # 骑手当前接单数

        for j in self.order_indices_by_priority:
            # 找出所有满足分数阈值且骑手未超载的指派候选
            candidates: List[Tuple[int, float, float]] = []  # (rider_id, cost, prob)
            for i, rider in enumerate(self.riders):
                cost = self.score_matrix[i][j]
                prob = self.prob_matrix[i][j]
                if cost <= score_threshold and rider_load[rider.rider_id] < rider.max_orders:
                    candidates.append((rider.rider_id, cost, prob))

            if not candidates:
                sol.rejected.add(j)
                continue

            # 按 概率/成本 比降序排序，取前 K 个（一单多派）
            candidates.sort(key=lambda x: x[2] / (x[1] + 1e-6), reverse=True)
            top_k = candidates[: self.MAX_DISPATCH_PER_ORDER]

            for rid, cost, prob in top_k:
                sol.assignments.append(
                    Assignment(order_id=j, rider_id=rid, cost=cost, accept_prob=prob)
                )
                rider_load[rid] += 1

        self.evaluate_solution(sol)
        return sol

    # ========================================================================
    # 策略二：基于接单概率的合单贪心
    # ========================================================================

    def _solve_merged_greedy(self) -> Solution:
        """
        合单贪心策略。

        流程:
          1. 调用 generate_combinations 生成所有可行的合单组合。
          2. 按合单亲合度降序处理每个组合。
          3. 对每个合单组，寻找最优骑手，将整组订单统一指派。
          4. 剩余未合单的订单，回退到贪心策略处理。
          5. 仍未分配的订单 → 拒绝。

        合单的好处：
          - 合并后配送成本可能低于独立配送之和（路径优化）。
          - 但要求骑手有足够的运力。

        Returns
        -------
        Solution
        """
        sol = Solution()

        # 生成合单组合（使用较宽松的时间重叠阈值，尽量多探索）
        merge_groups = self.generate_combinations(
            distance_threshold_km=self.DISTANCE_THRESHOLD_KM,
            time_overlap_min=0.2,
        )

        assigned_orders: set = set()
        rider_load: Dict[int, int] = {r.rider_id: 0 for r in self.riders}

        # 第 1 步：处理合单组
        for group in merge_groups:
            if any(o in assigned_orders for o in group):
                continue  # 部分订单已被处理，跳过
            if len(group) < 2:
                continue

            # 为合单组寻找最优骑手
            best_rider = self._find_best_rider_for_group(
                group, rider_load
            )
            if best_rider is None:
                continue

            rid, merged_cost = best_rider
            sol.merged_groups.append((rid, group))

            # 为组内每个订单创建指派
            for oj in group:
                # 使用分摊成本（简化处理）
                cost_share = merged_cost / len(group)
                prob = self.prob_matrix[rid][oj]
                sol.assignments.append(
                    Assignment(order_id=oj, rider_id=rid, cost=cost_share, accept_prob=prob)
                )
                rider_load[rid] += 1
                assigned_orders.add(oj)

        # 第 2 步：处理剩余未合单订单（回退到贪心）
        for j in self.order_indices_by_priority:
            if j in assigned_orders or j in sol.rejected:
                continue

            candidates = []
            for i, rider in enumerate(self.riders):
                if rider_load[rider.rider_id] >= rider.max_orders:
                    continue
                cost = self.score_matrix[i][j]
                prob = self.prob_matrix[i][j]
                candidates.append((rider.rider_id, cost, prob))

            if not candidates:
                sol.rejected.add(j)
                continue

            candidates.sort(key=lambda x: x[2] / (x[1] + 1e-6), reverse=True)
            for rid, cost, prob in candidates[: self.MAX_DISPATCH_PER_ORDER]:
                sol.assignments.append(
                    Assignment(order_id=j, rider_id=rid, cost=cost, accept_prob=prob)
                )
                rider_load[rid] += 1

        self.evaluate_solution(sol)
        return sol

    def _find_best_rider_for_group(
        self, group: List[int], rider_load: Dict[int, int]
    ) -> Optional[Tuple[int, float]]:
        """
        为合单组寻找最优骑手。

        评估标准：
          - 平均接单概率 × 收益 / 合单成本 最大化
          - 骑手运力足够承载整组合单

        Returns
        -------
        (rider_id, merged_cost) or None
        """
        best_score = -float("inf")
        best_choice = None

        total_volume = sum(self.orders[j].volume for j in group)

        for i, rider in enumerate(self.riders):
            # 运力检查
            if rider_load[rider.rider_id] + len(group) > rider.max_orders:
                continue
            if total_volume > rider.max_capacity:
                continue

            # 计算合单成本
            merged_cost = self._estimate_merge_cost(rider.rider_id, group)

            # 计算综合评分
            avg_prob = np.mean([self.prob_matrix[i][j] for j in group])
            avg_revenue = np.mean([self.orders[j].revenue for j in group])
            score = avg_prob * avg_revenue / (merged_cost + 1e-6)

            if score > best_score:
                best_score = score
                best_choice = (rider.rider_id, merged_cost)

        return best_choice

    # ========================================================================
    # 策略三：迭代局部搜索 (ILS)
    # ========================================================================

    def _solve_ils(self, initial_solution: Solution) -> Solution:
        """
        迭代局部搜索（ILS —— Iterated Local Search）。

        在初始解的基础上，通过以下邻域操作反复扰动和局部搜索：
          - Swap: 交换两个订单的指派骑手
          - Reassign: 改变某订单的派发骑手集合
          - Merge: 将某骑手的两个独立订单改为合单
          - Split: 将一个合单组拆分为独立配送
          - Reject/Unreject: 翻转某订单的拒绝状态

        使用改进的 Metropolis 准则（模拟退火简化版）：
          - 严格支配（两个目标都更好）→ 必接受
          - 部分改善 → 以一定概率接受

        剩余时间耗尽时立即中断并返回当前最优。

        Parameters
        ----------
        initial_solution : Solution
            初始解（来自 Phase 1 或 Phase 2）。

        Returns
        -------
        Solution
            精修后的最优解。
        """
        # 只做两次 deepcopy：初始解 + 当前最优（改进时才复制）
        sol = copy.deepcopy(initial_solution)
        self.evaluate_solution(sol)
        current_score = self._fitness_from_solution(sol)

        best = copy.deepcopy(sol)
        best_score = current_score

        iteration = 0
        no_improve = 0

        while not self._is_timeout(phase_ratio=0.95):
            iteration += 1

            # ---- 自适应温度（随迭代衰减）----
            temperature = max(0.01, 1.0 - iteration / 5000.0)

            # ---- 随机选择邻域操作（原地修改 + 记录回滚日志）----
            op = random.choice(["swap", "reassign", "reject_flip", "merge", "split"])
            change_log: List[dict] = []

            applied = self._apply_neighbor(sol, op, change_log)
            if not applied:
                # 邻域操作不合法（如没有可交换的指派）→ 跳过本轮
                continue

            # ---- 评估修改后的当前解 ----
            self.evaluate_solution(sol)
            candidate_score = self._fitness_from_solution(sol)

            # ---- 接受判断 ----
            if candidate_score > current_score:
                # 更好 → 必接受（保留原地修改）
                current_score = candidate_score
                no_improve = 0
            else:
                # 更差 → 以概率接受（模拟退火）
                delta = candidate_score - current_score  # 负值
                accept_prob = math.exp(delta / (temperature * abs(current_score) + 1e-6))
                if random.random() < accept_prob:
                    current_score = candidate_score
                else:
                    # 拒绝 → 回滚到操作前状态
                    self._rollback(sol, change_log)
                    # current_score 不变（sol 已恢复）
                no_improve += 1

            # ---- 更新全局最优（仅在改进时 deepcopy）----
            if candidate_score > best_score:
                best = copy.deepcopy(sol)
                best_score = candidate_score
                no_improve = 0
                self._add_to_pareto_archive(sol)

            # ---- 定期清理合单组 ----
            if iteration % 20 == 0:
                self._cleanup_merged_groups(sol)

            # ---- 早停：连续 500 轮无改进 ----
            if no_improve > 500:
                break

        return best

    # ---- 统一调度：邻域操作 → 原地修改 + 记录日志 ----

    def _apply_neighbor(self, sol: Solution, op: str, log: List[dict]) -> bool:
        """
        在 sol 上原地执行邻域操作，并将撤销信息追加到 log。

        返回值: True 表示操作成功执行，False 表示操作不合法（未产生任何修改）。
        """
        if op == "swap" and len(sol.assignments) >= 2:
            return self._neighbor_swap(sol, log)
        elif op == "reassign" and sol.assignments:
            return self._neighbor_reassign(sol, log)
        elif op == "reject_flip":
            return self._neighbor_reject_flip(sol, log)
        elif op == "merge" and len(sol.assignments) >= 2:
            return self._neighbor_merge(sol, log)
        elif op == "split" and sol.merged_groups:
            return self._neighbor_split(sol, log)
        return False

    def _rollback(self, sol: Solution, log: List[dict]) -> None:
        """
        按 log 的逆序撤销所有修改，将 sol 恢复到操作前状态。

        日志记录类型：
          {"t": "assign",    "i": idx,      "old": Assignment}     — 原地替换单个指派
          {"t": "append",    "count": n}                           — 删除末尾 n 个指派
          {"t": "reject_del","order_id": j}                        — 把 j 加回 rejected
          {"t": "reject_add","order_id": j, "old": [Assignment]}   — 恢复被删的指派并从 rejected 移除 j
          {"t": "groups",    "old": [(rid, [o1,o2]), ...]}         — 恢复合单组列表
        """
        for record in reversed(log):
            t = record["t"]
            if t == "assign":
                sol.assignments[record["i"]] = record["old"]
            elif t == "append":
                # 删除末尾 record["count"] 个指派
                del sol.assignments[-record["count"]:]
            elif t == "reject_del":
                sol.rejected.add(record["order_id"])
            elif t == "reject_add":
                j = record["order_id"]
                sol.rejected.discard(j)
                # 恢复被移除的指派（回插到原位置；简化处理：append 到末尾）
                for a in record["old"]:
                    sol.assignments.append(a)
            elif t == "groups":
                sol.merged_groups = record["old"]

    # ---- 邻域操作（原地修改 + 回滚日志）----

    def _neighbor_swap(self, sol: Solution, log: List[dict]) -> bool:
        """
        交换两个随机指派的骑手。

        回滚：记录被交换位置上的旧 Assignment，恢复时按索引写回。
        """
        if len(sol.assignments) < 2:
            return False
        i1, i2 = random.sample(range(len(sol.assignments)), 2)
        a1, a2 = sol.assignments[i1], sol.assignments[i2]
        new_rid1, new_rid2 = a2.rider_id, a1.rider_id
        if new_rid1 >= self.n_riders or new_rid2 >= self.n_riders:
            return False

        # 记录旧值
        log.append({"t": "assign", "i": i1, "old": a1})
        log.append({"t": "assign", "i": i2, "old": a2})

        # 原地替换
        sol.assignments[i1] = Assignment(
            order_id=a1.order_id, rider_id=new_rid1,
            cost=self.score_matrix[new_rid1][a1.order_id],
            accept_prob=self.prob_matrix[new_rid1][a1.order_id],
        )
        sol.assignments[i2] = Assignment(
            order_id=a2.order_id, rider_id=new_rid2,
            cost=self.score_matrix[new_rid2][a2.order_id],
            accept_prob=self.prob_matrix[new_rid2][a2.order_id],
        )
        return True

    def _neighbor_reassign(self, sol: Solution, log: List[dict]) -> bool:
        """
        随机选择一个指派，更换其骑手。

        回滚：记录被替换的旧 Assignment，恢复时按索引写回。
        """
        if not sol.assignments:
            return False
        idx = random.randrange(len(sol.assignments))
        a = sol.assignments[idx]
        new_rid = random.randrange(self.n_riders)

        log.append({"t": "assign", "i": idx, "old": a})

        sol.assignments[idx] = Assignment(
            order_id=a.order_id, rider_id=new_rid,
            cost=self.score_matrix[new_rid][a.order_id],
            accept_prob=self.prob_matrix[new_rid][a.order_id],
        )
        return True

    def _neighbor_reject_flip(self, sol: Solution, log: List[dict]) -> bool:
        """
        翻转某个订单的拒绝状态。

        回滚：
          - 取消拒绝：记录 "append"（新增指派的个数），回滚时删除末尾指派；
            再通过 "reject_del" 把订单放回 rejected。
          - 新增拒绝：记录被移除的所有指派 + 旧的 merged_groups，
            回滚时恢复指派、重建 merged_groups、"reject_add" 从 rejected 中移除。
        """
        if sol.rejected and random.random() < 0.5:
            # ---- 分支 A：将已拒绝的订单重新纳入 ----
            j = random.choice(list(sol.rejected))
            sol.rejected.remove(j)
            log.append({"t": "reject_del", "order_id": j})

            best_i = int(np.argmin(self.score_matrix[:, j]))
            sol.assignments.append(Assignment(
                order_id=j, rider_id=best_i,
                cost=self.score_matrix[best_i][j],
                accept_prob=self.prob_matrix[best_i][j],
            ))
            log.append({"t": "append", "count": 1})
            return True
        else:
            # ---- 分支 B：随机拒绝一个订单 ----
            assigned_orders = list({a.order_id for a in sol.assignments})
            if not assigned_orders:
                return False
            j = random.choice(assigned_orders)

            # 记录被移除的指派（需要保留完整的 Assignment 对象用于回滚）
            removed = [a for a in sol.assignments if a.order_id == j]
            old_groups = list(sol.merged_groups)

            log.append({"t": "groups", "old": old_groups})
            log.append({"t": "reject_add", "order_id": j, "old": removed})

            # 执行修改
            sol.rejected.add(j)
            sol.assignments = [a for a in sol.assignments if a.order_id != j]
            sol.merged_groups = [
                (rid, group) for rid, group in sol.merged_groups if j not in group
            ]
            return True

    def _neighbor_merge(self, sol: Solution, log: List[dict]) -> bool:
        """
        尝试将同一骑手的两个独立订单合单。

        回滚：记录旧的 merged_groups 列表，恢复时整体替换。
        """
        already_merged: set = set()
        for _, group in sol.merged_groups:
            for o in group:
                already_merged.add(o)

        rider_orders: Dict[int, List[int]] = {}
        for a in sol.assignments:
            if a.order_id not in already_merged:
                rider_orders.setdefault(a.rider_id, []).append(a.order_id)

        for rid, olist in rider_orders.items():
            if len(olist) < 2:
                continue
            for i in range(len(olist)):
                for j2 in range(i + 1, len(olist)):
                    oi, oj = olist[i], olist[j2]
                    if self._is_mergeable(oi, oj):
                        # 记录旧的 merged_groups
                        log.append({"t": "groups", "old": list(sol.merged_groups)})
                        # 原地修改
                        sol.merged_groups = [
                            (r, g) for r, g in sol.merged_groups
                            if oi not in g and oj not in g
                        ]
                        sol.merged_groups.append((rid, [oi, oj]))
                        return True
        return False

    def _neighbor_split(self, sol: Solution, log: List[dict]) -> bool:
        """
        随机拆分一个合单组。

        回滚：记录被删除的合单组及其索引位置，恢复时插回原位。
        """
        if not sol.merged_groups:
            return False
        idx = random.randrange(len(sol.merged_groups))
        old_groups = list(sol.merged_groups)
        log.append({"t": "groups", "old": old_groups})
        sol.merged_groups.pop(idx)
        return True

    def _is_mergeable(self, oi: int, oj: int) -> bool:
        """判断两个订单是否可以合单。"""
        # 检查预计算的候选列表
        for ci, cj, _ in self.merge_candidates:
            if (ci == oi and cj == oj) or (ci == oj and cj == oi):
                return True
        return False

    def _cleanup_merged_groups(self, sol: Solution) -> None:
        """
        清理合单组：移除引用了已不在 assignments 中订单的组，并去重
        （每个订单最多属于一个合单组，保留亲合度最高的那个）。
        """
        active_orders: set = {a.order_id for a in sol.assignments}
        # 第一步：只保留所有订单仍在 assignments 中的合单组
        valid = [
            (rid, group)
            for rid, group in sol.merged_groups
            if all(o in active_orders for o in group)
        ]
        # 第二步：按组大小降序排序（大组合优先保留），然后每个订单只保留首次出现
        valid.sort(key=lambda x: -len(x[1]))
        seen_orders: set = set()
        deduped = []
        for rid, group in valid:
            if any(o in seen_orders for o in group):
                continue
            for o in group:
                seen_orders.add(o)
            deduped.append((rid, group))
        sol.merged_groups = deduped

    # ========================================================================
    # 标量目标函数（用于解之间比较）
    # ========================================================================

    # ========================================================================
    # 综合 fitness 函数（多目标 → 标量）
    # ========================================================================

    def fitness(
        self,
        num_accepted: int,
        total_score: float,
        accept_probs: Optional[List[float]] = None,
        merge_rate: Optional[float] = None,
    ) -> float:
        """
        综合适应度函数 —— 四大独立组件线性组合。

        约定: **值越大 = 方案越优**（与 ILS 接受准则一致）。

        ┌──────────────────────────────────────────────────────────────┐
        │ fitness = A + B + C + D                                     │
        │                                                              │
        │  A. 基础分        = α × accept_rate                         │
        │  B. 成本惩罚      = -β × norm_cost                          │
        │  C. 合单奖励      = +γ × max(0, merge_rate - floor_merge)   │
        │  D. 拒单惩罚      = -δ × max(0, floor_accept - accept_rate) │
        │                                    / floor_accept            │
        └──────────────────────────────────────────────────────────────┘

        四项语义：
          A — 接单越多越好（线性正比于接单率）
          B — 成本越低越好（归一化后取负）
          C — 合单率超过 MERGE_RATE_FLOOR 时按超出量线性奖励
          D — 接单率低于 ACCEPT_RATE_FLOOR 时按缺口比例线性惩罚
              （缺口归一化: gap / floor，确保惩罚量级可控）

        关键设计原则：
          四个组件**独立可加**，互不耦合。拒单惩罚不再乘在成本上，
          而是作为独立的减分项直接扣除 —— 避免"乘法爆炸"和方向混淆。

        ────────────────────────────────────────────────────────────────
        参数说明
        ────────────────────────────────────────────────────────────────
        num_accepted : int
            预期被接起的订单数量。
        total_score : float
            总配送分数（总成本，越低越好）。
        accept_probs : list of float or None
            每个指派对应的接单概率，用于计算平均可信度。
        merge_rate : float or None
            合单率 ∈ [0, 1]。None 时视为 0。

        ────────────────────────────────────────────────────────────────
        返回值  float —— 综合得分，越大越好。量级约在 [-2.0, +1.5]。
        ────────────────────────────────────────────────────────────────

        ────────────────────────────────────────────────────────────────
        调参建议
        ────────────────────────────────────────────────────────────────
        | 场景           | α   | β  | γ   | δ   | ACCEPT_FLOOR | MERGE_FLOOR |
        | 用户增长优先   | 2.0 | 1.0| 0.2 | 2.0 | 0.85         | 0.10        |
        | 盈利优先       | 0.5 | 2.0| 0.1 | 0.5 | 0.60         | 0.20        |
        | 平衡（默认）   | 1.0 | 1.0| 0.3 | 1.5 | 0.80         | 0.15        |
        | 高峰时段       | 1.5 | 0.8| 0.5 | 3.0 | 0.75         | 0.20        |
        ────────────────────────────────────────────────────────────────
        """
        # ================================================================
        # 归一化：将所有原始值映射到 0~1 量级，确保权重可比
        # ================================================================
        accept_rate = num_accepted / max(self.n_orders, 1)

        avg_cost = self.score_matrix.mean() or 1.0
        norm_cost = total_score / (self.n_orders * avg_cost + 1e-6)

        merge_rate_val = merge_rate if merge_rate is not None else 0.0

        # 平均接单概率（0~1），用于微小可信度修正
        avg_prob = 0.0
        if accept_probs and len(accept_probs) > 0:
            avg_prob = sum(accept_probs) / len(accept_probs)

        # ================================================================
        # 组件 A：基础分 —— 接单越多越好
        # ================================================================
        # 高概率的接单更"可靠"，给予最多 10% 的微小加成
        reliability = 1.0 + 0.05 * avg_prob
        base_score = self.ALPHA * accept_rate * reliability

        # ================================================================
        # 组件 B：成本惩罚 —— 成本越高扣分越多
        # ================================================================
        cost_penalty = -self.BETA * norm_cost

        # ================================================================
        # 组件 C：合单奖励 —— 合单率达到阈值后线性奖励
        # ================================================================
        if merge_rate_val > self.MERGE_RATE_FLOOR:
            merge_bonus = (
                self.GAMMA
                * self.MERGE_REWARD_STRENGTH
                * (merge_rate_val - self.MERGE_RATE_FLOOR)
            )
        else:
            merge_bonus = 0.0

        # ================================================================
        # 组件 D：拒单惩罚 —— 接单率不足时按缺口比例扣分
        # ================================================================
        # 缺口归一化: gap / floor，确保比例在 [0, 1] 区间
        # 示例: floor=0.80, accept_rate=0.50 → gap=0.30, ratio=0.375
        #       → 扣除 δ × 0.375 = 1.5 × 0.375 = 0.5625
        if accept_rate < self.ACCEPT_RATE_FLOOR:
            gap_ratio = (self.ACCEPT_RATE_FLOOR - accept_rate) / self.ACCEPT_RATE_FLOOR
            rejection_penalty = -self.DELTA * gap_ratio
        else:
            rejection_penalty = 0.0

        # ================================================================
        # 组合：四项独立相加，每项方向明确
        # ================================================================
        fitness_val = base_score + cost_penalty + merge_bonus + rejection_penalty
        return fitness_val

    def _fitness_from_solution(self, sol: Solution) -> float:
        """
        便捷包装：从 Solution 对象中提取所需字段后调用 fitness()。

        使用方式：
            score = solver._fitness_from_solution(solution)
        """
        # 提取每个指派对应的接单概率
        accept_probs = [a.accept_prob for a in sol.assignments]

        # 计算合单率
        merged_order_count = sum(len(g) for _, g in sol.merged_groups)
        merge_rate = merged_order_count / max(sol.num_accepted, 1)

        return self.fitness(
            num_accepted=sol.num_accepted,
            total_score=sol.total_score,
            accept_probs=accept_probs,
            merge_rate=merge_rate,
        )

    # ========================================================================
    # Pareto 存档管理
    # ========================================================================

    def _add_to_pareto_archive(self, sol: Solution) -> None:
        """
        将解纳入 Pareto 存档。
        如果新解被已有解支配 → 丢弃。
        如果新解支配已有解 → 移除被支配的旧解后加入。
        """
        # 过滤掉被新解支配的旧解
        self.pareto_archive = [
            s for s in self.pareto_archive if not self._dominates(sol, s)
        ]
        # 检查新解是否被已有解支配
        if any(self._dominates(s, sol) for s in self.pareto_archive):
            return
        self.pareto_archive.append(copy.deepcopy(sol))

    def _dominates(self, a: Solution, b: Solution) -> bool:
        """
        判断解 a 是否 Pareto 支配解 b。
        a 支配 b 的定义：
          - a 在所有目标上不差于 b
          - a 在至少一个目标上严格优于 b

        目标：接单量越大越好，总分数越小越好。
        """
        better_accept = a.num_accepted >= b.num_accepted
        better_cost = a.total_score <= b.total_score
        strictly_better = a.num_accepted > b.num_accepted or a.total_score < b.total_score
        return better_accept and better_cost and strictly_better

    def _select_from_pareto_archive(self) -> Solution:
        """
        从 Pareto 前沿中选出最终返回的解。

        选择策略：使用理想点距离法（ideal point method）。
        理想点 = (最大接单量, 最小成本)，选择离理想点最近的解。
        """
        if not self.pareto_archive:
            # 回退：返回空解
            return Solution()

        if len(self.pareto_archive) == 1:
            return self.pareto_archive[0]

        # 计算理想点
        max_accept = max(s.num_accepted for s in self.pareto_archive)
        min_cost = min(s.total_score for s in self.pareto_archive)

        # 归一化后计算欧氏距离
        best_sol = self.pareto_archive[0]
        best_dist = float("inf")
        for s in self.pareto_archive:
            # 归一化（防止量纲差异）
            norm_accept = (
                (s.num_accepted - max_accept) / (max_accept + 1)
            )
            norm_cost = (
                (s.total_score - min_cost) / (min_cost + 1)
            )
            dist = math.sqrt(norm_accept**2 + norm_cost**2)
            if dist < best_dist:
                best_dist = dist
                best_sol = s

        return best_sol

    def _get_best_so_far(self) -> Solution:
        """获取当前标量评分最高的解（作为 ILS 初始解）。"""
        if not self.pareto_archive:
            return Solution()
        return max(self.pareto_archive, key=self._fitness_from_solution)

    # ========================================================================
    # 时间管理
    # ========================================================================

    def _elapsed_ms(self) -> float:
        """返回自 solve() 调用以来经过的毫秒数。"""
        return (time.perf_counter() - self.start_time) * 1000.0

    def _is_timeout(self, phase_ratio: float = 1.0) -> bool:
        """
        检查当前是否已超过时间预算。

        Parameters
        ----------
        phase_ratio : float
            允许使用预算的上限比例。例如 0.5 表示只允许使用 50% 的总预算。
            这用于给后续阶段留出时间。
        """
        allocated = self.time_budget_ms * phase_ratio
        return self._elapsed_ms() >= allocated

    def remaining_ms(self) -> float:
        """返回剩余时间预算（毫秒），供外部调用。"""
        return max(0.0, self.time_budget_ms - self._elapsed_ms())

    # ========================================================================
    # 诊断与调试
    # ========================================================================

    def summary(self) -> str:
        """
        输出求解过程的摘要信息，包括策略历史和 Pareto 前沿概况。

        Returns
        -------
        str
            可打印的摘要字符串。
        """
        lines = ["=== AutoSolver 求解摘要 ===", ""]
        lines.append(f"订单数: {self.n_orders}  骑手数: {self.n_riders}")
        lines.append(f"时间预算: {self.time_budget_ms} ms")
        lines.append(f"实际耗时: {self._elapsed_ms():.1f} ms")
        lines.append("")

        lines.append("--- 策略历史 ---")
        for h in self.strategy_history:
            lines.append(
                f"  Phase {h['phase']} | {h['strategy']:25s} | 接单量: {h['num_accepted']}"
            )
        lines.append("")

        lines.append(f"--- Pareto 前沿 ({len(self.pareto_archive)} 个非支配解) ---")
        for i, s in enumerate(self.pareto_archive):
            lines.append(
                f"  #{i}: 接单量={s.num_accepted:4d}  总分数={s.total_score:10.2f}  "
                f"拒单={len(s.rejected):3d}  合单组={len(s.merged_groups):3d}"
            )

        return "\n".join(lines)


# ============================================================================
# 便捷入口函数
# ============================================================================


def solve_from_matrices(
    orders: List[Order],
    riders: List[Rider],
    score_matrix: np.ndarray,
    prob_matrix: np.ndarray,
    time_budget_ms: int = 10_000,
    **kwargs,
) -> Tuple[Solution, AutoSolver]:
    """
    便捷入口：用最少参数创建 AutoSolver 并求解。

    Parameters
    ----------
    orders, riders : 参见 AutoSolver 文档。
    score_matrix : np.ndarray, shape (n_riders, n_orders)
    prob_matrix : np.ndarray, shape (n_riders, n_orders)
    time_budget_ms : int
    **kwargs : 传递给 AutoSolver 的超参（如 DISTANCE_THRESHOLD_KM）。

    Returns
    -------
    (Solution, AutoSolver)
        最优解和求解器实例（可通过 solver.summary() 查看细节）。
    """
    solver = AutoSolver(orders, riders, score_matrix, prob_matrix)
    # 应用自定义超参
    for key, val in kwargs.items():
        if hasattr(solver, key):
            setattr(solver, key, val)
    solution = solver.solve(time_budget_ms=time_budget_ms)
    return solution, solver


# ============================================================================
# 测试 / 演示
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("AutoSolver 演示运行")
    print("=" * 60)

    # ---- 构造模拟数据 ----
    np.random.seed(2026)
    random.seed(2026)

    # 10 个订单，5 位骑手
    orders = [
        Order(
            order_id=j,
            pickup_loc=tuple(np.random.uniform(30.5, 30.7, 2)),
            delivery_loc=tuple(np.random.uniform(30.5, 30.7, 2)),
            time_window=(0.0, 120.0),
            revenue=float(np.random.randint(5, 30)),
        )
        for j in range(10)
    ]

    riders = [
        Rider(
            rider_id=i,
            current_loc=tuple(np.random.uniform(30.5, 30.7, 2)),
            max_capacity=5.0,
            max_orders=4,
        )
        for i in range(5)
    ]

    # 分数矩阵（成本，越小越好）
    score_matrix = np.random.uniform(10, 200, (5, 10))
    # 接单概率矩阵（越大越好）
    prob_matrix = np.clip(np.random.normal(0.6, 0.2, (5, 10)), 0.05, 0.95)

    # ---- 求解 ----
    solution, solver = solve_from_matrices(
        orders, riders, score_matrix, prob_matrix,
        time_budget_ms=3_000,  # 3 秒演示
    )

    # ---- 输出结果 ----
    print(solver.summary())
    print()

    print("--- 最终返回解 ---")
    print(f"  接单量: {solution.num_accepted}")
    print(f"  总分数: {solution.total_score:.2f}")
    print(f"  指派数: {len(solution.assignments)}")
    print(f"  拒单数: {len(solution.rejected)}")
    print(f"  合单组: {len(solution.merged_groups)}")
    print()

    # 打印部分指派明细
    print("--- 指派明细（前 5 条）---")
    for a in solution.assignments[:5]:
        print(
            f"  订单{a.order_id} → 骑手{a.rider_id}  "
            f"cost={a.cost:.1f}  prob={a.accept_prob:.2f}"
        )
