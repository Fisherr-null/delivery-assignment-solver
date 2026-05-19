"""
适配 tab-separated 脱敏数据的 AutoSolver
=========================================
数据格式：task_id_list \t courier_id \t total_score \t willingness
每行是一个预计算的 (任务组, 骑手) 候选，含合并后的分数和接单概率。

solve(input_text) -> list  接口兼容 example_solution.txt 的调用方式。
输出：[(task_id_list_str, [courier_id, ...]), ...]
"""

from __future__ import annotations

import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


# ============================================================================
# 数据加载
# ============================================================================


@dataclass
class Candidate:
    """一行候选记录。"""
    task_ids: Tuple[str, ...]  # 1~2 个任务 ID
    courier_id: str
    score: float  # 分数（成本，越低越好）
    willingness: float  # 接单概率 [0, 1]


class DataLoader:
    """解析 tab-separated 数据文件。"""

    def __init__(self, input_text: str):
        lines = input_text.strip().splitlines()
        start = 1 if lines and "task_id_list" in lines[0] else 0

        self.candidates: List[Candidate] = []
        self.task_ids: List[str] = []  # 全局唯一任务 ID 列表
        self.courier_ids: List[str] = []  # 全局唯一骑手 ID 列表

        # 映射
        self.task_to_idx: Dict[str, int] = {}
        self.courier_to_idx: Dict[str, int] = {}

        for line in lines[start:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            tasks_str, courier, score_str, will_str = parts[:4]
            task_ids = tuple(t.strip() for t in tasks_str.split(","))
            try:
                score = float(score_str)
                willingness = float(will_str)
            except ValueError:
                continue

            for t in task_ids:
                if t not in self.task_to_idx:
                    self.task_to_idx[t] = len(self.task_ids)
                    self.task_ids.append(t)
            if courier not in self.courier_to_idx:
                self.courier_to_idx[courier] = len(self.courier_ids)
                self.courier_ids.append(courier)

            self.candidates.append(Candidate(task_ids, courier, score, willingness))

        self.n_tasks = len(self.task_ids)
        self.n_couriers = len(self.courier_ids)
        self.n_candidates = len(self.candidates)

        # 建立索引
        self._build_indices()

    def _build_indices(self):
        """建立快速查找索引。"""
        # task_group_key -> list of candidate indices（同组不同骑手）
        self.group_candidates: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
        # courier_id -> list of candidate indices
        self.courier_candidates: Dict[str, List[int]] = defaultdict(list)
        # task_id -> list of (cand_idx, task_group) that cover this task
        self.task_candidates: Dict[str, List[Tuple[int, Tuple[str, ...]]]] = defaultdict(list)

        for idx, cand in enumerate(self.candidates):
            key = cand.task_ids
            self.group_candidates[key].append(idx)
            self.courier_candidates[cand.courier_id].append(idx)
            for t in cand.task_ids:
                self.task_candidates[t].append((idx, key))


# ============================================================================
# 求解方案
# ============================================================================


@dataclass
class AdaptedSolution:
    """
    求解方案：记录每个任务组指派了哪些骑手。
    selected: {task_group_key: [courier_id, ...]}
    rejected_tasks: 被拒绝的任务 ID 集合
    """
    selected: Dict[Tuple[str, ...], List[str]] = field(default_factory=dict)
    rejected_tasks: Set[str] = field(default_factory=set)

    # 缓存评估结果
    num_accepted: int = 0
    total_score: float = 0.0
    fitness: float = -float("inf")

    def to_output(self) -> List[Tuple[str, List[str]]]:
        """转换为比赛要求的输出格式。"""
        result = []
        for task_group, couriers in self.selected.items():
            if couriers:
                result.append((",".join(task_group), list(couriers)))
        return result


# ============================================================================
# 适配的求解器
# ============================================================================


class AdaptedSolver:
    """
    针对脱敏 tab-separated 数据格式的求解器。

    算法：贪心初始解 + ILS 回滚模式精修（复用 auto_solver 的设计模式）。
    """

    # ---- fitness 超参数 ----
    # 成本归一化已使用分数上界 (100)，量级与 accept_rate [0,1] 一致
    # BETA 设为 2.0 使成本权重约为接单量的 2 倍（成本优化优先）
    ALPHA: float = 1.0
    BETA: float = 2.0     # 成本惩罚权重（提高以压制合单带来的额外成本）
    GAMMA: float = 0.15   # 合单奖励权重（降低以避免 ILS 漂移）
    DELTA: float = 1.5
    ACCEPT_RATE_FLOOR: float = 0.80
    MERGE_RATE_FLOOR: float = 0.15
    MERGE_REWARD_STRENGTH: float = 0.5

    # ---- 一单多派 ----
    MAX_DISPATCH_PER_GROUP: int = 1  # 单派模式（成本优化场景）

    def __init__(self, loader: DataLoader):
        self.loader = loader

        # 预计算 group_key -> best courier candidates (sorted by willingness/score)
        self.group_best: Dict[Tuple[str, ...], List[int]] = {}
        for key, cand_indices in loader.group_candidates.items():
            # 按 willingness / score 降序（性价比高优先）
            sorted_indices = sorted(
                cand_indices,
                key=lambda i: loader.candidates[i].willingness / (loader.candidates[i].score + 1e-6),
                reverse=True,
            )
            self.group_best[key] = sorted_indices

        # 所有可能的 task_group keys，按覆盖的任务数降序（优先处理合单组）
        self.all_groups = sorted(
            self.group_best.keys(),
            key=lambda k: (-len(k), self._group_priority(k)),
        )

    def _group_priority(self, key: Tuple[str, ...]) -> float:
        """计算任务组的优先级（平均 willingness / 最低 score）。"""
        best_idx = self.group_best[key][0]
        cand = self.loader.candidates[best_idx]
        return cand.willingness / (cand.score + 1e-6)

    # ========================================================================
    # 主入口
    # ========================================================================

    def solve(self, time_budget_ms: int = 10_000) -> AdaptedSolution:
        start_time = time.perf_counter()
        self.start_time = start_time
        self.time_budget_ms = time_budget_ms

        # Phase 1a: 性价比贪心（willingness/score）
        sol_a = self._solve_greedy(mode="ratio")
        self._evaluate(sol_a)

        # Phase 1b: 最低分贪心（baseline-like，全局按 score 升序）
        sol_b = self._solve_greedy(mode="score")
        self._evaluate(sol_b)

        # 取 fitness 更高的作为初始解
        best = self._copy_solution(sol_a if sol_a.fitness >= sol_b.fitness else sol_b)
        sol = self._copy_solution(best)

        if self._elapsed_ms() > time_budget_ms * 0.5:
            return best

        # Phase 2: ILS 精修
        sol = self._solve_ils(sol, best)
        if sol.fitness > best.fitness:
            best = sol

        # 最终验证：确保无骑手/任务冲突
        if not self._validate(best):
            # 回退到 score-mode 贪心（保证无冲突）
            best = self._solve_greedy(mode="score")
            self._evaluate(best)

        return best

    def _validate(self, sol: AdaptedSolution) -> bool:
        """验证解的有效性：骑手不重复，任务不重复。"""
        couriers_seen = set()
        tasks_seen = set()
        for key, courier_list in sol.selected.items():
            for c in courier_list:
                if c in couriers_seen:
                    return False
                couriers_seen.add(c)
            for t in key:
                if t in tasks_seen:
                    return False
                tasks_seen.add(t)
        return True

    # ========================================================================
    # 贪心求解
    # ========================================================================

    def _solve_greedy(self, mode: str = "ratio") -> AdaptedSolution:
        """
        贪心策略。

        mode="ratio": 按任务组性价比排序（合单优先 → willingness/score 高优先）
        mode="score":  全局按 score 升序排列所有候选行（baseline 风格，最低成本优先）
        """
        if mode == "score":
            return self._solve_greedy_score()

        # ---- ratio 模式（默认）----
        sol = AdaptedSolution()
        covered_tasks: Set[str] = set()
        used_couriers: Dict[str, int] = defaultdict(int)

        for key in self.all_groups:
            if any(t in covered_tasks for t in key):
                continue
            chosen = []
            for cand_idx in self.group_best[key]:
                cand = self.loader.candidates[cand_idx]
                if used_couriers[cand.courier_id] >= self.MAX_DISPATCH_PER_GROUP:
                    continue
                chosen.append(cand.courier_id)
                used_couriers[cand.courier_id] += 1
                if len(chosen) >= self.MAX_DISPATCH_PER_GROUP:
                    break
            if not chosen:
                continue
            sol.selected[key] = chosen
            for t in key:
                covered_tasks.add(t)

        all_task_ids = set(self.loader.task_ids)
        sol.rejected_tasks = all_task_ids - covered_tasks
        return sol

    def _solve_greedy_score(self) -> AdaptedSolution:
        """
        全局按 score 升序贪心（最低成本优先）。
        所有候选行按 score 排序，依次分配，跳过冲突的任务和骑手。
        与 baseline 相同但支持一单多派。
        """
        sol = AdaptedSolution()
        covered_tasks: Set[str] = set()
        used_couriers: Dict[str, int] = defaultdict(int)

        # 所有候选行按 score 升序
        all_indices = sorted(
            range(len(self.loader.candidates)),
            key=lambda i: self.loader.candidates[i].score,
        )

        for cand_idx in all_indices:
            cand = self.loader.candidates[cand_idx]
            if any(t in covered_tasks for t in cand.task_ids):
                continue
            if used_couriers[cand.courier_id] >= self.MAX_DISPATCH_PER_GROUP:
                continue

            key = cand.task_ids
            if key not in sol.selected:
                sol.selected[key] = []
            sol.selected[key].append(cand.courier_id)
            used_couriers[cand.courier_id] += 1
            for t in key:
                covered_tasks.add(t)

        all_task_ids = set(self.loader.task_ids)
        sol.rejected_tasks = all_task_ids - covered_tasks
        return sol

    # ========================================================================
    # ILS 精修（回滚模式）
    # ========================================================================

    def _solve_ils(self, initial: AdaptedSolution, best: AdaptedSolution) -> AdaptedSolution:
        sol = self._copy_solution(initial)
        self._evaluate(sol)
        current_score = sol.fitness

        best_score = best.fitness
        iteration = 0
        no_improve = 0

        while not self._is_timeout(0.95):
            iteration += 1
            temperature = max(0.01, 1.0 - iteration / 3000.0)

            op = random.choice(["swap_courier", "merge_split", "reject_flip", "replace_group"])
            log: List[dict] = []

            applied = self._apply_neighbor(sol, op, log)
            if not applied:
                continue

            self._evaluate(sol)
            candidate_score = sol.fitness

            if candidate_score > current_score:
                current_score = candidate_score
                no_improve = 0
            else:
                delta = candidate_score - current_score
                accept_prob = math.exp(delta / (temperature * abs(current_score) + 1e-6))
                if random.random() < accept_prob:
                    current_score = candidate_score
                else:
                    self._rollback(sol, log)
                no_improve += 1

            if candidate_score > best_score:
                best = self._copy_solution(sol)
                best_score = candidate_score
                no_improve = 0

            if no_improve > 300:
                break

        return best

    # ---- 邻域操作调度 ----

    def _apply_neighbor(self, sol: AdaptedSolution, op: str, log: List[dict]) -> bool:
        if op == "swap_courier":
            return self._neighbor_swap_courier(sol, log)
        elif op == "merge_split":
            return self._neighbor_merge_split(sol, log)
        elif op == "reject_flip":
            return self._neighbor_reject_flip(sol, log)
        elif op == "reassign":
            return self._neighbor_reassign(sol, log)
        elif op == "replace_group":
            return self._neighbor_replace_group(sol, log)
        return False

    def _rollback(self, sol: AdaptedSolution, log: List[dict]) -> None:
        """按日志逆序回滚。"""
        for record in reversed(log):
            t = record["t"]
            if t == "selected_set":
                sol.selected = record["old"]
            elif t == "rejected_set":
                sol.rejected_tasks = record["old"]
            elif t == "courier_set":
                sol.selected[record["key"]] = record["old"]

    # ---- 具体邻域操作 ----

    def _get_used_couriers(self, sol: AdaptedSolution, exclude_key=None) -> Set[str]:
        """获取当前解中所有已占用的骑手（可排除指定任务组）。"""
        used = set()
        for k, couriers in sol.selected.items():
            if k == exclude_key:
                continue
            for c in couriers:
                used.add(c)
        return used

    def _neighbor_swap_courier(self, sol: AdaptedSolution, log: List[dict]) -> bool:
        """
        随机选一个已指派的任务组，尝试换一个不同的骑手。
        确保新骑手未被其他任务组占用。
        回滚：记录旧的 courier 列表。
        """
        if not sol.selected:
            return False
        key = random.choice(list(sol.selected.keys()))
        old_couriers = sol.selected[key]
        cand_indices = self.group_best.get(key, [])
        if len(cand_indices) <= 1:
            return False

        used = self._get_used_couriers(sol, exclude_key=key)
        current_set = set(old_couriers)

        # 找一个不同的、且未被占用的候选人
        other = [i for i in cand_indices
                 if self.loader.candidates[i].courier_id not in current_set
                 and self.loader.candidates[i].courier_id not in used]
        if not other:
            return False

        new_idx = random.choice(other)
        new_courier = self.loader.candidates[new_idx].courier_id

        log.append({"t": "courier_set", "key": key, "old": list(old_couriers)})
        sol.selected[key] = [new_courier] + old_couriers[1:]
        return True

    def _neighbor_reassign(self, sol: AdaptedSolution, log: List[dict]) -> bool:
        """
        随机选一个任务组，增加或减少一个骑手（一单多派）。
        回滚：记录旧的 courier 列表。
        """
        if not sol.selected:
            return False
        key = random.choice(list(sol.selected.keys()))
        old_couriers = sol.selected[key]

        if len(old_couriers) >= self.MAX_DISPATCH_PER_GROUP or random.random() < 0.3:
            # 减少一个骑手（如果 ≥2）
            if len(old_couriers) >= 2:
                log.append({"t": "courier_set", "key": key, "old": list(old_couriers)})
                sol.selected[key] = old_couriers[:-1]
                return True
            return False
        else:
            # 增加一个骑手
            cand_indices = self.group_best.get(key, [])
            current_set = set(old_couriers)
            other = [i for i in cand_indices
                     if self.loader.candidates[i].courier_id not in current_set]
            if not other:
                return False
            new_idx = random.choice(other)
            new_courier = self.loader.candidates[new_idx].courier_id
            log.append({"t": "courier_set", "key": key, "old": list(old_couriers)})
            sol.selected[key] = old_couriers + [new_courier]
            return True

    def _neighbor_merge_split(self, sol: AdaptedSolution, log: List[dict]) -> bool:
        """
        拆分合单组 或 合并两个单任务组（优先选能降低总分的合并）。

        合并时处理骑手冲突：若合单组的最优骑手已被其他任务组占用，
        则将冲突的任务组重新分配给次优骑手。

        回滚：记录旧的 selected 和 rejected_tasks。
        """
        merge_keys = [k for k in sol.selected if len(k) >= 2]
        single_keys = [k for k in sol.selected if len(k) == 1]

        if merge_keys and (not single_keys or random.random() < 0.4):
            # ---- 拆分合单组 ----
            key = random.choice(merge_keys)
            tasks = list(key)

            log.append({"t": "selected_set", "old": dict(sol.selected)})
            log.append({"t": "rejected_set", "old": set(sol.rejected_tasks)})

            del sol.selected[key]
            for t in tasks:
                single_key = (t,)
                if single_key in self.group_best:
                    best_for_task = [
                        self.loader.candidates[i].courier_id
                        for i in self.group_best[single_key][:1]
                    ]
                    sol.selected[single_key] = best_for_task
                else:
                    sol.rejected_tasks.add(t)
            return True

        elif single_keys and len(single_keys) >= 2:
            # ---- 尝试合并（优先选能降低总分的对）----
            return self._try_smart_merge(sol, log, single_keys)

        return False

    def _try_smart_merge(
        self, sol: AdaptedSolution, log: List[dict], single_keys: List[Tuple[str, ...]]
    ) -> bool:
        """
        在单任务组中寻找一个合并能降低总分的对，并处理骑手冲突。
        若无任何对能降低总分，随机合并一对（允许 ILS 探索）。
        """
        # 第 1 步：评估所有可行合并，找出能降低分数的候选
        beneficial = []  # (score_reduction, k1, k2, merged_key, best_courier)
        all_pairs = []

        for i in range(len(single_keys)):
            for j in range(i + 1, len(single_keys)):
                k1, k2 = single_keys[i], single_keys[j]
                t1, t2 = k1[0], k2[0]
                mk = (t1, t2) if t1 < t2 else (t2, t1)
                if mk not in self.group_best:
                    mk = (t2, t1) if t1 < t2 else (t1, t2)
                if mk not in self.group_best:
                    continue

                # 当前两个单任务的成本
                old_score = self._score_of(sol, k1) + self._score_of(sol, k2)
                # 合并后的最优成本
                best_merge_idx = self.group_best[mk][0]
                best_merge_courier = self.loader.candidates[best_merge_idx].courier_id
                new_score = self.loader.candidates[best_merge_idx].score

                reduction = old_score - new_score
                all_pairs.append((reduction, k1, k2, mk, best_merge_courier))
                if reduction > 0:
                    beneficial.append((reduction, k1, k2, mk, best_merge_courier))

        if not all_pairs:
            return False

        # 70% 概率选有利合并，30% 随机探索
        if beneficial and random.random() < 0.7:
            reduction, k1, k2, mk, best_courier = random.choice(beneficial)
        else:
            reduction, k1, k2, mk, best_courier = random.choice(all_pairs)

        # 第 2 步：处理骑手冲突
        log.append({"t": "selected_set", "old": dict(sol.selected)})
        log.append({"t": "rejected_set", "old": set(sol.rejected_tasks)})

        # 检查 best_courier 是否已被其他任务组占用
        occupied_by = None
        for gk, couriers in sol.selected.items():
            if gk != k1 and gk != k2 and best_courier in couriers:
                occupied_by = gk
                break

        if occupied_by is not None:
            # 冲突：将冲突组重新分配给次优且未被其他组占用的骑手
            used = self._get_used_couriers(sol, exclude_key=occupied_by)
            used.add(best_courier)  # 即将被合单组占用
            alt = [self.loader.candidates[i].courier_id
                   for i in self.group_best[occupied_by]
                   if self.loader.candidates[i].courier_id not in used]
            if alt:
                sol.selected[occupied_by] = [alt[0]]
            else:
                return False

        # 第 3 步：执行合并
        del sol.selected[k1]
        del sol.selected[k2]
        sol.selected[mk] = [best_courier]
        return True

    def _score_of(self, sol: AdaptedSolution, key: Tuple[str, ...]) -> float:
        """查询某个任务组在当前解中的总分数。"""
        couriers = sol.selected.get(key, [])
        total = 0.0
        for cid in couriers:
            for cand_idx in self.group_best.get(key, []):
                cand = self.loader.candidates[cand_idx]
                if cand.courier_id == cid:
                    total += cand.score
                    break
        return total

    def _neighbor_reject_flip(self, sol: AdaptedSolution, log: List[dict]) -> bool:
        """
        拒绝一个已选任务组 或 恢复一个已拒绝的任务。
        回滚：记录旧的 selected 和 rejected_tasks。
        """
        if sol.rejected_tasks and random.random() < 0.3:
            # ---- 恢复一个被拒绝的任务 ----
            t = random.choice(list(sol.rejected_tasks))
            single_key = (t,)
            if single_key not in self.group_best:
                return False

            log.append({"t": "selected_set", "old": dict(sol.selected)})
            log.append({"t": "rejected_set", "old": set(sol.rejected_tasks)})

            # 找最优且未被占用的骑手
            used = self._get_used_couriers(sol)
            assigned = False
            for cand_idx in self.group_best[single_key]:
                cand = self.loader.candidates[cand_idx]
                if cand.courier_id not in used:
                    sol.rejected_tasks.discard(t)
                    sol.selected[single_key] = [cand.courier_id]
                    assigned = True
                    break
            if not assigned:
                return False
            return True

        elif sol.selected:
            # ---- 拒绝一个任务组 ----
            key = random.choice(list(sol.selected.keys()))

            log.append({"t": "selected_set", "old": dict(sol.selected)})
            log.append({"t": "rejected_set", "old": set(sol.rejected_tasks)})

            del sol.selected[key]
            for t in key:
                sol.rejected_tasks.add(t)
            return True

        return False

    def _neighbor_replace_group(self, sol: AdaptedSolution, log: List[dict]) -> bool:
        """
        将某个已选任务组替换为覆盖相同任务的另一组。

        场景：当前用了 (T0001, T0005) 合单，但换成两个单任务组 (T0001) + (T0005)
              可能成本更低。反之亦然。

        回滚：记录旧的 selected 和 rejected_tasks。
        """
        if not sol.selected:
            return False

        key = random.choice(list(sol.selected.keys()))
        tasks = set(key)
        old_couriers = sol.selected[key]

        # 找到覆盖相同任务集的其他分组方式
        alternatives: List[List[Tuple[str, ...]]] = []

        # 方式1: 拆成单任务（如果当前是合单组）
        if len(key) >= 2:
            singles = [(t,) for t in key if (t,) in self.group_best]
            if len(singles) == len(key):
                alternatives.append(singles)

        # 方式2: 用一个合单组替代（如果当前是单任务）
        if len(key) == 1:
            t = key[0]
            # 找包含此任务的合单组，且合单组中另一任务未被覆盖
            for cand_idx, other_key in self.loader.task_candidates[t]:
                if len(other_key) < 2:
                    continue
                # 检查另一个任务是否未被其他已选组覆盖
                other_tasks = [ot for ot in other_key if ot != t]
                if not other_tasks:
                    continue
                ot = other_tasks[0]
                # 检查 ot 是否在 selected 的某个组中
                covered_elsewhere = any(
                    ot in gk for gk in sol.selected if gk != key
                )
                if covered_elsewhere:
                    continue
                alternatives.append([other_key])

        if not alternatives:
            return False

        new_groups = random.choice(alternatives)

        log.append({"t": "selected_set", "old": dict(sol.selected)})
        log.append({"t": "rejected_set", "old": set(sol.rejected_tasks)})

        # 移除旧组（释放骑手）
        freed_couriers = set(sol.selected[key])
        del sol.selected[key]

        # 获取当前占用骑手（排除已释放的）
        used = self._get_used_couriers(sol)

        # 添加新组（确保骑手不冲突）
        for gk in new_groups:
            assigned = False
            for cand_idx in self.group_best[gk]:
                cand = self.loader.candidates[cand_idx]
                if cand.courier_id not in used:
                    sol.selected[gk] = [cand.courier_id]
                    used.add(cand.courier_id)
                    assigned = True
                    break
            if not assigned:
                # 无法分配不冲突的骑手 → 回滚（由调用方 _rollback 处理）
                return False
            for t in gk:
                sol.rejected_tasks.discard(t)

        # 旧组中未被新组覆盖的任务 → rejected
        new_tasks = set()
        for gk in new_groups:
            new_tasks.update(gk)
        for t in tasks:
            if t not in new_tasks:
                sol.rejected_tasks.add(t)

        return True

    # ========================================================================
    # 评估函数
    # ========================================================================

    def _evaluate(self, sol: AdaptedSolution) -> None:
        """
        计算解的各项指标并更新 sol 的缓存字段。
        """
        # 覆盖的任务数
        covered: Set[str] = set()
        total_score = 0.0
        all_willingness: List[float] = []
        merged_task_count = 0

        for key, couriers in sol.selected.items():
            for t in key:
                covered.add(t)
            if len(key) >= 2:
                merged_task_count += len(key)

            for cid in couriers:
                # 找到对应的 candidate 获取 score 和 willingness
                for cand_idx in self.group_best.get(key, []):
                    cand = self.loader.candidates[cand_idx]
                    if cand.courier_id == cid:
                        total_score += cand.score
                        all_willingness.append(cand.willingness)
                        break

        sol.num_accepted = len(covered)
        sol.total_score = total_score
        merge_rate = merged_task_count / max(sol.num_accepted, 1)

        # 调用 fitness 公式（复用 auto_solver 的设计）
        sol.fitness = self._compute_fitness(
            sol.num_accepted, sol.total_score, all_willingness, merge_rate
        )

    def _compute_fitness(
        self,
        num_accepted: int,
        total_score: float,
        willingness_list: List[float],
        merge_rate: float,
    ) -> float:
        """
        四组件 fitness 函数（与 auto_solver.fitness 公式一致）。

        fitness = α × accept_rate
                - β × norm_cost
                + γ × merge_bonus
                - δ × rejection_penalty
        """
        n_total = self.loader.n_tasks
        accept_rate = num_accepted / max(n_total, 1)

        # 归一化成本：使用已知分数上界 (100)，确保量级与 accept_rate [0,1] 可比
        # 满分覆盖 ≈ n_total × 100，实际成本比在 [0, 1] 区间
        norm_cost = total_score / (n_total * 100.0 + 1e-6)

        avg_prob = sum(willingness_list) / max(len(willingness_list), 1) if willingness_list else 0.0
        # 缩小可信度修正幅度（0~5%），避免 willingness 喧宾夺主
        reliability = 1.0 + 0.05 * avg_prob

        # A: 基础分
        base = self.ALPHA * accept_rate * reliability
        # B: 成本惩罚
        cost_penalty = -self.BETA * norm_cost
        # C: 合单奖励
        if merge_rate > self.MERGE_RATE_FLOOR:
            merge_bonus = self.GAMMA * self.MERGE_REWARD_STRENGTH * (merge_rate - self.MERGE_RATE_FLOOR)
        else:
            merge_bonus = 0.0
        # D: 拒单惩罚
        if accept_rate < self.ACCEPT_RATE_FLOOR:
            gap_ratio = (self.ACCEPT_RATE_FLOOR - accept_rate) / self.ACCEPT_RATE_FLOOR
            rejection_penalty = -self.DELTA * gap_ratio
        else:
            rejection_penalty = 0.0

        return base + cost_penalty + merge_bonus + rejection_penalty

    # ========================================================================
    # 工具函数
    # ========================================================================

    def _copy_solution(self, sol: AdaptedSolution) -> AdaptedSolution:
        """浅拷贝解（selected 是 dict，需要复制内层 list）。"""
        new_sol = AdaptedSolution()
        new_sol.selected = {k: list(v) for k, v in sol.selected.items()}
        new_sol.rejected_tasks = set(sol.rejected_tasks)
        new_sol.num_accepted = sol.num_accepted
        new_sol.total_score = sol.total_score
        new_sol.fitness = sol.fitness
        return new_sol

    def _elapsed_ms(self) -> float:
        return (time.perf_counter() - self.start_time) * 1000.0

    def _is_timeout(self, ratio: float = 1.0) -> bool:
        return self._elapsed_ms() >= self.time_budget_ms * ratio


# ============================================================================
# 比赛接口函数
# ============================================================================


def solve(input_text: str, time_budget_ms: int = 9_500) -> List[Tuple[str, List[str]]]:
    """
    比赛入口函数 —— 与 example_solution.txt 中 solve() 接口完全一致。

    参数:
        input_text: tab-separated 格式的输入文本（含表头）。
        time_budget_ms: 时间预算（默认 9.5 秒，留 0.5 秒安全边距）。

    返回:
        [(task_id_list_str, [courier_id, ...]), ...]
    """
    loader = DataLoader(input_text)
    solver = AdaptedSolver(loader)
    solution = solver.solve(time_budget_ms=time_budget_ms)
    return solution.to_output()


# ============================================================================
# 本地测试
# ============================================================================

def baseline_solve(input_text: str):
    """
    example_solution.txt 中的贪心基线。
    返回 (output_list, num_tasks_covered, total_score)
    """
    lines = input_text.strip().splitlines()
    start = 1 if lines and "task_id_list" in lines[0] else 0

    candidates = []
    for line in lines[start:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        tasks_str, courier, score_str, will_str = parts[:4]
        try:
            score = float(score_str)
            willingness = float(will_str)
        except ValueError:
            continue
        candidates.append((score, tasks_str.strip(), courier.strip(), willingness))

    candidates.sort(key=lambda x: x[0])

    assigned_couriers = set()
    assigned_tasks = set()
    output = []
    total_score = 0.0

    for score, tasks_str, courier, willingness in candidates:
        task_ids = [t.strip() for t in tasks_str.split(",")]
        if courier in assigned_couriers:
            continue
        if any(t in assigned_tasks for t in task_ids):
            continue
        assigned_couriers.add(courier)
        for t in task_ids:
            assigned_tasks.add(t)
        output.append((tasks_str, [courier]))
        total_score += score

    return output, len(assigned_tasks), total_score


# ============================================================================
# 本地测试
# ============================================================================

if __name__ == "__main__":
    import sys

    data_path = "datas/large_seed301.txt"
    if len(sys.argv) > 1:
        data_path = sys.argv[1]

    print(f"Loading: {data_path}")
    with open(data_path, "r", encoding="utf-8") as f:
        input_text = f.read()

    loader = DataLoader(input_text)
    print(f"  Tasks: {loader.n_tasks}, Couriers: {loader.n_couriers}")
    print(f"  Candidates: {loader.n_candidates}, Unique groups: {len(loader.group_candidates)}")

    solver = AdaptedSolver(loader)
    t0 = time.perf_counter()
    sol = solver.solve(time_budget_ms=9_500)
    elapsed = (time.perf_counter() - t0) * 1000

    print(f"\n=== 求解结果 (耗时 {elapsed:.0f}ms) ===")
    print(f"  覆盖任务: {sol.num_accepted} / {loader.n_tasks}")
    print(f"  总分数:   {sol.total_score:.3f}")
    print(f"  任务组数: {len(sol.selected)}")
    print(f"  合单组数: {sum(1 for k in sol.selected if len(k) >= 2)}")
    print(f"  拒单数:   {len(sol.rejected_tasks)}")
    print(f"  Fitness:  {sol.fitness:.4f}")

    # 与 baseline 对比
    print(f"\n=== Baseline 贪心对比 ===")
    bl_out, bl_tasks, bl_score = baseline_solve(input_text)
    print(f"  Baseline 覆盖: {bl_tasks} / {loader.n_tasks}")
    print(f"  Baseline 分数: {bl_score:.3f}")
    print(f"  Adapted 覆盖:  {sol.num_accepted} / {loader.n_tasks}")
    print(f"  Adapted 分数:  {sol.total_score:.3f}")

    # 输出格式
    output = sol.to_output()
    print(f"\n  输出条目数: {len(output)}")
    for item in output[:5]:
        print(f"    {item[0]:20s} -> {item[1]}")
