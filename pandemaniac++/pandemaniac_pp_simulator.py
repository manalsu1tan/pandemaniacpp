from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

ROUND_WEIGHTS = [1 / 6, 1 / 5, 3 / 10, 1 / 3]
OLYMPIC_POINTS = [20, 15, 12, 9, 6, 4, 2, 1]
DEFAULT_BUDGET = 1000
DEFAULT_SEED_TRIALS = 50
DEFAULT_REPLICATIONS = 25
DEFAULT_RANDOM_SEED = 42
USER_POLICY_NAMES = [
    "balanced_roi",
    "hub_sniper",
    "poison_hedge",
    "late_hammer",
    "deny_defend",
]
OPPONENT_ARCHETYPES = ["ta_greedyish", "ta_opportunisticish"]


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


@dataclass
class SectionSpec:
    id: str
    nodes: int
    unique_edges: float
    max_degree: int
    avg_degree: float = 0.0
    density: float = 0.0
    quality: float = 0.0
    poison_risk: float = 0.0
    net_value: float = 0.0
    weight_mass: float = 0.0

    def compute_features(self, context: Dict[str, Tuple[float, float]]) -> None:
        self.avg_degree = 0.0 if self.nodes <= 0 else (2.0 * self.unique_edges) / max(self.nodes, 1)
        self.density = 0.0 if self.nodes <= 1 else (2.0 * self.unique_edges) / (self.nodes * (self.nodes - 1))

        avg_n = normalize(self.avg_degree, *context["avg_degree"])
        max_n = normalize(float(self.max_degree), *context["max_degree"])
        dens_n = normalize(self.density, *context["density"])
        size_n = normalize(float(self.nodes), *context["nodes"])

        self.quality = (
            0.40 * avg_n
            + 0.30 * max_n
            + 0.15 * dens_n
            + 0.15 * size_n
        )

        low_avg = 1.0 - avg_n
        low_hub = 1.0 - max_n
        sparse = 1.0 - dens_n
        tiny = 1.0 - size_n

        self.poison_risk = (
            0.45 * low_avg
            + 0.25 * low_hub
            + 0.20 * sparse
            + 0.10 * tiny
        )
        self.net_value = self.quality - 0.55 * self.poison_risk
        self.weight_mass = max(1.0, self.unique_edges + 0.5 * self.max_degree)


@dataclass
class GraphSpec:
    graph_name: str
    num_players: int
    num_seeds: int
    sections: List[SectionSpec]
    rounds: int = 4
    budget: int = DEFAULT_BUDGET

    @classmethod
    def from_dict(cls, payload: Dict) -> "GraphSpec":
        graph_name = payload.get("graph_name", "unknown")
        num_seeds = payload.get("num_seeds", infer_num_seeds_from_graph_name(graph_name))
        sections = [SectionSpec(**item) for item in payload["sections"]]
        graph = cls(
            graph_name=graph_name,
            num_players=payload.get("num_players", default_num_players_for_graph(graph_name)),
            num_seeds=num_seeds,
            sections=sections,
            rounds=payload.get("rounds", 4),
            budget=payload.get("budget", DEFAULT_BUDGET),
        )
        graph.compute_section_features()
        return graph

    def compute_section_features(self) -> None:
        def bounds(values: Iterable[float]) -> Tuple[float, float]:
            values = list(values)
            return (min(values), max(values)) if values else (0.0, 1.0)

        context = {
            "avg_degree": bounds(
                s.avg_degree if s.avg_degree else (2.0 * s.unique_edges) / max(s.nodes, 1)
                for s in self.sections
            ),
            "max_degree": bounds(float(s.max_degree) for s in self.sections),
            "density": bounds(
                0.0 if s.nodes <= 1 else (2.0 * s.unique_edges) / (s.nodes * (s.nodes - 1))
                for s in self.sections
            ),
            "nodes": bounds(float(s.nodes) for s in self.sections),
        }
        for section in self.sections:
            section.compute_features(context)


@dataclass
class AuctionRecord:
    round_index: int
    section_id: str
    bids: Dict[str, int]
    winners: List[str]
    clearing_price: int


@dataclass
class PlayerState:
    name: str
    budget_remaining: int
    owned_sections: set = field(default_factory=set)
    spend_history: List[int] = field(default_factory=list)
    known_seed_history: List[int] = field(default_factory=list)
    raw_round_scores: List[float] = field(default_factory=list)
    weighted_total: float = 0.0
    graph_points: float = 0.0


class Strategy:
    name = "strategy"
    round_budget_plan = [0.20, 0.23, 0.27, 0.30]

    def section_score(
        self,
        graph: GraphSpec,
        section: SectionSpec,
        me: PlayerState,
        history: List[AuctionRecord],
        round_index: int,
    ) -> float:
        raise NotImplementedError

    def choose_known_seed_count(
        self,
        graph: GraphSpec,
        me: PlayerState,
        round_index: int,
    ) -> int:
        owned = [s for s in graph.sections if s.id in me.owned_sections]
        if not owned:
            return max(0, int(round(0.25 * graph.num_seeds)))

        owned_nodes = sum(s.nodes for s in owned)
        total_nodes = max(1, sum(s.nodes for s in graph.sections))
        coverage = owned_nodes / total_nodes
        positive = sum(max(0.0, s.net_value) for s in owned)
        poison = sum(s.poison_risk for s in owned)
        signal = 0.55 * positive + 0.35 * coverage - 0.40 * poison
        ratio = clamp(0.30 + signal, 0.15, 0.95)
        return int(round(ratio * graph.num_seeds))

    def build_bids(
        self,
        graph: GraphSpec,
        me: PlayerState,
        history: List[AuctionRecord],
        round_index: int,
    ) -> Tuple[Dict[str, int], int]:
        plan = self.round_budget_plan[min(round_index, len(self.round_budget_plan) - 1)]
        round_budget = min(me.budget_remaining, int(math.floor(graph.budget * plan)))
        scores = []
        for section in graph.sections:
            score = self.section_score(graph, section, me, history, round_index)
            if score > 0:
                scores.append((section, score))

        if not scores or round_budget <= 0:
            return ({section.id: 0 for section in graph.sections}, self.choose_known_seed_count(graph, me, round_index))

        scores.sort(key=lambda pair: pair[1], reverse=True)
        top_k = min(len(scores), 4 if graph.num_players <= 2 else 5)
        focus = scores[:top_k]
        total = sum(score for _, score in focus)
        bids = {section.id: 0 for section in graph.sections}

        remaining = round_budget
        for index, (section, score) in enumerate(focus):
            share = score / total if total > 0 else 0.0
            raw = int(round(round_budget * share))
            floor_bid = 1 if score > 0.05 else 0
            if index == len(focus) - 1:
                bid = remaining
            else:
                bid = clamp_int(raw, floor_bid, remaining)
            bids[section.id] = bid
            remaining -= bid

        known_count = self.choose_known_seed_count(graph, me, round_index)
        return bids, known_count


class BalancedROIStrategy(Strategy):
    name = "balanced_roi"
    round_budget_plan = [0.17, 0.21, 0.27, 0.35]

    def section_score(self, graph, section, me, history, round_index):
        expected = expected_price(section.id, history)
        defend = 0.12 if section.id in me.owned_sections and section.net_value > 0.25 else 0.0
        price_pressure = 0.08 * contest_pressure(section.id, history)
        value = 1.25 * section.net_value + 0.25 * section.quality + defend - price_pressure
        return max(0.0, value / max(1.0, expected / 40.0))


class HubSniperStrategy(Strategy):
    name = "hub_sniper"
    round_budget_plan = [0.32, 0.25, 0.23, 0.20]

    def section_score(self, graph, section, me, history, round_index):
        expected = expected_price(section.id, history)
        hub_mass = 0.70 * section.quality + 0.30 * normalize_proxy(section.max_degree)
        defend = 0.25 if section.id in me.owned_sections else 0.0
        return max(0.0, hub_mass + defend - expected / 180.0)

    def choose_known_seed_count(self, graph, me, round_index):
        base = super().choose_known_seed_count(graph, me, round_index)
        return min(graph.num_seeds, max(base, int(round(0.60 * graph.num_seeds)))) if me.owned_sections else base


class PoisonHedgeStrategy(Strategy):
    name = "poison_hedge"
    round_budget_plan = [0.12, 0.16, 0.28, 0.44]

    def section_score(self, graph, section, me, history, round_index):
        expected = expected_price(section.id, history)
        safety = section.net_value - 0.80 * section.poison_risk
        bargain = 0.10 if expected <= 5 else 0.0
        return max(0.0, 1.40 * safety + bargain)

    def choose_known_seed_count(self, graph, me, round_index):
        owned = [s for s in graph.sections if s.id in me.owned_sections]
        if not owned:
            return int(round(0.20 * graph.num_seeds))
        mean_poison = statistics.fmean(s.poison_risk for s in owned)
        mean_net = statistics.fmean(s.net_value for s in owned)
        ratio = clamp(0.20 + 0.65 * mean_net - 0.55 * mean_poison, 0.10, 0.85)
        return int(round(ratio * graph.num_seeds))


class LateHammerStrategy(Strategy):
    name = "late_hammer"
    round_budget_plan = [0.08, 0.14, 0.28, 0.50]

    def section_score(self, graph, section, me, history, round_index):
        expected = expected_price(section.id, history)
        late_bonus = 0.18 * round_index
        underpriced = max(0.0, 0.30 - expected / 160.0)
        defend = 0.08 if section.id in me.owned_sections else 0.0
        return max(0.0, section.net_value + late_bonus + underpriced + defend)


class DenyAndDefendStrategy(Strategy):
    name = "deny_defend"
    round_budget_plan = [0.20, 0.24, 0.26, 0.30]

    def section_score(self, graph, section, me, history, round_index):
        expected = expected_price(section.id, history)
        pressure = contest_pressure(section.id, history)
        if section.id in me.owned_sections:
            return max(0.0, 1.15 * section.net_value + 0.12 * pressure)
        return max(0.0, section.net_value + 0.06 * pressure - expected / 220.0)


class GreedyOpponentStrategy(Strategy):
    name = "ta_greedyish"
    round_budget_plan = [0.28, 0.24, 0.24, 0.24]

    def section_score(self, graph, section, me, history, round_index):
        return max(0.0, 0.75 * section.quality + 0.35 * normalize_proxy(section.max_degree))

    def choose_known_seed_count(self, graph, me, round_index):
        return int(round(0.80 * graph.num_seeds)) if me.owned_sections else int(round(0.30 * graph.num_seeds))


class OpportunisticOpponentStrategy(Strategy):
    name = "ta_opportunisticish"
    round_budget_plan = [0.14, 0.19, 0.28, 0.39]

    def section_score(self, graph, section, me, history, round_index):
        expected = expected_price(section.id, history)
        cheap_bonus = max(0.0, 0.35 - expected / 120.0)
        return max(0.0, section.net_value + cheap_bonus + 0.05 * contest_pressure(section.id, history))

    def choose_known_seed_count(self, graph, me, round_index):
        base = super().choose_known_seed_count(graph, me, round_index)
        return max(1, base - 1) if round_index < 2 else base


STRATEGY_REGISTRY = {
    cls.name: cls
    for cls in [
        BalancedROIStrategy,
        HubSniperStrategy,
        PoisonHedgeStrategy,
        LateHammerStrategy,
        DenyAndDefendStrategy,
        GreedyOpponentStrategy,
        OpportunisticOpponentStrategy,
    ]
}


def normalize(value: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.5
    return (value - lo) / (hi - lo)


def normalize_proxy(value: float) -> float:
    return value / (value + 10.0)


def clamp_int(value: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, value))


def infer_num_seeds_from_graph_name(graph_name: str) -> int:
    try:
        parts = graph_name.split(".")
        if len(parts) >= 2:
            return int(parts[1])
    except (TypeError, ValueError):
        pass
    return 10


def default_num_players_for_graph(graph_name: str) -> int:
    graph_type = str(graph_name).split(".")[0].upper() if graph_name else "G"
    if graph_type in {"G", "O"}:
        return 2
    return 4


def expected_price(section_id: str, history: List[AuctionRecord]) -> float:
    prices = [record.clearing_price for record in history if record.section_id == section_id]
    if not prices:
        return 1.0
    weights = list(range(1, len(prices) + 1))
    return sum(w * p for w, p in zip(weights, prices)) / sum(weights)


def contest_pressure(section_id: str, history: List[AuctionRecord]) -> int:
    return sum(
        1
        for record in history
        if record.section_id == section_id and len(record.winners) >= 1 and sum(b > 0 for b in record.bids.values()) >= 2
    )


def second_price_winners(bids: Dict[str, int]) -> Tuple[List[str], int]:
    positive = sorted(((name, bid) for name, bid in bids.items() if bid > 0), key=lambda pair: pair[1], reverse=True)
    if not positive:
        return [], 0
    top_bid = positive[0][1]
    winners = [name for name, bid in positive if bid == top_bid]
    if len(winners) > 1:
        return winners, top_bid
    clearing_price = positive[1][1] if len(positive) > 1 else 1
    return winners, clearing_price


def rank_to_points(rank: int) -> int:
    return OLYMPIC_POINTS[rank - 1] if 1 <= rank <= len(OLYMPIC_POINTS) else 0


def known_quality(graph: GraphSpec, me: PlayerState) -> Tuple[float, float, float]:
    owned = [section for section in graph.sections if section.id in me.owned_sections]
    if not owned:
        return 0.0, 0.0, 0.0

    total_mass = sum(section.weight_mass for section in owned)
    weighted_signal = sum(section.weight_mass * max(0.0, section.net_value) for section in owned) / max(total_mass, 1e-9)
    weighted_poison = sum(section.weight_mass * section.poison_risk for section in owned) / max(total_mass, 1e-9)
    coverage = sum(section.nodes for section in owned) / max(1, sum(section.nodes for section in graph.sections))
    return weighted_signal, weighted_poison, coverage


def simulate_seed_outcome(
    rng: random.Random,
    graph: GraphSpec,
    me: PlayerState,
    known_seed_count: int,
) -> float:
    signal, poison, coverage = known_quality(graph, me)
    random_seed_count = graph.num_seeds - known_seed_count

    known_effect = known_seed_count * (0.55 + 1.65 * signal + 0.50 * coverage - 0.90 * poison)
    random_effect = random_seed_count * (0.72 + 0.18 * (1.0 - coverage))
    synergy = math.sqrt(max(0.0, known_seed_count)) * max(0.0, signal - 0.35 * poison)
    noise = rng.gauss(0.0, 0.55 * math.sqrt(max(1, graph.num_seeds)))
    return max(0.0, known_effect + random_effect + synergy + noise)


def simulate_graph_roster(
    graph: GraphSpec,
    roster: List[Tuple[str, str]],
    seed_trials: int = DEFAULT_SEED_TRIALS,
    random_seed: int = 0,
) -> Dict:
    rng = random.Random(random_seed)
    strategies = {player_name: STRATEGY_REGISTRY[strategy_name]() for player_name, strategy_name in roster}
    strategy_of = {player_name: strategy_name for player_name, strategy_name in roster}
    players = {player_name: PlayerState(name=player_name, budget_remaining=graph.budget) for player_name, _ in roster}
    history: List[AuctionRecord] = []
    round_summaries = []

    for round_index in range(graph.rounds):
        round_bids: Dict[str, Dict[str, int]] = {}
        known_seed_counts: Dict[str, int] = {}

        for player_name, strategy in strategies.items():
            bids, known_count = strategy.build_bids(graph, players[player_name], history, round_index)
            total_bids = sum(bids.values())
            if total_bids > players[player_name].budget_remaining:
                scale = players[player_name].budget_remaining / max(1, total_bids)
                for section_id, bid in list(bids.items()):
                    bids[section_id] = int(math.floor(bid * scale))
                shortfall = players[player_name].budget_remaining - sum(bids.values())
                if shortfall > 0:
                    order = sorted(bids, key=bids.get, reverse=True)
                    for section_id in order[:shortfall]:
                        bids[section_id] += 1
            round_bids[player_name] = bids
            known_seed_counts[player_name] = clamp_int(known_count, 0, graph.num_seeds)

        round_records = []
        spend_this_round = {player_name: 0 for player_name, _ in roster}

        for section in graph.sections:
            section_bids = {player_name: round_bids[player_name][section.id] for player_name, _ in roster}
            winners, clearing_price = second_price_winners(section_bids)
            actual_winners = []
            for winner in winners:
                if players[winner].budget_remaining >= clearing_price:
                    players[winner].budget_remaining -= clearing_price
                    players[winner].owned_sections.add(section.id)
                    spend_this_round[winner] += clearing_price
                    actual_winners.append(winner)
            record = AuctionRecord(
                round_index=round_index,
                section_id=section.id,
                bids=section_bids,
                winners=actual_winners,
                clearing_price=clearing_price,
            )
            history.append(record)
            round_records.append(record)

        totals = {}
        for player_name, _ in roster:
            total_score = 0.0
            for _ in range(seed_trials):
                total_score += simulate_seed_outcome(rng, graph, players[player_name], known_seed_counts[player_name])
            totals[player_name] = total_score
            players[player_name].known_seed_history.append(known_seed_counts[player_name])
            players[player_name].spend_history.append(spend_this_round[player_name])
            players[player_name].raw_round_scores.append(total_score)

        ranked = sorted(totals.items(), key=lambda pair: pair[1], reverse=True)
        points_this_round = {}
        for rank, (player_name, score) in enumerate(ranked, 1):
            points = rank_to_points(rank)
            weighted_points = ROUND_WEIGHTS[round_index] * points
            players[player_name].graph_points += points
            players[player_name].weighted_total += weighted_points
            points_this_round[player_name] = {
                "player": player_name,
                "strategy": strategy_of[player_name],
                "raw_score": round(score, 3),
                "rank": rank,
                "olympic_points": points,
                "weighted_points": round(weighted_points, 3),
                "known_seed_count": known_seed_counts[player_name],
                "budget_remaining": players[player_name].budget_remaining,
                "owned_sections": sorted(players[player_name].owned_sections),
            }

        round_summaries.append(
            {
                "round": round_index + 1,
                "auction_results": [
                    {
                        "section_id": record.section_id,
                        "bids": record.bids,
                        "winners": record.winners,
                        "clearing_price": record.clearing_price,
                    }
                    for record in round_records
                ],
                "standings": points_this_round,
            }
        )

    final_rankings = sorted(
        (
            {
                "player": player_name,
                "strategy": strategy_of[player_name],
                "weighted_total": round(player.weighted_total, 3),
                "graph_points": player.graph_points,
                "budget_remaining": player.budget_remaining,
                "owned_sections": sorted(player.owned_sections),
                "avg_raw_round_score": round(statistics.fmean(player.raw_round_scores), 3),
                "known_seed_history": player.known_seed_history,
                "spend_history": player.spend_history,
            }
            for player_name, player in players.items()
        ),
        key=lambda row: (row["weighted_total"], row["graph_points"], row["avg_raw_round_score"]),
        reverse=True,
    )

    return {
        "graph_name": graph.graph_name,
        "rounds": graph.rounds,
        "num_players": graph.num_players,
        "num_seeds": graph.num_seeds,
        "seed_trials": seed_trials,
        "rankings": final_rankings,
        "round_summaries": round_summaries,
        "section_summary": [
            {
                "id": s.id,
                "nodes": s.nodes,
                "unique_edges": s.unique_edges,
                "max_degree": s.max_degree,
                "avg_degree": round(s.avg_degree, 3),
                "density": round(s.density, 6),
                "quality": round(s.quality, 3),
                "poison_risk": round(s.poison_risk, 3),
                "net_value": round(s.net_value, 3),
            }
            for s in sorted(graph.sections, key=lambda item: item.net_value, reverse=True)
        ],
    }


def simulate_graph(
    graph: GraphSpec,
    strategy_names: List[str],
    seed_trials: int = DEFAULT_SEED_TRIALS,
    random_seed: int = 0,
) -> Dict:
    roster = [(name, name) for name in strategy_names]
    return simulate_graph_roster(graph=graph, roster=roster, seed_trials=seed_trials, random_seed=random_seed)


def load_history_records(items: Optional[List[Dict]]) -> List[AuctionRecord]:
    records: List[AuctionRecord] = []
    for item in items or []:
        records.append(
            AuctionRecord(
                round_index=item.get("round_index", max(0, int(item.get("round", 1)) - 1)),
                section_id=item["section_id"],
                bids=item.get("bids", {}),
                winners=item.get("winners", []),
                clearing_price=int(item["clearing_price"]),
            )
        )
    return records


def suggest_for_round(
    graph: GraphSpec,
    strategy_name: str,
    round_index: int,
    owned_sections: List[str],
    budget_remaining: Optional[int] = None,
    history: Optional[List[Dict]] = None,
) -> Dict:
    strategy = STRATEGY_REGISTRY[strategy_name]()
    me = PlayerState(
        name=strategy_name,
        budget_remaining=graph.budget if budget_remaining is None else budget_remaining,
        owned_sections=set(owned_sections),
    )
    records = load_history_records(history)
    bids, known_count = strategy.build_bids(graph, me, records, round_index)
    sorted_sections = sorted(graph.sections, key=lambda sec: (bids[sec.id], sec.net_value), reverse=True)
    return {
        "graph_name": graph.graph_name,
        "strategy": strategy_name,
        "round": round_index + 1,
        "budget_remaining": me.budget_remaining,
        "owned_sections": sorted(me.owned_sections),
        "known_seed_count": known_count,
        "random_seed_count": graph.num_seeds - known_count,
        "total_planned_bid": sum(bids.values()),
        "recommended_bids": [
            {
                "section_id": s.id,
                "bid": bids[s.id],
                "quality": round(s.quality, 3),
                "poison_risk": round(s.poison_risk, 3),
                "net_value": round(s.net_value, 3),
                "expected_price": round(expected_price(s.id, records), 3),
            }
            for s in sorted_sections
        ],
        "submission": {
            "known_seed_count": known_count,
            "random_seed_count": graph.num_seeds - known_count,
            "bids": {s.id: bids[s.id] for s in sorted_sections},
        },
    }


def run_tournament(
    graph: GraphSpec,
    strategy_names: List[str],
    seed_trials: int,
    replications: int,
    random_seed: int,
) -> Dict:
    aggregate = {name: [] for name in strategy_names}
    replication_summaries = []

    for rep in range(replications):
        summary = simulate_graph(
            graph=graph,
            strategy_names=strategy_names,
            seed_trials=seed_trials,
            random_seed=random_seed + rep,
        )
        replication_summaries.append(summary)
        for row in summary["rankings"]:
            aggregate[row["strategy"]].append(row)

    final = []
    for name, rows in aggregate.items():
        final.append(
            {
                "strategy": name,
                "avg_weighted_total": round(statistics.fmean(r["weighted_total"] for r in rows), 3),
                "avg_graph_points": round(statistics.fmean(r["graph_points"] for r in rows), 3),
                "avg_budget_remaining": round(statistics.fmean(r["budget_remaining"] for r in rows), 3),
                "avg_raw_round_score": round(statistics.fmean(r["avg_raw_round_score"] for r in rows), 3),
                "win_count": sum(1 for s in replication_summaries if s["rankings"][0]["strategy"] == name),
            }
        )
    final.sort(key=lambda row: (row["avg_weighted_total"], row["win_count"], row["avg_graph_points"]), reverse=True)

    return {
        "graph_name": graph.graph_name,
        "replications": replications,
        "seed_trials": seed_trials,
        "strategies": final,
        "last_replication": replication_summaries[-1] if replication_summaries else None,
    }


def build_candidate_roster(candidate_name: str, num_players: int) -> List[Tuple[str, str]]:
    roster: List[Tuple[str, str]] = [("candidate", candidate_name)]
    opponent_slots = max(1, num_players - 1)
    for idx in range(opponent_slots):
        strategy_name = OPPONENT_ARCHETYPES[idx % len(OPPONENT_ARCHETYPES)]
        roster.append((f"opp{idx + 1}", strategy_name))
    return roster


def rank_policies_from_metadata(
    graph: GraphSpec,
    candidate_names: List[str],
    seed_trials: int,
    replications: int,
    random_seed: int,
) -> Dict:
    evaluations = []
    for offset, candidate_name in enumerate(candidate_names):
        roster = build_candidate_roster(candidate_name, graph.num_players)
        rows = []
        wins = 0
        for rep in range(replications):
            summary = simulate_graph_roster(
                graph=graph,
                roster=roster,
                seed_trials=seed_trials,
                random_seed=random_seed + 1000 * offset + rep,
            )
            candidate_row = next(row for row in summary["rankings"] if row["player"] == "candidate")
            rows.append(candidate_row)
            if summary["rankings"][0]["player"] == "candidate":
                wins += 1
        evaluations.append(
            {
                "strategy": candidate_name,
                "avg_weighted_total": round(statistics.fmean(r["weighted_total"] for r in rows), 3),
                "avg_graph_points": round(statistics.fmean(r["graph_points"] for r in rows), 3),
                "avg_budget_remaining": round(statistics.fmean(r["budget_remaining"] for r in rows), 3),
                "avg_raw_round_score": round(statistics.fmean(r["avg_raw_round_score"] for r in rows), 3),
                "win_count": wins,
            }
        )
    evaluations.sort(
        key=lambda row: (row["avg_weighted_total"], row["win_count"], row["avg_graph_points"], row["avg_raw_round_score"]),
        reverse=True,
    )
    return {
        "graph_name": graph.graph_name,
        "replications": replications,
        "seed_trials": seed_trials,
        "candidates": evaluations,
        "selected_strategy": evaluations[0]["strategy"] if evaluations else None,
    }


def load_graph(path: Path) -> GraphSpec:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return GraphSpec.from_dict(payload)


def load_round_request(path: Path) -> Dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    graph = GraphSpec.from_dict(payload)
    return {
        "graph": graph,
        "graph_name": graph.graph_name,
        "round_number": int(payload.get("round", 1)),
        "budget_remaining": int(payload.get("budget_remaining", graph.budget)),
        "owned_sections": payload.get("owned_sections", []),
        "history": payload.get("history", []),
        "raw_payload": payload,
    }


def autobid_from_round_request(
    round_request: Dict,
    candidate_names: List[str],
    seed_trials: int,
    replications: int,
    random_seed: int,
) -> Dict:
    graph: GraphSpec = round_request["graph"]
    ranking = rank_policies_from_metadata(
        graph=graph,
        candidate_names=candidate_names,
        seed_trials=seed_trials,
        replications=replications,
        random_seed=random_seed,
    )
    selected = ranking["selected_strategy"]
    if selected is None:
        raise ValueError("No candidate strategies were available for autobid.")
    suggestion = suggest_for_round(
        graph=graph,
        strategy_name=selected,
        round_index=max(0, round_request["round_number"] - 1),
        owned_sections=round_request["owned_sections"],
        budget_remaining=round_request["budget_remaining"],
        history=round_request["history"],
    )
    suggestion["policy_ranking"] = ranking["candidates"]
    suggestion["selected_strategy"] = selected
    return suggestion


def write_template_json(path: Path) -> None:
    payload = {
        "graph_name": "G.10.demo",
        "num_players": 2,
        "round": 1,
        "budget_remaining": 1000,
        "owned_sections": [],
        "history": [],
        "sections": [
            {"id": "S0", "nodes": 120, "unique_edges": 410, "max_degree": 33},
            {"id": "S1", "nodes": 90, "unique_edges": 320, "max_degree": 28},
            {"id": "S2", "nodes": 140, "unique_edges": 180, "max_degree": 12},
            {"id": "S3", "nodes": 70, "unique_edges": 220, "max_degree": 31},
            {"id": "S4", "nodes": 110, "unique_edges": 140, "max_degree": 10},
            {"id": "S5", "nodes": 160, "unique_edges": 500, "max_degree": 41},
            {"id": "S6", "nodes": 80, "unique_edges": 260, "max_degree": 36},
            {"id": "S7", "nodes": 105, "unique_edges": 150, "max_degree": 9},
            {"id": "S8", "nodes": 95, "unique_edges": 290, "max_degree": 24},
            {"id": "S9", "nodes": 130, "unique_edges": 170.5, "max_degree": 11},
        ],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Metadata-only Pandemaniac++ bidding simulator")
    subparsers = parser.add_subparsers(dest="command", required=True)

    template_parser = subparsers.add_parser("template", help="Write an example graph metadata JSON file")
    template_parser.add_argument("--output", type=Path, default=Path("example_graph_state.json"))

    tournament_parser = subparsers.add_parser("tournament", help="Run a strategy tournament on graph metadata")
    tournament_parser.add_argument("--input", type=Path, required=True, help="Graph metadata JSON")
    tournament_parser.add_argument(
        "--strategies",
        nargs="+",
        default=list(STRATEGY_REGISTRY.keys()),
        choices=list(STRATEGY_REGISTRY.keys()),
        help="Strategies to compare",
    )
    tournament_parser.add_argument("--seed-trials", type=int, default=DEFAULT_SEED_TRIALS)
    tournament_parser.add_argument("--replications", type=int, default=DEFAULT_REPLICATIONS)
    tournament_parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    tournament_parser.add_argument("--output", type=Path, default=None)

    suggest_parser = subparsers.add_parser("suggest", help="Suggest bids for one round and one strategy")
    suggest_parser.add_argument("--input", type=Path, required=True, help="Graph metadata JSON")
    suggest_parser.add_argument("--strategy", required=True, choices=list(STRATEGY_REGISTRY.keys()))
    suggest_parser.add_argument("--round", dest="round_number", type=int, required=True, help="1-indexed round number")
    suggest_parser.add_argument("--owned", nargs="*", default=[], help="Section IDs you already own")
    suggest_parser.add_argument("--budget-remaining", type=int, default=None)
    suggest_parser.add_argument("--history", type=Path, default=None, help="Optional prior-round auction history JSON")
    suggest_parser.add_argument("--output", type=Path, default=None)

    autobid_parser = subparsers.add_parser(
        "autobid",
        help="Rank user policies from metadata, pick the best one, and emit bids for the current round",
    )
    autobid_parser.add_argument("--input", type=Path, required=True, help="Full round-request JSON")
    autobid_parser.add_argument(
        "--candidates",
        nargs="+",
        default=USER_POLICY_NAMES,
        choices=USER_POLICY_NAMES,
        help="Candidate user policies to rank before generating bids",
    )
    autobid_parser.add_argument("--seed-trials", type=int, default=DEFAULT_SEED_TRIALS)
    autobid_parser.add_argument("--replications", type=int, default=DEFAULT_REPLICATIONS)
    autobid_parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    autobid_parser.add_argument("--output", type=Path, default=None)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "template":
        write_template_json(args.output)
        print(f"Wrote template graph metadata to {args.output}")
        return

    if args.command == "tournament":
        graph = load_graph(args.input)
        summary = run_tournament(
            graph=graph,
            strategy_names=args.strategies,
            seed_trials=args.seed_trials,
            replications=args.replications,
            random_seed=args.random_seed,
        )
        text = json.dumps(summary, indent=2)
        if args.output:
            args.output.write_text(text, encoding="utf-8")
            print(f"Saved tournament summary to {args.output}")
        else:
            print(text)
        return

    if args.command == "suggest":
        graph = load_graph(args.input)
        history = None
        if args.history:
            history = json.loads(args.history.read_text(encoding="utf-8"))
        summary = suggest_for_round(
            graph=graph,
            strategy_name=args.strategy,
            round_index=max(0, args.round_number - 1),
            owned_sections=args.owned,
            budget_remaining=args.budget_remaining,
            history=history,
        )
        text = json.dumps(summary, indent=2)
        if args.output:
            args.output.write_text(text, encoding="utf-8")
            print(f"Saved recommendation to {args.output}")
        else:
            print(text)
        return

    if args.command == "autobid":
        round_request = load_round_request(args.input)
        summary = autobid_from_round_request(
            round_request=round_request,
            candidate_names=args.candidates,
            seed_trials=args.seed_trials,
            replications=args.replications,
            random_seed=args.random_seed,
        )
        text = json.dumps(summary, indent=2)
        if args.output:
            args.output.write_text(text, encoding="utf-8")
            print(f"Saved autobid recommendation to {args.output}")
        else:
            print(text)
        return


if __name__ == "__main__":
    main()
