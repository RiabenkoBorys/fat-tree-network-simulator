import itertools
from dataclasses import dataclass

import networkx as nx
import numpy as np

from constants import NODE_AGGREGATION, NODE_HOST, NODE_LEAF, NODE_SPINE
from structure import FatTreeStructure

# Захист від занадто великих топологій (пам'ять і час побудови)
MAX_NODES = 100000


@dataclass
class FatTreeConfig:
    levels: int = 3               # кількість рівнів комутаторів (2, 3 або 4)
    ports_per_switch: int = 4     # кількість портів комутатора k (парне число)


def level_kind(level, levels):
    # Тип вузла за номером рівня: 0 - host, 1 - leaf, останній - spine, решта - aggregation
    if level == 0:
        return NODE_HOST
    if level == 1:
        return NODE_LEAF
    if level == levels:
        return NODE_SPINE
    return NODE_AGGREGATION


def node_name(level, levels, index):
    kind = level_kind(level, levels)
    if kind == NODE_HOST:
        return f"H_{index}"
    if kind == NODE_LEAF:
        return f"L_{index}"
    if kind == NODE_SPINE:
        return f"S_{index}"
    return f"A{level}_{index}"


def link_type_label(link_type, levels):
    # "L1-L2" -> "L1-L2 (leaf-aggregation)"
    lower, upper = (int(part[1:]) for part in link_type.split("-"))
    return f"{link_type} ({level_kind(lower, levels)}-{level_kind(upper, levels)})"


def host_sort_key(host_name):
    # H_12 -> 12, щоб хости сортувались як числа
    return int(host_name.split("_")[1])


def fat_tree_size(config):
    # Кількість вузлів на кожному рівні (без побудови графа)
    if config.levels < 2:
        raise ValueError("Потрібно мінімум 2 рівні")
    if config.ports_per_switch < 2 or config.ports_per_switch % 2:
        raise ValueError("Кількість портів має бути парною (мін. 2)")
    half = config.ports_per_switch // 2
    counts = {0: 2 * half ** config.levels}
    for level in range(1, config.levels):
        counts[level] = 2 * half ** (config.levels - 1)
    counts[config.levels] = half ** (config.levels - 1)
    return counts


def build_fat_tree(config: FatTreeConfig) -> nx.Graph:
    counts = fat_tree_size(config)
    if sum(counts.values()) > MAX_NODES:
        raise ValueError(f"Забагато вузлів ({sum(counts.values())}, максимум {MAX_NODES}). Зменш рівні або порти.")

    levels = config.levels
    half = config.ports_per_switch // 2

    # Побудова за схемою XGFT: у вузла рівня i є "адреса" з цифр.
    #   children_count[j] - скільки дітей має вузол рівня j-1 -> j (цифра a_j)
    #   parents_count[j]  - скільки батьків у вузла рівня j-1 на рівні j (цифра b_j)
    children_count = [0] + [half] * (levels - 1) + [config.ports_per_switch]
    parents_count = [0, 1] + [half] * (levels - 1)

    graph = nx.Graph(config=config)
    node_by_label = [dict() for _ in range(levels + 1)]   # адреса -> (ім'я, номер вузла)

    names, node_levels = [], []
    digit_rows_by_level = []   # цифри a_(level+1)..a_L кожного вузла рівня (для масиву digits)

    for level in range(levels + 1):
        a_ranges = [range(children_count[j]) for j in range(levels, level, -1)]
        b_ranges = [range(parents_count[j]) for j in range(1, level + 1)]
        kind = level_kind(level, levels)
        index = 0
        digit_rows = []
        for a_reversed in itertools.product(*a_ranges):
            a_digits = a_reversed[::-1]
            for b_digits in itertools.product(*b_ranges):
                name = node_name(level, levels, index)
                graph.add_node(name, kind=kind, level=level, index=index)
                node_by_label[level][(a_digits, b_digits)] = (name, len(names))
                names.append(name)
                node_levels.append(level)
                digit_rows.append(a_digits)
                index += 1
        digit_rows_by_level.append(digit_rows)

    # Лінки між сусідніми рівнями: вузол з'єднаний з батьками, у яких збігаються решта цифр адреси
    edge_u, edge_v, edge_levels = [], [], []
    for level in range(levels):
        link_type = f"L{level}-L{level + 1}"
        upper_labels = node_by_label[level + 1]
        for (a_digits, b_digits), (lower_name, lower_index) in node_by_label[level].items():
            parent_a_digits = a_digits[1:]
            for new_b_digit in range(parents_count[level + 1]):
                upper_name, upper_index = upper_labels[(parent_a_digits, b_digits + (new_b_digit,))]
                graph.add_edge(lower_name, upper_name, link_type=link_type, level=level)
                edge_u.append(lower_index)
                edge_v.append(upper_index)
                edge_levels.append(level)

    # Числова структура для швидких обчислень і для вигляду "Структура"
    digits = np.full((len(names), levels + 1), -1, dtype=np.int16)
    start = 0
    for level, digit_rows in enumerate(digit_rows_by_level):
        if digit_rows and level < levels:
            digits[start:start + len(digit_rows), level + 1:levels + 1] = np.array(digit_rows, dtype=np.int16)
        start += len(digit_rows)
    graph.graph["structure"] = FatTreeStructure(
        levels, names, np.array(node_levels, dtype=np.int8), digits,
        np.array(edge_u, dtype=np.int32), np.array(edge_v, dtype=np.int32), np.array(edge_levels, dtype=np.int8),
        children_count, parents_count)

    return graph


def get_nodes_by_kind(graph, kind):
    return [node for node, data in graph.nodes(data=True) if data["kind"] == kind]
