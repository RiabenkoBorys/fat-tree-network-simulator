import itertools
import random
from collections import Counter

import networkx as nx
import numpy as np

from structure import bfs_parents
from topology import host_sort_key, link_type_label


def format_path(path):
    return " -> ".join(path)


def build_traffic_pairs(hosts, mode="shift", shift_offset=1, custom_pairs=None, seed=None):
    # Пари (відправник, отримувач) для all-to-all:
    #   full - кожен з кожним, shift - зсув на shift_offset,
    #   random - випадкова перестановка, custom - власний словник {src: dst}
    hosts = sorted(hosts, key=host_sort_key)
    if mode == "full":
        return [(src, dst) for src in hosts for dst in hosts if src != dst]
    if mode == "shift":
        return [(hosts[i], hosts[(i + shift_offset) % len(hosts)]) for i in range(len(hosts))]
    if mode == "random":
        rng = random.Random(seed)
        shuffled = hosts[:]
        while True:
            rng.shuffle(shuffled)
            if all(src != dst for src, dst in zip(hosts, shuffled)):
                return list(zip(hosts, shuffled))
    if mode == "custom":
        return list(custom_pairs.items())
    raise ValueError(f"Невідомий режим: {mode}")


def summarize_link_load(graph, paths, disabled_nodes=()):
    # Скільки маршрутів проходить через лінки кожного рівня. Лінки повнодуплексні, тому кожен напрямок
    # лінка рахується окремо. Додатково оцінюється θ - частка лінійної швидкості, яку може віддавати
    # кожен хост, поки найзавантаженіший напрямок лінка не насититься.
    structure = graph.graph["structure"]
    levels = graph.graph["config"].levels
    node_count = structure.node_count
    index_of = structure.index_of

    hop_from, hop_to = [], []
    for path in paths:
        indices = [index_of[node] for node in path]
        hop_from.extend(indices[:-1])
        hop_to.extend(indices[1:])
    hop_from, hop_to = np.array(hop_from, dtype=np.int64), np.array(hop_to, dtype=np.int64)
    used_codes, used_counts = np.unique(hop_from * node_count + hop_to, return_counts=True)

    alive = structure.alive_mask(disabled_nodes)
    keep = structure.alive_edges(alive)
    edge_u, edge_v = structure.edge_u[keep].astype(np.int64), structure.edge_v[keep].astype(np.int64)
    link_codes = np.concatenate([edge_u * node_count + edge_v, edge_v * node_count + edge_u])
    link_levels = np.concatenate([structure.edge_levels[keep], structure.edge_levels[keep]])
    position = np.minimum(np.searchsorted(used_codes, link_codes), max(len(used_codes) - 1, 0))
    load = np.where(used_codes[position] == link_codes, used_counts[position], 0) if len(used_codes) else np.zeros(len(link_codes), dtype=int)

    lines = []
    for level in range(levels):
        level_load = load[link_levels == level]
        if len(level_load):
            lines.append(f"  {link_type_label(f'L{level}-L{level + 1}', levels)}: макс={level_load.max()}, "
                         f"сер={level_load.mean():.2f}, не використано {int((level_load == 0).sum())}/{len(level_load)}")
    flows_per_host = max(Counter(path[0] for path in paths).values())
    if load.max() > 0:
        lines.append(f"  оцінка θ (пропускна здатність на хост): {100 * min(1.0, flows_per_host / load.max()):.0f}% "
                     f"від лінійної швидкості (1 шлях на потік)")
    return "\n".join(lines)


def random_shortest_path(graph, source, target, rng):
    # Випадковий серед найкоротших маршрутів (аналог ECMP): двосторонній обхід по шарах,
    # потім від вузла зустрічі випадково обираємо "батьків" до джерела і до цілі.
    if source == target:
        return [source]
    toward_source = {source: []}   # вузол -> з яких вузлів минулого шару до нього дійшли (з боку джерела)
    toward_target = {target: []}   # те саме з боку цілі
    forward_frontier, backward_frontier = [source], [target]
    meeting_nodes = []

    while forward_frontier and backward_frontier and not meeting_nodes:
        # Розширюємо менший фронт (так швидше)
        expand_forward = len(forward_frontier) <= len(backward_frontier)
        frontier = forward_frontier if expand_forward else backward_frontier
        visited = toward_source if expand_forward else toward_target
        other_visited = toward_target if expand_forward else toward_source

        new_layer = {}
        for node in frontier:
            for neighbor in graph[node]:
                if neighbor not in visited:
                    new_layer.setdefault(neighbor, []).append(node)
        visited.update(new_layer)
        if expand_forward:
            forward_frontier = list(new_layer)
        else:
            backward_frontier = list(new_layer)
        meeting_nodes = [node for node in new_layer if node in other_visited]

    if not meeting_nodes:
        raise nx.NetworkXNoPath(f"Немає шляху між {source} і {target}")

    middle = rng.choice(meeting_nodes)
    path_to_source = [middle]
    while toward_source[path_to_source[-1]]:
        path_to_source.append(rng.choice(toward_source[path_to_source[-1]]))
    path_to_target = []
    node = middle
    while toward_target[node]:
        node = rng.choice(toward_target[node])
        path_to_target.append(node)
    return path_to_source[::-1] + path_to_target


def paths_from_tree(structure, parent, source, targets, reverse):
    # Маршрути до кожної цілі за деревом батьків (parent), побудованим від source
    names = structure.names
    result = []
    for target in targets:
        if target != source and parent[target] < 0:
            result.append([])
            continue
        path = [target]
        while path[-1] != source:
            path.append(int(parent[path[-1]]))
        path = [names[i] for i in path]
        result.append(path if reverse else path[::-1])
    return result


def compute_group_paths(graph, pairs, alternatives, balanced=False, previous_paths=None, disabled_nodes=()):
    # Для кожної пари (відправник, отримувач) повертає список маршрутів:
    #   alternatives == 1 - один найкоротший маршрут
    #   alternatives > 1  - кілька найкоротших маршрутів без повторів вузлів (від коротших до довших)
    #   balanced=True     - серед найкоротших маршрутів вибирається випадковий (для all-to-all),
    #                       а маршрут з previous_paths, який ще працює, лишається без змін
    # Якщо маршруту немає (вузол вимкнений або мережа розпалася) - порожній список.
    # Для великих мереж (є масиви graph.graph["structure"]) використовуються швидкі векторні методи.
    result = {}
    structure = graph.graph.get("structure")
    sources = {source for source, _ in pairs}
    targets = {target for _, target in pairs}
    disabled = set(disabled_nodes)

    # one-to-all / all-to-one: один обхід графа замість окремого пошуку для кожної пари
    if alternatives <= 1 and not balanced and len(pairs) > 1 and (len(sources) == 1 or len(targets) == 1):
        root = next(iter(sources)) if len(sources) == 1 else next(iter(targets))
        if root in disabled or root not in graph:
            return {pair: [] for pair in pairs}
        if structure is not None:
            alive = structure.alive_mask(disabled)
            indptr, indices = structure.build_csr(alive)
            parent = bfs_parents(indptr, indices, structure.index_of[root], structure.node_count)
            others = [pair[1] if len(sources) == 1 else pair[0] for pair in pairs]
            paths = paths_from_tree(structure, parent, structure.index_of[root],
                                    [structure.index_of[node] for node in others], reverse=len(sources) != 1)
            for pair, path in zip(pairs, paths):
                result[pair] = [path] if path else []
            return result
        tree = nx.single_source_shortest_path(graph, root)
        for pair in pairs:
            other = pair[1] if len(sources) == 1 else pair[0]
            path = tree.get(other)
            result[pair] = [path if len(sources) == 1 else path[::-1]] if path else []
        return result

    todo = list(pairs)
    # all-to-all: маршрути між хостами за формулою fat-tree, усі пари одразу
    if balanced and alternatives <= 1 and structure is not None:
        todo = []
        index_of, levels = structure.index_of, structure.node_levels
        fast_pairs = []
        for pair in pairs:
            source, target = pair
            old_paths = previous_paths.get(pair) if previous_paths else None
            if old_paths and not any(node in disabled for node in old_paths[0]):
                result[pair] = old_paths   # маршрут ще працює - не чіпаємо
            elif source in disabled or target in disabled:
                result[pair] = []
            elif levels[index_of[source]] == 0 and levels[index_of[target]] == 0 and source != target:
                fast_pairs.append(pair)
            else:
                todo.append(pair)
        if fast_pairs:
            alive = structure.alive_mask(disabled)
            found = structure.ecmp_paths([index_of[p[0]] for p in fast_pairs], [index_of[p[1]] for p in fast_pairs],
                                         alive, seed=len(pairs))
            names = structure.names
            for pair, row in zip(fast_pairs, found):
                if row is None:
                    todo.append(pair)      # формула не знайшла (багато відмов) - шукаємо по графу
                else:
                    result[pair] = [[names[i] for i in row]]

    for source, target in todo:
        if source not in graph or target not in graph:
            result[(source, target)] = []
            continue
        if balanced and previous_paths:
            old_paths = previous_paths.get((source, target))
            if old_paths and all(node in graph for node in old_paths[0]):
                result[(source, target)] = old_paths
                continue
        try:
            if balanced:
                rng = random.Random(f"{source}>{target}")   # той самий вибір для тієї самої пари
                result[(source, target)] = [random_shortest_path(graph, source, target, rng)]
            elif alternatives > 1:
                result[(source, target)] = list(
                    itertools.islice(nx.shortest_simple_paths(graph, source, target), alternatives)
                )
            else:
                result[(source, target)] = [nx.shortest_path(graph, source, target)]
        except nx.NetworkXNoPath:
            result[(source, target)] = []
    return result
