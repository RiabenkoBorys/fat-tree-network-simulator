import random

import networkx as nx
import numpy as np

from constants import NODE_AGGREGATION, NODE_HOST, NODE_LEAF, NODE_SPINE
from structure import bfs_distances, bfs_path_counts, component_labels
from topology import FatTreeConfig, build_fat_tree, level_kind, link_type_label

# Для мереж більших за цей розмір точні метрики відстаней (від кожного вузла) занадто повільні,
# тому вони рахуються за вибіркою вузлів
EXACT_METRICS_MAX_NODES = 2000
SAMPLE_SOURCES = 40
# Макс. розмір мережі для бісекції без scipy (на чистому NetworkX це повільно)
BISECTION_NETWORKX_MAX_NODES = 12000


def bisection_flow(structure, alive, hosts):
    # Пропускна здатність бісекції: максимальний потік (кожен лінк = 1) між першою і другою половиною
    # живих хостів. У повному fat-tree це hosts/2 (100%). Повертає (потік, half) або None,
    # якщо мережа завелика для обчислення без scipy.
    half = len(hosts) // 2
    if half == 0:
        return None
    first, second = hosts[:half], hosts[half:]
    keep = structure.alive_edges(alive)
    edge_u, edge_v = structure.edge_u[keep], structure.edge_v[keep]
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import maximum_flow
    except ImportError:
        csr_matrix = None

    if csr_matrix is not None:
        # Швидкий варіант (C-код scipy)
        node_count = structure.node_count
        source, sink = node_count, node_count + 1
        big = len(hosts)
        rows = np.concatenate([edge_u, edge_v, np.full(len(first), source), second])
        columns = np.concatenate([edge_v, edge_u, first, np.full(len(second), sink)])
        capacity = np.concatenate([np.ones(2 * len(edge_u)), np.full(len(first) + len(second), big)]).astype(np.int32)
        matrix = csr_matrix((capacity, (rows, columns)), shape=(node_count + 2, node_count + 2))
        matrix.sum_duplicates()
        matrix.sort_indices()
        return int(maximum_flow(matrix, source, sink).flow_value), half

    if structure.node_count > BISECTION_NETWORKX_MAX_NODES:
        return None
    flow_graph = nx.Graph()
    flow_graph.add_edges_from(zip(edge_u.tolist(), edge_v.tolist()), capacity=1)
    flow_graph.add_edges_from(("source", int(host)) for host in first)    # без capacity = необмежена
    flow_graph.add_edges_from((int(host), "sink") for host in second)
    return int(nx.maximum_flow_value(flow_graph, "source", "sink")), half


def distance_statistics(structure, alive, indptr, indices, component_nodes, host_nodes, exact, seed=0):
    # Відстані по найбільшій компоненті: діаметр, радіус, середня відстань, а також між хостами.
    # exact=True - обхід від кожного вузла; інакше від випадкової вибірки (результат - оцінка).
    rng = random.Random(seed)
    node_count = structure.node_count
    if exact:
        sources = list(component_nodes)
    else:
        host_sample = rng.sample(list(host_nodes), min(SAMPLE_SOURCES // 2 + SAMPLE_SOURCES // 4, len(host_nodes)))
        others = rng.sample(list(component_nodes), min(SAMPLE_SOURCES // 4, len(component_nodes)))
        sources = host_sample + others

    in_component = np.zeros(node_count, dtype=bool)
    in_component[component_nodes] = True
    host_mask = np.zeros(node_count, dtype=bool)
    host_mask[host_nodes] = True
    host_set = set(int(h) for h in host_nodes)

    eccentricities, total_distance, pairs_count = [], 0, 0
    host_max, host_total, host_pairs = 0, 0, 0
    for source in sources:
        distance = bfs_distances(indptr, indices, int(source), node_count)
        reachable = distance[in_component]
        eccentricities.append(int(reachable.max()))
        total_distance += int(reachable.sum())
        pairs_count += len(reachable) - 1
        if int(source) in host_set:
            to_hosts = distance[host_mask]
            host_max = max(host_max, int(to_hosts.max()))
            host_total += int(to_hosts.sum())
            host_pairs += len(to_hosts) - 1
    return {
        "diameter": max(eccentricities), "radius": min(eccentricities),
        "average": total_distance / pairs_count if pairs_count else 0.0,
        "host_diameter": host_max if host_pairs else None,
        "host_average": host_total / host_pairs if host_pairs else None,
    }


def minimal_path_counts(indptr, indices, node_count, host_nodes, sample_pairs=100, seed=0):
    # Скільки різних найкоротших маршрутів між парами хостів (вибірка випадкових пар);
    # рахується обходом з підрахунком шляхів, без перебору самих маршрутів
    if len(host_nodes) < 2:
        return []
    rng = random.Random(seed)
    targets_by_source = {}
    for _ in range(sample_pairs):
        source, target = rng.sample(list(host_nodes), 2)
        targets_by_source.setdefault(int(source), []).append(int(target))
    counts = []
    for source, targets in targets_by_source.items():
        _, paths = bfs_path_counts(indptr, indices, source, node_count)
        counts.extend(int(paths[target]) for target in targets)
    return counts


def compute_topology_metrics(graph, disabled_nodes=(), compute_edge_connectivity=True):
    # graph - повна топологія (з масивами graph.graph["structure"]); disabled_nodes - імена вимкнених вузлів
    structure = graph.graph["structure"]
    config = graph.graph["config"]
    levels = config.levels
    node_count = structure.node_count
    node_levels = structure.node_levels
    alive = structure.alive_mask(disabled_nodes)
    metrics = {}
    if not alive.any():
        metrics["Вузлів"] = 0
        return metrics

    keep = structure.alive_edges(alive)
    edge_u, edge_v = structure.edge_u[keep], structure.edge_v[keep]
    degree = np.bincount(np.concatenate([edge_u, edge_v]), minlength=node_count)
    indptr, indices = structure.build_csr(alive)

    alive_count = int(alive.sum())
    host_nodes = np.flatnonzero(alive & (node_levels == 0))
    switch_mask = alive & (node_levels > 0)
    is_large = alive_count > EXACT_METRICS_MAX_NODES
    if is_large:
        metrics["Режим відстаней"] = f"оцінка за вибіркою ({alive_count} вузлів - велика мережа)"

    # Склад мережі і вартість
    metrics["Хостів"] = len(host_nodes)
    metrics["Комутаторів (усього)"] = int(switch_mask.sum())
    for level in range(1, levels + 1):
        level_count = int((alive & (node_levels == level)).sum())
        if level_count:
            metrics[f"  рівень {level} ({level_kind(level, levels)})"] = level_count
    link_counts = np.bincount(structure.edge_levels[keep], minlength=levels)
    metrics["Усього лінків"] = int(keep.sum())
    for level in range(levels):
        if link_counts[level]:
            metrics[f"  {link_type_label(f'L{level}-L{level + 1}', levels)}"] = int(link_counts[level])
    metrics["Портів комутаторів (усього)"] = int(degree[switch_mask].sum())
    if len(host_nodes):
        metrics["Портів комутаторів на 1 хост"] = round(int(degree[switch_mask].sum()) / len(host_nodes), 3)
        metrics["Комутаторів на 1 хост"] = round(int(switch_mask.sum()) / len(host_nodes), 3)
        metrics["Лінків на 1 хост"] = round(int(keep.sum()) / len(host_nodes), 3)
    metrics["Щільність графа"] = round(2 * int(keep.sum()) / (alive_count * (alive_count - 1)), 6) if alive_count > 1 else 0

    # Ступені вузлів по типах і radix комутатора
    for kind in (NODE_HOST, NODE_LEAF, NODE_AGGREGATION, NODE_SPINE):
        kind_mask = alive & np.array([level_kind(int(lv), levels) == kind for lv in range(levels + 1)])[node_levels]
        if kind_mask.any():
            degrees = degree[kind_mask]
            metrics[f"Ступінь {kind} (мін/макс/сер)"] = f"{degrees.min()} / {degrees.max()} / {degrees.mean():.2f}"
    if switch_mask.any():
        metrics["Radix комутатора (макс. ступінь)"] = int(degree[switch_mask].max())

    # Зв'язність і досяжність пар хостів
    labels, components_count = component_labels(indptr, indices, alive)
    host_per_component = np.bincount(labels[host_nodes], minlength=components_count)
    reachable_pairs = int((host_per_component * (host_per_component - 1)).sum())
    total_pairs = len(host_nodes) * (len(host_nodes) - 1)
    metrics["Компонент зв'язності"] = components_count
    metrics["Досяжні пари хостів"] = f"{100 * reachable_pairs / total_pairs:.1f}%" if total_pairs else "-"

    # Відстані рахуються по найбільшій компоненті
    component_sizes = np.bincount(labels[alive], minlength=components_count)
    largest_label = int(component_sizes.argmax())
    component_nodes = np.flatnonzero(labels == largest_label)
    hosts_in_component = host_nodes[labels[host_nodes] == largest_label]
    suffix = "" if components_count == 1 else " (найбільша компонента)"
    approx = " [оцінка]" if is_large else ""
    exact = not is_large

    if len(component_nodes) > 1:
        stats = distance_statistics(structure, alive, indptr, indices, component_nodes, hosts_in_component, exact)
        metrics[f"Діаметр{suffix}{approx}"] = f">= {stats['diameter']}" if is_large else stats["diameter"]
        metrics[f"Радіус{suffix}{approx}"] = f"<= {stats['radius']}" if is_large else stats["radius"]
        metrics[f"Середня відстань{suffix}{approx}"] = round(stats["average"], 3)
        if stats["host_diameter"] is not None:
            metrics[f"Діаметр між хостами{suffix}{approx}"] = (
                f">= {stats['host_diameter']}" if is_large else stats["host_diameter"])
            metrics[f"Сер. відстань між хостами{suffix}{approx}"] = round(stats["host_average"], 3)

    # Мережа лише з комутаторів: діаметр і реберна зв'язність
    switches_in_component = component_nodes[node_levels[component_nodes] > 0]
    if len(switches_in_component) > 1:
        switch_alive = np.zeros(node_count, dtype=bool)
        switch_alive[switches_in_component] = True
        switch_indptr, switch_indices = structure.build_csr(switch_alive)
        switch_labels, switch_components = component_labels(switch_indptr, switch_indices, switch_alive)
        if switch_components == 1:
            switch_stats = distance_statistics(structure, switch_alive, switch_indptr, switch_indices,
                                               switches_in_component, np.empty(0, dtype=np.int64), exact)
            metrics[f"Діаметр між комутаторами{suffix}{approx}"] = (
                f">= {switch_stats['diameter']}" if is_large else switch_stats["diameter"])
            if compute_edge_connectivity:
                if is_large:
                    metrics[f"Реберна зв'язність комутаторів{suffix}"] = "пропущено (велика мережа)"
                else:
                    keep_switch = switch_alive[structure.edge_u] & switch_alive[structure.edge_v]
                    switch_graph = nx.Graph()
                    switch_graph.add_edges_from(zip(structure.edge_u[keep_switch].tolist(),
                                                    structure.edge_v[keep_switch].tolist()))
                    metrics[f"Реберна зв'язність комутаторів{suffix}"] = nx.edge_connectivity(switch_graph)

    # Різноманітність маршрутів і бісекція
    path_counts = minimal_path_counts(indptr, indices, node_count, hosts_in_component,
                                      sample_pairs=30 if is_large else 100)
    if path_counts:
        metrics[f"Мінімальних маршрутів між хостами (мін/макс/сер, вибірка){suffix}"] = (
            f"{min(path_counts)} / {max(path_counts)} / {sum(path_counts) / len(path_counts):.1f}")
    bisection = bisection_flow(structure, alive, host_nodes)
    if bisection:
        flow, half = bisection
        metrics["Бісекція (лінків між половинами хостів)"] = f"{flow} з {half} ({100 * flow / half:.0f}% від повної)"
    elif len(host_nodes) > 1:
        metrics["Бісекція (лінків між половинами хостів)"] = "пропущено (велика мережа; встанови scipy: pip install scipy)"
    return metrics


def format_metrics(metrics: dict) -> str:
    return "\n".join(f"{name}: {value}" for name, value in metrics.items())


def measure_state(structure, alive):
    # Ключові метрики мережі з масками живих вузлів alive (для порівнянь і серій експериментів)
    node_count = structure.node_count
    indptr, indices = structure.build_csr(alive)
    labels, components_count = component_labels(indptr, indices, alive)
    host_nodes = np.flatnonzero(alive & (structure.node_levels == 0))
    hosts_per_component = np.bincount(labels[host_nodes], minlength=components_count)
    total_pairs = len(host_nodes) * (len(host_nodes) - 1)
    reachable = (hosts_per_component * (hosts_per_component - 1)).sum() / total_pairs if total_pairs else 0
    largest_label = int(np.bincount(labels[alive], minlength=components_count).argmax())
    component_nodes = np.flatnonzero(labels == largest_label)
    hosts_in_component = host_nodes[labels[host_nodes] == largest_label]

    is_large = int(alive.sum()) > EXACT_METRICS_MAX_NODES
    stats = (distance_statistics(structure, alive, indptr, indices, component_nodes, hosts_in_component, not is_large)
             if len(component_nodes) > 1 else None)
    bisection = bisection_flow(structure, alive, host_nodes)
    counts = minimal_path_counts(indptr, indices, node_count, hosts_in_component, 30 if is_large else 100)
    return {
        "ports": structure.children_count[structure.levels],
        "hosts": len(host_nodes),
        "switches": int((alive & (structure.node_levels > 0)).sum()),
        "links": int(structure.alive_edges(alive).sum()),
        "host_diameter": stats["host_diameter"] if stats else None,
        "host_average": stats["host_average"] if stats else None,
        "bisection": bisection[0] / bisection[1] if bisection else None,
        "min_paths": sum(counts) / len(counts) if counts else None,
        "reachable": reachable,
    }


def comparison_row(label, structure, alive):
    # Один рядок таблиці порівняння
    state = measure_state(structure, alive)
    diameter = f"{state['host_diameter']:>5}" if state["host_diameter"] is not None else f"{'-':>5}"
    average = f"{state['host_average']:>10.2f}" if state["host_average"] is not None else f"{'-':>10}"
    bisection_text = f"{100 * state['bisection']:>8.0f}%" if state["bisection"] is not None else f"{'-':>9}"
    paths_text = f"{state['min_paths']:>9.1f}" if state["min_paths"] is not None else f"{'-':>9}"
    return (f"{label:>5} {state['ports']:>4} {state['hosts']:>6} {state['switches']:>6} {state['links']:>6} "
            f"{diameter} {average} {bisection_text} {paths_text} {100 * state['reachable']:>7.1f}%")


def compare_configs(configs, title, failure_percent=0, seed=0, current=None):
    # Таблиця порівняння топологій із заданими конфігураціями.
    #   failure_percent > 0 - у кожній топології випадково вимикається ця частка комутаторів
    #   current = (граф, імена вимкнених вузлів) - додає рядок "*" з поточною мережею та її реальними відмовами
    header = (f"{'рівні':>5} {'k':>4} {'хости':>6} {'комут.':>6} {'лінки':>6} {'діам.':>5} {'сер.відст.':>10} "
              f"{'бісекція':>9} {'маршрути':>9} {'досяжні':>8}")
    lines = [title, header]
    for config in configs:
        try:
            graph = build_fat_tree(config)
        except ValueError as error:
            lines.append(f"{config.levels:>5} {config.ports_per_switch:>4}  пропущено: {error}")
            continue
        structure = graph.graph["structure"]
        alive = np.ones(structure.node_count, dtype=bool)
        switches = np.flatnonzero(structure.node_levels > 0)
        failed_count = int(round(failure_percent / 100 * len(switches)))
        if failed_count:
            alive[np.random.default_rng(seed + config.levels).choice(switches, failed_count, replace=False)] = False
        lines.append(comparison_row(str(config.levels), structure, alive))

    if current is not None:
        graph, disabled_nodes = current
        structure = graph.graph["structure"]
        config = graph.graph["config"]
        label = f"{config.levels}*"
        lines.append(comparison_row(label, structure, structure.alive_mask(disabled_nodes)))
        lines.append(f"* - твоя поточна мережа ({config.levels} рівні, k={config.ports_per_switch}), "
                     f"вимкнено вузлів: {len(disabled_nodes)}")
    lines.append("діам. і сер.відст. - між хостами (хопи; для великих мереж оцінка за вибіркою);")
    lines.append("маршрути - сер. кількість мінімальних маршрутів між хостами; досяжні - частка пар хостів зі зв'язком")
    return "\n".join(lines)


def compare_fat_tree_levels(ports_per_switch, levels_list=(2, 3, 4), failure_percent=0, seed=0, current=None):
    # Однакове k для всіх рядків: мережі мають різну кількість хостів (кожен рівень множить її на k/2)
    failures = f"у кожній топології випадково вимкнено {failure_percent}% комутаторів" if failure_percent else "без відмов"
    configs = [FatTreeConfig(levels=levels, ports_per_switch=ports_per_switch) for levels in levels_list]
    return compare_configs(configs, f"(однакове k={ports_per_switch}; {failures})", failure_percent, seed, current)


def ports_for_host_count(levels, target_hosts):
    # Парне k, при якому кількість хостів 2*(k/2)^levels найближча до цільової
    half = max(2, round((target_hosts / 2) ** (1 / levels)))
    candidates = [m for m in (half - 1, half, half + 1) if m >= 2]
    best = min(candidates, key=lambda m: (abs(2 * m ** levels - target_hosts), m))
    return 2 * best


def compare_by_host_count(target_hosts, levels_list=(2, 3, 4), failure_percent=0, seed=0, current=None):
    # Для кожної кількості рівнів підбирається своє k, щоб мережі були приблизно однакового розміру
    failures = f"у кожній топології випадково вимкнено {failure_percent}% комутаторів" if failure_percent else "без відмов"
    configs = [FatTreeConfig(levels=levels, ports_per_switch=ports_for_host_count(levels, target_hosts))
               for levels in levels_list]
    return compare_configs(configs, f"(цільова кількість хостів ~{target_hosts}, k підібрано для кожної кількості рівнів; "
                                    f"{failures})", failure_percent, seed, current)
