import csv

import numpy as np

from metrics import measure_state, ports_for_host_count
from topology import FatTreeConfig, build_fat_tree, link_type_label

# Повний all-to-all (кожен з кожним) рахується лише для мереж не більше цього розміру (N*(N-1) пар)
FULL_ALL_TO_ALL_MAX_HOSTS = 512

# Де вимикати комутатори в серії відмов
SCOPE_LABELS = {
    "all": "усі комутатори", "leaf": "лише leaf (рівень 1)",
    "aggregation": "лише aggregation (проміжні рівні)", "spine": "лише spine (верхній рівень)",
}


def latency_ns(hops, switch_ns, link_ns):
    # Затримка в один бік: hops лінків і (hops - 1) комутаторів на шляху
    return (hops - 1) * switch_ns + hops * link_ns


class LinkTable:
    # Усі живі лінки у двох напрямках (повний дуплекс: кожен напрямок має власну пропускну здатність)
    def __init__(self, structure, alive):
        keep = structure.alive_edges(alive)
        edge_u = structure.edge_u[keep].astype(np.int64)
        edge_v = structure.edge_v[keep].astype(np.int64)
        codes = np.concatenate([edge_u * structure.node_count + edge_v, edge_v * structure.node_count + edge_u])
        levels = np.concatenate([structure.edge_levels[keep], structure.edge_levels[keep]])
        order = np.argsort(codes)
        self.node_count = structure.node_count
        self.codes = codes[order]
        self.levels = levels[order]

    def loads(self, matrices):
        # Скільки маршрутів проходить через кожен напрямок лінка
        loads = np.zeros(len(self.codes), dtype=np.int64)
        if matrices:
            hop_codes = np.concatenate([(m[:, :-1].astype(np.int64) * self.node_count + m[:, 1:]).ravel()
                                        for m in matrices])
            used_codes, used_counts = np.unique(hop_codes, return_counts=True)
            loads[np.searchsorted(self.codes, used_codes)] = used_counts
        return loads


def ideal_theta(structure, sources, targets):
    # Верхня межа θ при ідеальному розподілі кожного потоку по всіх найкоротших шляхах (для мережі без відмов).
    # Для кожного піддерева рівня i (m^i хостів і m^i лінків угору в кожному напрямку) рахується, скільки потоків
    # виходить з нього і входить у нього: найбільше відношення і задає межу. Для будь-якої перестановки це 100%.
    levels = structure.levels
    half = structure.children_count[1]
    digits = structure.digits
    worst = 0.0
    for level in range(levels):
        def group_ids(hosts):
            group = np.zeros(len(hosts), dtype=np.int64)
            for j in range(levels, level, -1):
                group = group * structure.children_count[j] + digits[hosts, j]
            return group
        source_group, target_group = group_ids(sources), group_ids(targets)
        crossing = source_group != target_group
        if not crossing.any():
            continue
        outgoing = np.bincount(source_group[crossing]).max()
        incoming = np.bincount(target_group[crossing]).max()
        worst = max(worst, max(outgoing, incoming) / half ** level)
    flows_per_host = int(np.bincount(sources).max())
    return 1.0 if worst == 0 else min(1.0, flows_per_host / worst)


def evaluate_flows(structure, table, alive, sources, targets, seed, switch_ns, link_ns):
    # Прокладає маршрути (випадковий найкоротший на кожну пару) і рахує навантаження на лінки.
    # Пропускна здатність θ: кожен хост віддає потоки з швидкістю 1, лінк у кожному напрямку має ємність 1.
    # Усі потоки хоста мають однакову швидкість r, тоді r * (макс. навантаження) <= 1, а θ = r * (потоків на хост).
    groups, _ = structure.ecmp_path_groups(sources, targets, alive, seed)
    delivered = sum(len(positions) for positions, _ in groups)
    result = {"flows": len(sources), "delivered": delivered}
    if delivered == 0:
        return result
    matrices = [matrix for _, matrix in groups]
    loads = table.loads(matrices)
    hops = np.concatenate([np.full(len(matrix), matrix.shape[1] - 1) for matrix in matrices])
    delivered_sources = np.concatenate([sources[positions] for positions, _ in groups])
    flows_per_host = int(np.bincount(delivered_sources).max())
    max_load = int(loads.max())
    result.update({
        "avg_hops": float(hops.mean()), "max_load": max_load, "mean_load": float(loads.mean()),
        "used_links": float((loads > 0).mean()), "theta": min(1.0, flows_per_host / max_load),
        "theta_ideal": ideal_theta(structure, sources, targets) if alive.all() else None,
        "latency": latency_ns(float(hops.mean()), switch_ns, link_ns),
        "per_level": {int(level): (int(loads[table.levels == level].max()), float(loads[table.levels == level].mean()))
                      for level in np.unique(table.levels)},
    })
    return result


def traffic_patterns(host_nodes, random_runs, seed):
    # Шаблони трафіку між живими хостами: (назва, [(джерела, цілі), ...]); кілька варіантів усереднюються
    hosts = np.asarray(host_nodes)
    count = len(hosts)
    index = np.arange(count)
    rng = np.random.default_rng(seed)

    def without_self(sources, targets):
        keep = sources != targets
        return sources[keep], targets[keep]

    patterns = [
        ("Сусід (i -> i+1)", [without_self(hosts, hosts[(index + 1) % count])]),
        ("Дзеркало (i -> N-1-i)", [without_self(hosts, hosts[::-1])]),
        ("Зсув на пів мережі", [without_self(hosts, hosts[(index + count // 2) % count])]),
        (f"Випадкова перестановка (x{random_runs})",
         [without_self(hosts, hosts[rng.permutation(count)]) for _ in range(random_runs)]),
        ("Incast (усі -> H_0)", [(hosts[1:], np.full(count - 1, hosts[0]))]),
        ("Broadcast (H_0 -> усі)", [(np.full(count - 1, hosts[0]), hosts[1:])]),
    ]
    if count <= FULL_ALL_TO_ALL_MAX_HOSTS:
        grid_s, grid_t = np.meshgrid(hosts, hosts, indexing="ij")
        patterns.append(("Повний all-to-all", [without_self(grid_s.ravel(), grid_t.ravel())]))
    return patterns


def traffic_benchmark(graph, disabled_nodes, switch_ns=300, link_ns=50, random_runs=5, seed=0):
    # Вимірює навантаження на лінки, пропускну здатність і затримку для набору шаблонів трафіку
    structure = graph.graph["structure"]
    levels = graph.graph["config"].levels
    alive = structure.alive_mask(disabled_nodes)
    host_nodes = np.flatnonzero(alive & (structure.node_levels == 0))
    if len(host_nodes) < 4:
        return "Замало живих хостів для тесту.", []
    table = LinkTable(structure, alive)

    header = (f"{'шаблон трафіку':<32}{'потоків':>9}{'доставл.':>9}{'сер.хопів':>10}{'макс.навант.':>13}"
              f"{'сер.навант.':>12}{'θ(ECMP)':>9}{'θ(ідеал)':>9}{'затримка,нс':>12}")
    lines = [f"(живих хостів {len(host_nodes)}, вимкнено вузлів {len(disabled_nodes)}; затримка: комутатор "
             f"{switch_ns} нс, лінк {link_ns} нс)", header]
    details, rows = [], []
    for name, variants in traffic_patterns(host_nodes, random_runs, seed):
        results = [evaluate_flows(structure, table, alive, sources, targets, seed + i, switch_ns, link_ns)
                   for i, (sources, targets) in enumerate(variants)]
        flows = np.mean([r["flows"] for r in results])
        delivered = np.mean([r["delivered"] for r in results])
        ok = [r for r in results if "theta" in r]
        if not ok:
            lines.append(f"{name:<32}{flows:>9}{0:>8.0f}%   жоден потік не доставлено")
            continue
        average = {key: float(np.mean([r[key] for r in ok]))
                   for key in ("avg_hops", "max_load", "mean_load", "theta", "latency", "used_links")}
        ideal_values = [r["theta_ideal"] for r in ok if r["theta_ideal"] is not None]
        average["theta_ideal"] = float(np.mean(ideal_values)) if ideal_values else None
        ideal_text = f"{100 * average['theta_ideal']:>8.0f}%" if ideal_values else f"{'-':>9}"
        lines.append(f"{name:<32}{flows:>9}{100 * delivered / flows:>8.0f}%{average['avg_hops']:>10.2f}"
                     f"{average['max_load']:>13.1f}{average['mean_load']:>12.2f}{100 * average['theta']:>8.0f}%"
                     f"{ideal_text}{average['latency']:>12.0f}")
        per_level = {level: (np.mean([r["per_level"][level][0] for r in ok]), np.mean([r["per_level"][level][1] for r in ok]))
                     for level in ok[0]["per_level"]}
        details.append(f"  {name}: " + "; ".join(
            f"{link_type_label(f'L{level}-L{level + 1}', levels).split(' ')[0]} макс {high:.0f} / сер {mean:.2f}"
            for level, (high, mean) in sorted(per_level.items())))
        rows.append({"pattern": name, "flows": flows, "delivered_percent": 100 * delivered / flows, **average})

    lines.append("")
    lines.append("Навантаження за рівнями лінків (макс / сер, потоків через один напрямок лінка):")
    lines.extend(details)
    lines.append("")
    lines.append("θ - частка лінійної швидкості, яку може віддавати кожен хост, поки найзавантаженіший лінк "
                 "не насититься.")
    lines.append("θ(ECMP): кожен потік іде одним випадково обраним найкоротшим шляхом (як при хешуванні потоків).")
    lines.append("θ(ідеал): верхня межа, якщо кожен потік розподілено по всіх найкоротших шляхах; "
                 "рахується лише для мережі без вимкнених вузлів.")
    return "\n".join(lines), rows


def failure_scope_nodes(structure, scope):
    levels = structure.node_levels
    if scope == "leaf":
        mask = levels == 1
    elif scope == "aggregation":
        mask = (levels > 1) & (levels < structure.levels)
    elif scope == "spine":
        mask = levels == structure.levels
    else:
        mask = levels > 0
    return np.flatnonzero(mask)


def mean_std(values):
    values = [v for v in values if v is not None]
    return (float(np.mean(values)), float(np.std(values))) if values else (None, None)


def format_cell(pair, scale=1.0, digits=1):
    mean, std = pair
    return f"{'-':>13}" if mean is None else f"{mean * scale:>7.{digits}f}±{std * scale:<5.{digits}f}"


def failure_sweep(config, percents, trials, scope, seed=0, switch_ns=300, link_ns=50):
    # Серія експериментів із випадковими відмовами: для кожного відсотка кілька повторів
    graph = build_fat_tree(config)
    structure = graph.graph["structure"]
    candidates = failure_scope_nodes(structure, scope)
    if len(candidates) == 0:
        return f"Рівні {config.levels}: у вибраній області немає комутаторів.", []
    host_count = int((structure.node_levels == 0).sum())
    rows = []
    for percent_index, percent in enumerate(percents):
        for trial in range(trials):
            rng = np.random.default_rng(seed + 1000 * percent_index + trial)
            alive = np.ones(structure.node_count, dtype=bool)
            failed = int(round(percent / 100 * len(candidates)))
            if failed:
                alive[rng.choice(candidates, failed, replace=False)] = False
            state = measure_state(structure, alive)
            hosts = np.flatnonzero(alive & (structure.node_levels == 0))
            traffic = {}
            if len(hosts) >= 4:
                targets = hosts[rng.permutation(len(hosts))]
                keep = hosts != targets
                traffic = evaluate_flows(structure, LinkTable(structure, alive), alive, hosts[keep], targets[keep],
                                         seed + trial, switch_ns, link_ns)
            rows.append({
                "levels": config.levels, "ports": config.ports_per_switch, "hosts": host_count, "scope": scope,
                "failure_percent": percent, "trial": trial, "reachable": state["reachable"],
                "bisection": state["bisection"], "avg_distance": state["host_average"],
                "min_paths": state["min_paths"], "theta_random": traffic.get("theta"),
                "delivered_random": traffic["delivered"] / traffic["flows"] if traffic.get("flows") else None,
            })

    header = (f"{'відмов,%':>8}{'досяжні,%':>14}{'бісекція,%':>14}{'сер.відст.':>14}{'мін.маршрути':>14}"
              f"{'θ (випадк.)':>14}")
    lines = [f"Fat-Tree: {config.levels} рівні, k={config.ports_per_switch}, хостів {host_count} | відмови: "
             f"{SCOPE_LABELS[scope]} ({len(candidates)} комутаторів) | повторів: {trials}  (середнє±відхилення)", header]
    for percent in percents:
        group = [row for row in rows if row["failure_percent"] == percent]
        lines.append(f"{percent:>8}" + format_cell(mean_std([r["reachable"] for r in group]), 100)
                     + format_cell(mean_std([r["bisection"] for r in group]), 100)
                     + format_cell(mean_std([r["avg_distance"] for r in group]), 1, 2)
                     + format_cell(mean_std([r["min_paths"] for r in group]), 1, 1)
                     + format_cell(mean_std([r["theta_random"] for r in group]), 100))
    return "\n".join(lines), rows


def sweep_configs(mode, current_config, current_hosts):
    # Які топології брати для серії: поточна, або 2/3/4 рівні (однакове k або однакова кількість хостів)
    if mode == "current":
        return [current_config]
    if mode == "same_hosts":
        return [FatTreeConfig(levels, ports_for_host_count(levels, current_hosts)) for levels in (2, 3, 4)]
    return [FatTreeConfig(levels, current_config.ports_per_switch) for levels in (2, 3, 4)]


def run_failure_sweeps(configs, percents, trials, scope, switch_ns, link_ns):
    texts, all_rows = [], []
    for config in configs:
        try:
            text, rows = failure_sweep(config, percents, trials, scope, switch_ns=switch_ns, link_ns=link_ns)
        except ValueError as error:
            text, rows = f"Fat-Tree {config.levels} рівні, k={config.ports_per_switch}: пропущено ({error})", []
        texts.append(text)
        all_rows.extend(rows)
    return "\n\n".join(texts), all_rows


def write_csv(path, rows):
    # Зберігає результати (по одному рядку на кожне повторення) для обробки в Excel/Python
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
