from collections import defaultdict


def compute_layout_positions(graph):
    # Хости внизу (рівень 0), кожен наступний рівень вище. Вузли на рівні розставлені рівномірно,
    # у порядку середньої позиції їхніх дітей - так "сусідні" вузли стоять поруч.
    nodes_by_level = defaultdict(list)
    for node, data in graph.nodes(data=True):
        nodes_by_level[data["level"]].append(node)

    hosts = sorted(nodes_by_level[0], key=lambda n: graph.nodes[n]["index"])
    total_width = len(hosts)
    positions = {host: (i + 0.5, 0.0) for i, host in enumerate(hosts)}

    for level in sorted(nodes_by_level):
        if level == 0:
            continue

        def mean_child_x(node):
            children = [n for n in graph.neighbors(node) if graph.nodes[n]["level"] == level - 1]
            return sum(positions[child][0] for child in children) / len(children)

        ordered = sorted(nodes_by_level[level], key=lambda n: (mean_child_x(n), graph.nodes[n]["index"]))
        for i, node in enumerate(ordered):
            positions[node] = ((i + 0.5) * total_width / len(ordered), float(level))
    return positions


def layout_subset(graph, full_positions, nodes):
    # Розкладка для частини топології: вузли кожного рівня рівномірно розставляються по ширині
    # в тому ж порядку зліва направо, що й у повній розкладці. Повертає (позиції, ширина).
    nodes_by_level = defaultdict(list)
    for node in nodes:
        nodes_by_level[graph.nodes[node]["level"]].append(node)
    width = max((len(level_nodes) for level_nodes in nodes_by_level.values()), default=1)

    positions = {}
    for level, level_nodes in nodes_by_level.items():
        ordered = sorted(level_nodes, key=lambda n: full_positions[n][0])
        for i, node in enumerate(ordered):
            positions[node] = ((i + 0.5) * width / len(ordered), float(level))
    return positions, width
