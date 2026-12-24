from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from constants import NODE_BLOCK
from layout import layout_subset

# Скільки блоків-груп у одному ряду
BLOCKS_PER_ROW = 12


@dataclass
class StructureView:
    # Результат побудови вигляду "Структура": невеликий граф з реальних вузлів і блоків (згорнутих груп)
    graph: object                 # граф для малювання (вузли = реальні вузли або блоки)
    positions: dict               # {ключ: (x, y)}
    width: float
    y_min: float
    y_max: float
    blocks: dict                  # {ключ блока: опис} для підказок і меню
    node_key: object              # функція: ім'я реального вузла -> ключ на малюнку
    is_real: bool                 # True - показано реальні вузли (нижні рівні), False - лише блоки
    breadcrumbs: list = field(default_factory=list)
    child_blocks_count: int = 0
    blocks_per_row: int = 1
    display_ids: object = None    # для кожного вузла мережі - що його показує (номер вузла або номер блока)
    block_id_by_key: dict = field(default_factory=dict)


def max_depth(config):
    # Найглибший вигляд - піддерево висотою 2 (хости, leaf і вузли над ними), його показуємо реальними вузлами
    return max(0, config.levels - 2)


def children_count(config, height):
    half = config.ports_per_switch // 2
    return config.ports_per_switch if height == config.levels else half


def sibling_count(config, depth):
    # Скільки є "сусідніх" груп на тому ж рівні глибини (для кнопок < >)
    if depth == 0:
        return 1
    return children_count(config, config.levels - depth + 1)


def prefix_for_node(structure, config, name):
    # Вигляд, у якому вузол показаний найдетальніше (реальним вузлом, а для верхніх рівнів - у блоці коренів)
    index = structure.index_of[name]
    level = int(structure.node_levels[index])
    depth = config.levels - max(level, 2)
    return tuple(int(structure.digits[index, config.levels - t]) for t in range(depth))


def build_structure_view(graph, full_positions, prefix, disabled_nodes):
    structure = graph.graph["structure"]
    config = graph.graph["config"]
    levels_count = config.levels
    node_count = structure.node_count
    depth = len(prefix)
    height = levels_count - depth
    node_levels, digits = structure.node_levels, structure.digits
    alive = structure.alive_mask(disabled_nodes)
    is_real = depth >= max_depth(config)

    # Які вузли належать поточному піддереву (рівні до height з потрібними старшими цифрами адреси)
    in_tree = node_levels <= height
    for t, digit in enumerate(prefix):
        in_tree &= digits[:, levels_count - t] == digit

    # Ідентифікатори блоків (після номерів реальних вузлів)
    UP, SIDE, ROOTS, GROUP0 = node_count, node_count + 1, node_count + 2, node_count + 3
    display = np.full(node_count, -1, dtype=np.int64)
    outside = ~in_tree
    display[outside & (node_levels > height)] = UP
    display[outside & (node_levels <= height)] = SIDE
    if is_real:
        display[in_tree] = np.flatnonzero(in_tree)
        groups_total = 0
    else:
        groups_total = children_count(config, height)
        display[in_tree & (node_levels == height)] = ROOTS
        below = in_tree & (node_levels < height)
        display[below] = GROUP0 + digits[below, height].astype(np.int64)

    # Підсумки по блоках: скільки вузлів, хостів, вимкнених
    block_mask = display >= node_count
    block_index = display[block_mask] - node_count
    block_total = np.bincount(block_index, minlength=3 + groups_total)
    block_hosts = np.bincount(block_index[node_levels[block_mask] == 0], minlength=3 + groups_total)
    block_dead = np.bincount(block_index[~alive[block_mask]], minlength=3 + groups_total)

    def block_description(block_id):
        slot = block_id - node_count
        total, hosts, dead = int(block_total[slot]), int(block_hosts[slot]), int(block_dead[slot])
        if block_id == UP:
            label, kind_level, level_text = "Вище", height + 1, f"рівні {height + 1}-{levels_count}"
        elif block_id == SIDE:
            label, kind_level, level_text = "Сусідні групи", 1, f"рівні 0-{height}"
        elif block_id == ROOTS:
            label, kind_level, level_text = f"Верх групи (рівень {height})", height, f"рівень {height}"
        else:
            label, kind_level, level_text = f"Група {block_id - GROUP0}", height - 1, f"рівні 0-{height - 1}"
        return {"label": label, "level": kind_level, "levels_text": level_text, "total": total, "hosts": hosts,
                "switches": total - hosts, "dead": dead, "block_id": block_id,
                "group": block_id - GROUP0 if block_id >= GROUP0 else None}

    present_blocks = [block_id for block_id in range(UP, GROUP0 + groups_total) if block_total[block_id - node_count] > 0]
    block_keys = {block_id: f"#{block_id - node_count}" for block_id in present_blocks}   # "#0" = UP, "#1" = SIDE ...
    blocks = {block_keys[block_id]: block_description(block_id) for block_id in present_blocks}

    # Агреговані лінки між відображуваними елементами (кількість живих і всіх лінків)
    display_u, display_v = display[structure.edge_u], display[structure.edge_v]
    different = display_u != display_v
    edge_alive = (alive[structure.edge_u] & alive[structure.edge_v])[different]
    low = np.minimum(display_u, display_v)[different]
    high = np.maximum(display_u, display_v)[different]
    modulus = node_count + 3 + groups_total + 1
    codes = low * modulus + high
    total_codes, total_counts = np.unique(codes, return_counts=True)
    alive_codes, alive_counts = np.unique(codes[edge_alive], return_counts=True)
    alive_by_code = dict(zip(alive_codes.tolist(), alive_counts.tolist()))

    def key_of(display_id):
        return structure.names[display_id] if display_id < node_count else block_keys[display_id]

    display_graph = nx.Graph()
    real_indices = np.flatnonzero(in_tree) if is_real else np.empty(0, dtype=np.int64)
    for index in real_indices:
        name = structure.names[index]
        display_graph.add_node(name, **graph.nodes[name])
    for block_id in present_blocks:
        info = blocks[block_keys[block_id]]
        display_graph.add_node(block_keys[block_id], kind=NODE_BLOCK, level=info["level"], index=block_id)

    for code, total in zip(total_codes.tolist(), total_counts.tolist()):
        first, second = divmod(code, modulus)
        key_a, key_b = key_of(first), key_of(second)
        level_a, level_b = display_graph.nodes[key_a]["level"], display_graph.nodes[key_b]["level"]
        display_graph.add_edge(key_a, key_b, level=min(level_a, level_b), weight=alive_by_code.get(code, 0),
                               total=total, aggregated=first >= node_count or second >= node_count)

    # Розташування
    if is_real:
        real_names = [structure.names[i] for i in real_indices]
        positions, width = layout_subset(graph, full_positions, real_names)
        width = max(width, 6.0)
        top_y = height + 1.4
        y_min, y_max = -0.6, top_y + 0.8
        if UP in block_keys:
            positions[block_keys[UP]] = (width * 0.3, top_y)
        if SIDE in block_keys:
            positions[block_keys[SIDE]] = (width * 0.75, top_y)
        per_row = 1
    else:
        per_row = min(groups_total, BLOCKS_PER_ROW)
        rows = -(-groups_total // per_row)
        width = max(per_row * 2.0, 8.0)
        row_gap = 1.2
        roots_y = (rows - 1) * row_gap + 1.5
        top_y = roots_y + 1.5
        y_min, y_max = -0.8, top_y + 0.9
        positions = {}
        for group in range(groups_total):
            key = block_keys.get(GROUP0 + group)
            if key:
                row, column = divmod(group, per_row)
                positions[key] = ((column + 0.5) * width / per_row, (rows - 1 - row) * row_gap)
        if ROOTS in block_keys:
            positions[block_keys[ROOTS]] = (width * 0.5, roots_y)
        if UP in block_keys:
            positions[block_keys[UP]] = (width * 0.3, top_y)
        if SIDE in block_keys:
            positions[block_keys[SIDE]] = (width * 0.75, top_y)

    def node_key(name):
        return key_of(int(display[structure.index_of[name]]))

    breadcrumbs = ["Мережа"] + [f"група {digit}" for digit in prefix]
    return StructureView(display_graph, positions, width, y_min, y_max, blocks, node_key, is_real, breadcrumbs,
                         groups_total, per_row, display, {key: block_id for block_id, key in block_keys.items()})
