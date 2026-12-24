import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from constants import NODE_AGGREGATION, NODE_BLOCK, NODE_HOST, NODE_LEAF, NODE_SPINE, ROUTE_COLORS
from topology import level_kind

NODE_COLORS = {
    NODE_HOST: "#9ecae1", NODE_LEAF: "#74c476", NODE_AGGREGATION: "#fdd835", NODE_SPINE: "#fd8d3c",
}
BLOCK_COLOR = "#cfd8f0"        # блок-група
BLOCK_OUTSIDE_COLOR = "#e4e4e4"  # "Сусідні групи"

# Колір лінків за рівнем нижнього кінця (0 - хост-leaf). Чим вище рівень, тим лінк темніший і товстіший
LINK_LEVEL_COLORS = {0: "#b0b0b0", 1: "#7fa6d6", 2: "#6a51a3", 3: "#3f007d"}

# Горизонтальні зсуви (у "кроках"), щоб альтернативні маршрути не лягали один на один
ROUTE_OFFSET_FACTORS = [0, 1, -1, 2]

# Скільки маршрутів великої групи (one-to-all, all-to-all) малювати максимум (решта - рівномірна вибірка)
MAX_DRAWN_GROUP_PATHS = 1500

# Якщо на малюнку більше вузлів - вмикається спрощений (швидший) рендер: без згладжування ліній і без обводки вузлів
LARGE_SCENE_NODES = 3000

# Скільки підписів на агрегованих лінках показувати максимум
MAX_EDGE_LABELS = 80


@dataclass
class TopologyView:
    # Усе, що потрібно знати малювальнику про поточний стан (без залежності від tkinter)
    graph: object              # граф, який малюємо (уся топологія, її частина або вигляд "Структура")
    config: object
    positions: dict            # {вузол або блок: (x, y)} - лише для того, що малюємо
    width: float               # ширина розкладки (для меж малюнка)
    node_names: list           # вузли у тому ж порядку, що й рядки position_array
    position_array: np.ndarray
    disabled_nodes: set
    show_hosts: bool
    route_groups: list         # групи маршрутів (див. FatTreeSimulatorApp.add_route_group)
    route_view_index: object   # None = показати всі маршрути, число = лише цей
    pending_selection: object  # None або {"source": ..., "targets": [...]}
    focus_node: object = None  # вузол, до якого перейшли через "Знайти вузол"
    y_min: float = -0.6
    y_max: object = None       # None = levels + 0.6
    blocks: dict = field(default_factory=dict)   # {ключ блока: опис} (вигляд "Структура")
    map_node: object = None    # функція: ім'я реального вузла -> ключ на малюнку (None = той самий вузол)
    blocks_per_row: int = 1


def is_node_visible(view, node):
    return view.show_hosts or view.graph.nodes[node]["kind"] != NODE_HOST


def displayed_key(view, node):
    return view.map_node(node) if view.map_node else node


def mapped_path(view, path):
    # Маршрут у термінах того, що намальовано: сусідні вузли одного блока зливаються в один
    if view.map_node is None:
        return path
    keys = []
    for node in path:
        key = view.map_node(node)
        if not keys or keys[-1] != key:
            keys.append(key)
    return keys


def visible_runs(path, positions):
    # Шматки маршруту, у яких усі вузли є на малюнку (маршрут може виходити за межі показаної частини)
    runs, current = [], []
    for node in path:
        if node in positions:
            current.append(node)
        else:
            if len(current) >= 2:
                runs.append(current)
            current = []
    if len(current) >= 2:
        runs.append(current)
    return runs


def compact_number(value):
    if value >= 10000:
        return f"{value / 1000:.0f}k"
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    return str(value)


class TopologyDrawer:
    # Малювання у два шари:
    #   статичний  - лінки і вузли/блоки (важкий; малюється рідко і запам'ятовується як картинка)
    #   динамічний - маршрути, кільця вибору, підписи, легенда (легкий; малюється поверх картинки без
    #                перемальовування статичного шару - blitting)
    def __init__(self, figure, axes):
        self.figure = figure
        self.axes = axes
        self.dynamic_artists = []
        self.node_sizes = {}
        self.switch_diameter = 10.0
        self.block_diameter = 40.0
        self.is_large_scene = False
        self.offset_step = 0.15

    def draw_static(self, view):
        # Малює лінки і вузли, повертає індекси вузлів (у view.node_names), які можна клікати
        ax = self.axes
        ax.clear()
        ax.axis("off")
        self.dynamic_artists = []
        ax.set_xlim(-0.03 * view.width, 1.03 * view.width)
        ax.set_ylim(view.y_min, view.y_max if view.y_max is not None else view.config.levels + 0.6)

        self.node_sizes, self.switch_diameter, self.block_diameter = self.compute_node_sizes(view)
        self.is_large_scene = view.graph.number_of_nodes() > LARGE_SCENE_NODES
        real_levels = Counter(data["level"] for _, data in view.graph.nodes(data=True)
                              if data["kind"] != NODE_BLOCK and data["level"] > 0)
        widest = max(max(real_levels.values(), default=1), view.blocks_per_row)
        self.offset_step = 0.15 * view.width / widest
        self.draw_links(view)
        self.draw_nodes(view)
        return np.array([i for i, node in enumerate(view.node_names) if is_node_visible(view, node)], dtype=int)

    def draw_dynamic(self, view):
        # Прибирає старий динамічний шар і малює новий (маршрути, кільця, підписи, легенда)
        for artist in self.dynamic_artists:
            try:
                artist.remove()
            except (NotImplementedError, ValueError, AttributeError):
                pass
        before = set(self.axes.get_children())

        self.draw_labels(view)
        route_handles = self.draw_routes(view, self.offset_step)
        self.draw_rings(view)
        self.draw_legend(view, route_handles)

        new_artists = [a for a in self.axes.get_children() if a not in before]
        self.dynamic_artists = sorted(new_artists, key=lambda a: a.get_zorder())

    def blit_dynamic(self, canvas, background):
        # Відновлює запам'ятовану картинку статичного шару і малює поверх неї динамічний
        canvas.restore_region(background)
        for artist in self.dynamic_artists:
            self.axes.draw_artist(artist)
        canvas.blit(self.figure.bbox)

    def compute_node_sizes(self, view):
        # Розміри (у пунктах) залежать від того, скільки елементів треба вмістити на рівні
        points_per_pixel = 72 / self.figure.dpi
        width_pt = self.figure.bbox.width * 0.92 * points_per_pixel
        height_pt = self.figure.bbox.height * 0.9 * points_per_pixel
        real_levels = Counter(data["level"] for _, data in view.graph.nodes(data=True) if data["kind"] != NODE_BLOCK)
        hosts_count = max(1, real_levels.pop(0, 0))
        widest_level = max(real_levels.values(), default=1)
        switch_pitch = min(width_pt / widest_level, height_pt / (view.config.levels + 1))
        switch_diameter = max(5.0, min(22.0, 0.7 * switch_pitch))
        host_diameter = max(2.5, min(10.0, 0.6 * width_pt / hosts_count))
        block_diameter = max(16.0, min(80.0, 0.75 * width_pt / max(view.blocks_per_row, 3), 0.22 * height_pt))
        node_sizes = {
            NODE_LEAF: switch_diameter ** 2, NODE_AGGREGATION: switch_diameter ** 2,
            NODE_SPINE: switch_diameter ** 2, NODE_HOST: host_diameter ** 2, NODE_BLOCK: block_diameter ** 2,
        }
        return node_sizes, switch_diameter, block_diameter

    def draw_links(self, view):
        # Лінки малюються тільки між живими вузлами, окремо для кожного рівня.
        # Агреговані лінки (між блоками) тим товщі, чим більше лінків вони замінюють.
        weights = [d["weight"] for _, _, d in view.graph.edges(data=True) if d.get("aggregated")]
        max_weight = max(weights, default=1)
        by_level, dead_segments = {}, []
        for a, b, data in view.graph.edges(data=True):
            if a in view.disabled_nodes or b in view.disabled_nodes:
                continue
            if not (is_node_visible(view, a) and is_node_visible(view, b)):
                continue
            segment = (view.positions[a], view.positions[b])
            if data.get("aggregated"):
                if data["weight"] == 0:
                    dead_segments.append(segment)
                    continue
                width = 1.0 + 2.0 * math.log1p(data["weight"]) / math.log1p(max_weight)
            else:
                width = None
            segments, widths = by_level.setdefault(data["level"], ([], []))
            segments.append(segment)
            widths.append(width)

        total_segments = sum(len(segments) for segments, _ in by_level.values())
        thinning = min(1.0, (600 / max(total_segments, 1)) ** 0.5)   # багато лінків - робимо їх тоншими
        for level, (segments, widths) in by_level.items():
            base_width = max(0.3, (1.0 + 0.9 * level) * thinning)
            self.axes.add_collection(LineCollection(
                np.asarray(segments, dtype=float), colors=LINK_LEVEL_COLORS.get(level, "#3f007d"),
                linewidths=[base_width if w is None else w for w in widths],
                antialiaseds=not self.is_large_scene, zorder=1))
        if dead_segments:   # усі лінки між блоками вимкнені
            self.axes.add_collection(LineCollection(
                np.asarray(dead_segments, dtype=float), colors="red", linewidths=1.5, linestyles="dashed", zorder=1))

    def block_color(self, view, key):
        info = view.blocks[key]
        if info["group"] is not None:
            return BLOCK_COLOR
        if info["label"] == "Сусідні групи":
            return BLOCK_OUTSIDE_COLOR
        return NODE_COLORS[level_kind(info["level"], view.config.levels)]

    def draw_nodes(self, view):
        # Живі вузли - кольорові кружки, вимкнені - червоні хрестики, блоки - великі квадрати
        nodes_by_kind = {}
        for node in view.positions:
            if is_node_visible(view, node):
                nodes_by_kind.setdefault(view.graph.nodes[node]["kind"], []).append(node)

        blocks = nodes_by_kind.pop(NODE_BLOCK, [])
        if blocks:
            xy = np.array([view.positions[key] for key in blocks])
            has_dead = [view.blocks[key]["dead"] > 0 for key in blocks]
            self.axes.scatter(xy[:, 0], xy[:, 1], marker="s", s=self.block_diameter ** 2,
                              c=[self.block_color(view, key) for key in blocks],
                              edgecolors=["red" if dead else "#555555" for dead in has_dead],
                              linewidths=[2.5 if dead else 0.8 for dead in has_dead], zorder=2)

        for kind, kind_nodes in nodes_by_kind.items():
            alive = [n for n in kind_nodes if n not in view.disabled_nodes]
            dead = [n for n in kind_nodes if n in view.disabled_nodes]
            if alive:
                xy = np.array([view.positions[n] for n in alive])
                self.axes.scatter(xy[:, 0], xy[:, 1], s=self.node_sizes[kind], c=NODE_COLORS[kind], zorder=2,
                                  edgecolors="none" if self.is_large_scene else "#555555",
                                  linewidths=0 if self.is_large_scene else 0.5)
            if dead:
                xy = np.array([view.positions[n] for n in dead])
                self.axes.scatter(xy[:, 0], xy[:, 1], marker="X", s=self.node_sizes[kind] * 1.3, c="red", zorder=5)

    def draw_labels(self, view):
        # Підписи комутаторів, блоків і кількості лінків на агрегованих лінках
        ax = self.axes
        if self.switch_diameter >= 14:
            font_size = self.switch_diameter * 0.25
            for node, (x, y) in view.positions.items():
                if view.graph.nodes[node]["kind"] not in (NODE_HOST, NODE_BLOCK):
                    ax.text(x, y, node, fontsize=font_size, ha="center", va="center", zorder=6)

        block_font = max(4.5, min(9.0, self.block_diameter * 0.2))
        for key, info in view.blocks.items():
            if key not in view.positions:
                continue
            x, y = view.positions[key]
            if info["group"] is not None:
                title = f"Г{info['group']}"
            else:
                title = {"Сусідні групи": "Сусіди", "Вище": "Вище"}.get(info["label"], "Верх")
            lines = [title]
            if self.block_diameter >= 30:
                lines.append(compact_number(info["total"]))
            if info["dead"]:
                lines.append(f"✗{info['dead']}")
            ax.text(x, y, "\n".join(lines), fontsize=block_font, ha="center", va="center", zorder=6,
                    color="#b00000" if info["dead"] else "black")

        aggregated = [(a, b, d) for a, b, d in view.graph.edges(data=True) if d.get("aggregated")]
        if 0 < len(aggregated) <= MAX_EDGE_LABELS:
            for a, b, data in aggregated:
                (xa, ya), (xb, yb) = view.positions[a], view.positions[b]
                text = str(data["weight"]) if data["weight"] == data["total"] else f"{data['weight']}/{data['total']}"
                if ya == yb:
                    label_x, label_y = (xa + xb) / 2, ya
                else:   # підпис ближче до нижнього кінця, щоб підписи віяла лінків не накладались
                    (low_x, low_y), (high_x, high_y) = sorted([(xa, ya), (xb, yb)], key=lambda p: p[1])
                    label_x, label_y = low_x + 0.3 * (high_x - low_x), low_y + 0.3 * (high_y - low_y)
                ax.text(label_x, label_y, text, fontsize=7, ha="center", va="center", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75))

    def draw_routes(self, view, offset_step):
        # Малює маршрути (лише ті шматки, що потрапили на малюнок), повертає елементи для легенди
        route_handles = []
        for group in view.route_groups:
            if len(group["pairs"]) == 1:
                self.draw_single_pair_group(view, group, offset_step, route_handles)
            else:
                self.draw_many_pairs_group(view, group, route_handles)

            # Початок маршруту - квадрат, кінець - ромб
            if len(group["pairs"]) <= 40:
                for nodes, marker in (({s for s, _ in group["pairs"]}, "s"), ({t for _, t in group["pairs"]}, "D")):
                    shown = {displayed_key(view, n) for n in nodes}
                    points = [view.positions[key] for key in shown if key in view.positions]
                    if points:
                        xy = np.array(points)
                        self.axes.scatter(xy[:, 0], xy[:, 1], marker=marker, s=60, c=group["color"],
                                          edgecolors="black", zorder=7)
        return route_handles

    def draw_single_pair_group(self, view, group, offset_step, route_handles):
        paths = group["paths"][group["pairs"][0]]
        for index, path in enumerate(paths):
            is_selected = view.route_view_index is None or index == view.route_view_index
            color = ROUTE_COLORS[(group["color_index"] + index) % len(ROUTE_COLORS)]
            # Зсув потрібен лише коли показано кілька маршрутів одразу
            shift_x = ROUTE_OFFSET_FACTORS[index % len(ROUTE_OFFSET_FACTORS)] * offset_step if view.route_view_index is None else 0.0
            # Вибраний маршрут товстий, решта бліді тонкі (для контексту)
            width, alpha = (4.5, 0.9) if is_selected else (1.5, 0.3)
            shown = mapped_path(view, path)
            for run in visible_runs(shown, view.positions):
                xy = np.array([view.positions[n] for n in run]) + np.array([shift_x, 0.0])
                self.axes.plot(xy[:, 0], xy[:, 1], color=color, linewidth=width, alpha=alpha,
                               zorder=3 if is_selected else 2.5)
                if is_selected:
                    self.draw_direction_arrows(xy, color)
            if is_selected:
                hidden_note = "" if all(n in view.positions for n in shown) else ", частина поза екраном"
                inside_note = ", все в одному блоці" if len(shown) == 1 and len(path) > 1 else ""
                route_handles.append(Line2D([], [], color=color, linewidth=3,
                                            label=f"маршрут {index + 1}: {len(path) - 1} хопів{hidden_note}{inside_note}"))

    def draw_many_pairs_group(self, view, group, route_handles):
        # Маршрути великої групи малюються однією колекцією ліній. Якщо їх дуже багато,
        # малюється рівномірна вибірка (інакше малюнок і так перетворюється на суцільну пляму)
        polylines = []
        for paths in group["paths"].values():
            for path in paths[:1]:
                for run in visible_runs(mapped_path(view, path), view.positions):
                    polylines.append(np.array([view.positions[n] for n in run]))
        total = len(polylines)
        if total > MAX_DRAWN_GROUP_PATHS:
            polylines = polylines[::-(-total // MAX_DRAWN_GROUP_PATHS)]
        if polylines:
            self.axes.add_collection(LineCollection(polylines, colors=group["color"], linewidths=2.2, alpha=0.6,
                                                    antialiaseds=not self.is_large_scene, zorder=3))
        label = group["name"] if len(polylines) == total else f"{group['name']} (показано {len(polylines)} з {total})"
        route_handles.append(Line2D([], [], color=group["color"], linewidth=2, label=label))

    def draw_direction_arrows(self, path_xy, color):
        # Стрілка посередині кожного хопу показує напрям руху
        for start, end in zip(path_xy[:-1], path_xy[1:]):
            middle, direction = (start + end) / 2, (end - start)
            if np.hypot(*direction) > 0:
                shift = direction * 0.08
                self.axes.annotate("", xy=middle + shift, xytext=middle - shift, zorder=4,
                                   arrowprops=dict(arrowstyle="-|>", color=color, lw=1, mutation_scale=12))

    def draw_rings(self, view):
        # Кільця: чорне - джерело, рожеві - обрані цілі, зелене - вузол з "Знайти вузол"
        ring_size = (max(self.switch_diameter, 10.0) * 1.4) ** 2
        rings = []
        if view.pending_selection:
            rings.append((view.pending_selection["source"], "black"))
            rings.extend((target, "magenta") for target in view.pending_selection["targets"])
        if view.focus_node:
            rings.append((view.focus_node, "#00a000"))
        for node, color in rings:
            key = displayed_key(view, node)
            if key in view.positions:
                size = (self.block_diameter * 1.25) ** 2 if key in view.blocks else ring_size
                self.axes.scatter(*view.positions[key], s=size, facecolors="none", edgecolors=color,
                                  linewidths=2.5, zorder=8)

    def draw_legend(self, view, route_handles):
        kinds_present = {data["kind"] for _, data in view.graph.nodes(data=True)}
        legend_handles = [
            Line2D([], [], marker="o", linestyle="", color=NODE_COLORS[kind], markeredgecolor="#555555",
                   markersize=5, label=kind)
            for kind in (NODE_HOST, NODE_LEAF, NODE_AGGREGATION, NODE_SPINE) if kind in kinds_present
        ]
        if NODE_BLOCK in kinds_present:
            legend_handles.append(Line2D([], [], marker="s", linestyle="", color=BLOCK_COLOR,
                                         markeredgecolor="#555555", markersize=6, label="група вузлів (блок)"))
        legend_handles.append(Line2D([], [], marker="X", linestyle="", color="red", markersize=5, label="вимкнено"))
        self.axes.legend(handles=legend_handles + route_handles, loc="upper right", fontsize=7,
                         handlelength=1.6, labelspacing=0.3, borderpad=0.4)
