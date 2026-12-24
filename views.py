# Режими вигляду
VIEW_ALL = "all"              # малювати всю топологію реальними вузлами
VIEW_STRUCTURE = "structure"  # ієрархія: великі групи згорнуті в блоки, у блок можна зайти
VIEW_ROUTES = "routes"        # малювати лише вузли, через які проходять маршрути

VIEW_MODE_LABELS = {VIEW_ALL: "Усе", VIEW_STRUCTURE: "Структура", VIEW_ROUTES: "Лише маршрути"}

# Скільки вузлів ще можна малювати цілком (більше - за замовчуванням вигляд "Структура")
FULL_DRAW_MAX_NODES = 1500
# У режимі "Лише маршрути" для великих груп (one-to-all тощо) показуємо лише перші пари
MAX_ROUTE_FOCUS_PAIRS = 60


def select_route_nodes(route_groups, max_pairs=MAX_ROUTE_FOCUS_PAIRS):
    # Усі вузли, через які проходять маршрути (для великих груп - лише перші max_pairs пар)
    nodes = set()
    for group in route_groups:
        for pair in group["pairs"][:max_pairs]:
            nodes.update(pair)
            for path in group["paths"].get(pair, []):
                nodes.update(path)
    return nodes
