import numpy as np


class FatTreeStructure:
    # Числове представлення топології (масиви NumPy) для швидких обчислень на великих мережах.
    # Вузли нумеруються 0..N-1 (спочатку хости, потім leaf тощо), лінки - пари індексів.
    #   digits[i, j] = цифра a_j адреси вузла i (j = 1..levels), або -1, якщо в вузла такої цифри немає.
    #   Вузли з однаковими старшими цифрами належать одному піддереву ("поду").
    def __init__(self, levels, names, node_levels, digits, edge_u, edge_v, edge_levels,
                 children_count, parents_count):
        self.levels = levels
        self.children_count = children_count   # скільки значень має цифра a_j
        self.parents_count = parents_count     # скільки значень має цифра b_j
        self.names = names
        self.index_of = {name: i for i, name in enumerate(names)}
        self.node_levels = node_levels
        self.digits = digits
        self.edge_u = edge_u
        self.edge_v = edge_v
        self.edge_levels = edge_levels
        self.node_count = len(names)
        self.level_offsets = np.searchsorted(node_levels, np.arange(levels + 2))   # з якого індексу починається рівень

    def node_index(self, level, a_values, b_values):
        # Номер вузла за його адресою: a_values[j] - цифра a_j (j = level+1..L), b_values - цифри b_1..b_level.
        # Адреса читається як число в змішаній системі числення (так вузли й нумерувались при побудові).
        value = 0
        for j in range(self.levels, level, -1):
            value = value * self.children_count[j] + a_values[j]
        for j in range(1, level + 1):
            value = value * self.parents_count[j] + b_values[j - 1]
        return self.level_offsets[level] + value

    def ecmp_path_groups(self, sources, targets, alive, seed=0, attempts=8):
        # Випадкові найкоротші маршрути між хостами для всіх пар одразу (векторно, без пошуку по графу).
        # Усі найкоротші маршрути fat-tree - це підйом до рівня зустрічі і спуск, а вибір задають цифри b
        # (які саме комутатори вгору). Для пар, у яких вибраний маршрут зачепив вимкнений вузол,
        # цифри обираються заново. Повертає (групи, невирішені): групи = [(номери пар, матриця вузлів)],
        # невирішені - номери пар, для яких маршрут не знайдено.
        rng = np.random.default_rng(seed)
        sources, targets = np.asarray(sources), np.asarray(targets)
        levels = self.levels
        half = self.children_count[1]
        source_digits, target_digits = self.digits[sources], self.digits[targets]
        differs = source_digits[:, 1:levels + 1] != target_digits[:, 1:levels + 1]
        meeting_level = levels - np.argmax(differs[:, ::-1], axis=1)   # найстарша цифра, що відрізняється

        found_groups = []
        pending = np.flatnonzero(differs.any(axis=1))
        for _ in range(attempts):
            if pending.size == 0:
                break
            still_pending = []
            for level in np.unique(meeting_level[pending]):
                chosen = pending[meeting_level[pending] == level]
                count = len(chosen)
                b = [np.zeros(count, dtype=np.int64)] + [
                    rng.integers(0, half, size=count) for _ in range(int(level) - 1)]   # b_1 = 0, далі випадково
                columns = []
                for lower in range(0, int(level) + 1):                    # підйом від джерела
                    a_values = {j: source_digits[chosen, j].astype(np.int64) for j in range(lower + 1, levels + 1)}
                    columns.append(self.node_index(lower, a_values, b[:lower]))
                for lower in range(int(level) - 1, -1, -1):               # спуск до цілі
                    a_values = {j: target_digits[chosen, j].astype(np.int64) for j in range(lower + 1, levels + 1)}
                    columns.append(self.node_index(lower, a_values, b[:lower]))
                nodes = np.stack(columns, axis=1)
                works = alive[nodes].all(axis=1)
                if works.any():
                    found_groups.append((chosen[works], nodes[works]))
                still_pending.extend(chosen[~works].tolist())
            pending = np.array(still_pending, dtype=np.int64)
        return found_groups, pending

    def ecmp_paths(self, sources, targets, alive, seed=0, attempts=8):
        # Те саме, але список маршрутів (масив вузлів або None) у порядку пар
        groups, _ = self.ecmp_path_groups(sources, targets, alive, seed, attempts)
        result = [None] * len(sources)
        for positions, matrix in groups:
            for position, row in zip(positions, matrix):
                result[position] = row
        return result

    def alive_mask(self, disabled_names=()):
        mask = np.ones(self.node_count, dtype=bool)
        for name in disabled_names:
            mask[self.index_of[name]] = False
        return mask

    def alive_edges(self, alive):
        return alive[self.edge_u] & alive[self.edge_v]

    def build_csr(self, alive):
        # Список сусідів у форматі CSR для живих вузлів і лінків: сусіди вузла i - це
        # indices[indptr[i]:indptr[i+1]]
        keep = self.alive_edges(alive)
        sources = np.concatenate([self.edge_u[keep], self.edge_v[keep]])
        targets = np.concatenate([self.edge_v[keep], self.edge_u[keep]])
        order = np.argsort(sources, kind="stable")
        indices = targets[order].astype(np.int32)
        indptr = np.zeros(self.node_count + 1, dtype=np.int64)
        np.cumsum(np.bincount(sources, minlength=self.node_count), out=indptr[1:])
        return indptr, indices


def gather_neighbors(indptr, indices, frontier):
    # Усі сусіди вузлів фронту одним векторним запитом. Повертає (сусіди, їхні "батьки" з фронту).
    starts = indptr[frontier]
    lengths = indptr[frontier + 1] - starts
    total = int(lengths.sum())
    if total == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    shifts = np.repeat(starts - (np.cumsum(lengths) - lengths), lengths)
    neighbors = indices[shifts + np.arange(total)]
    parents = np.repeat(frontier, lengths)
    return neighbors, parents


def bfs_distances(indptr, indices, source, node_count):
    # Відстані (у хопах) від source до всіх вузлів; -1 = недосяжний
    distance = np.full(node_count, -1, dtype=np.int32)
    distance[source] = 0
    frontier = np.array([source], dtype=np.int32)
    depth = 0
    while frontier.size:
        neighbors, _ = gather_neighbors(indptr, indices, frontier)
        neighbors = neighbors[distance[neighbors] < 0]
        if neighbors.size == 0:
            break
        frontier = np.unique(neighbors)
        depth += 1
        distance[frontier] = depth
    return distance


def bfs_path_counts(indptr, indices, source, node_count):
    # Відстані і кількість різних найкоротших маршрутів від source до кожного вузла
    distance = np.full(node_count, -1, dtype=np.int32)
    paths = np.zeros(node_count, dtype=np.float64)
    distance[source] = 0
    paths[source] = 1.0
    frontier = np.array([source], dtype=np.int32)
    depth = 0
    while frontier.size:
        neighbors, parents = gather_neighbors(indptr, indices, frontier)
        new = distance[neighbors] < 0
        neighbors, parents = neighbors[new], parents[new]
        if neighbors.size == 0:
            break
        paths += np.bincount(neighbors, weights=paths[parents], minlength=node_count)
        frontier = np.unique(neighbors)
        depth += 1
        distance[frontier] = depth
    return distance, paths


def component_labels(indptr, indices, alive):
    # Номер компоненти зв'язності кожного живого вузла (мертві = -1) і кількість компонент
    node_count = len(alive)
    labels = np.full(node_count, -1, dtype=np.int64)
    degree = np.diff(indptr)
    isolated = alive & (degree == 0)
    next_label = 0
    for node in np.flatnonzero(alive & (degree > 0)):
        if labels[node] >= 0:
            continue
        reached = bfs_distances(indptr, indices, node, node_count) >= 0
        labels[reached] = next_label
        next_label += 1
    isolated_nodes = np.flatnonzero(isolated)
    labels[isolated_nodes] = next_label + np.arange(len(isolated_nodes))
    return labels, next_label + len(isolated_nodes)


def bfs_parents(indptr, indices, source, node_count):
    # Дерево найкоротших шляхів: parent[v] - попередній вузол на шляху від source (-1 = недосяжний)
    distance = np.full(node_count, -1, dtype=np.int32)
    parent = np.full(node_count, -1, dtype=np.int64)
    distance[source] = 0
    frontier = np.array([source], dtype=np.int32)
    depth = 0
    while frontier.size:
        neighbors, parents = gather_neighbors(indptr, indices, frontier)
        new = distance[neighbors] < 0
        neighbors, parents = neighbors[new], parents[new]
        if neighbors.size == 0:
            break
        parent[neighbors] = parents
        frontier = np.unique(neighbors)
        depth += 1
        distance[frontier] = depth
    return parent
