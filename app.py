import queue
import random
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from types import SimpleNamespace
from dataclasses import replace
from tkinter import simpledialog

import networkx as nx
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from constants import NODE_HOST, ROUTE_COLORS
from drawing import TopologyDrawer, TopologyView
from experiments import (SCOPE_LABELS, latency_ns, run_failure_sweeps, sweep_configs, traffic_benchmark,
                         write_csv)
from layout import compute_layout_positions, layout_subset
from metrics import compare_by_host_count, compare_fat_tree_levels, compute_topology_metrics, format_metrics
from routing import build_traffic_pairs, compute_group_paths, format_path, summarize_link_load
from topology import MAX_NODES, FatTreeConfig, build_fat_tree, fat_tree_size, get_nodes_by_kind
from blocks import build_structure_view, max_depth, prefix_for_node, sibling_count
from views import FULL_DRAW_MAX_NODES, VIEW_ALL, VIEW_MODE_LABELS, VIEW_ROUTES, VIEW_STRUCTURE, select_route_nodes

class FatTreeSimulatorApp:
    PICK_RADIUS_PIXELS = 14

    # (назва поля в конфігурації, підпис у вікні, мін, макс, крок)
    PARAMETER_FIELDS = [
        ("levels", "Рівнів комутаторів (2-4)", 2, 4, 1),
        ("ports_per_switch", "Портів на комутатор (k)", 2, 40, 2),
    ]

    def __init__(self, root, config=None):
        self.root = root
        self.root.title("Fat-Tree симулятор")
        self.root.geometry("1450x900")

        self.disabled_nodes = set()      # вимкнені вузли
        self.route_groups = []           # створені набори маршрутів
        self.pending_selection = None    # режим вибору цілей після ПКМ
        self.route_groups_created = 0
        self.resize_job = None
        self.route_view_index = None     # None = показати всі маршрути, число = лише цей

        self.view_mode = VIEW_ALL        # що малювати: усе / частину / лише маршрути
        self.view_prefix = ()            # де ми у вигляді "Структура": номери груп від верхнього рівня вниз
        self.structure_view = None       # останній побудований вигляд "Структура" (для підказок і меню)
        self.topology_version = 0        # збільшується при кожній новій топології (щоб відкидати застарілі розрахунки)
        self.focus_node = None           # вузол, до якого перейшли через "Знайти вузол"
        self.updating_controls = False   # True, коли елементи керування міняє сама програма
        self.active_graph_cache = (None, None)
        self.static_key = None           # від чого залежить статичний шар малюнка (лінки, вузли)
        self.background = None           # запам'ятована картинка статичного шару
        self.current_view = None
        self.last_experiment_rows = []   # результати останньої серії відмов (для збереження в CSV)
        self.use_blit = True             # False, якщо blitting не підтримується - тоді перемальовуємо все

        self.build_widgets(config or FatTreeConfig())
        self.rebuild_topology()

    # ---------------- інтерфейс ----------------

    def build_widgets(self, config):
        # Вікно: [панель керування] | [малюнок + рядок стану] | [журнал]. Межі між ними можна перетягувати.
        self.paned = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, sashwidth=7, sashrelief=tk.RAISED,
                                    opaqueresize=True)
        self.paned.pack(fill=tk.BOTH, expand=True)

        panel = self.build_controls_column()
        self.build_plot_column()
        self.build_console_column()
        self.build_parameter_controls(panel, config)
        self.build_view_controls(panel)
        self.build_route_controls(panel)
        self.build_action_buttons(panel)

        guarded = self.ignore_when_typing
        self.root.bind("<Return>", guarded(self.finish_selection))
        self.root.bind("<Escape>", guarded(self.cancel_selection))
        self.root.bind("<Left>", guarded(lambda: self.switch_route_view(-1)))
        self.root.bind("<Right>", guarded(lambda: self.switch_route_view(1)))
        self.root.bind("<Prior>", guarded(lambda: self.switch_sibling(-1)))   # PageUp
        self.root.bind("<Next>", guarded(lambda: self.switch_sibling(1)))     # PageDown
        self.root.bind("<F2>", lambda event: self.toggle_console())
        self.update_capacity_hint()

    def ignore_when_typing(self, handler):
        # Гаряча клавіша не діє, коли фокус у полі вводу або журналі (там клавіші потрібні для тексту)
        def wrapper(event):
            if isinstance(self.root.focus_get(), (tk.Entry, tk.Spinbox, tk.Text)):
                return None
            handler()
            return None
        return wrapper

    def build_controls_column(self):
        # Ліва колонка з прокруткою: якщо елементів забагато, з'являється повзунок
        outer = tk.Frame(self.paned)
        self.paned.add(outer, width=360, minsize=260, stretch="never")
        scroll_canvas = tk.Canvas(outer, highlightthickness=0)
        scrollbar = tk.Scrollbar(outer, orient=tk.VERTICAL, command=scroll_canvas.yview)
        scroll_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        scroll_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        panel = tk.Frame(scroll_canvas)
        window_id = scroll_canvas.create_window((0, 0), window=panel, anchor="nw")
        panel.bind("<Configure>", lambda event: scroll_canvas.configure(scrollregion=scroll_canvas.bbox("all")))
        scroll_canvas.bind("<Configure>", lambda event: scroll_canvas.itemconfigure(window_id, width=event.width))

        def on_mouse_wheel(event):
            if event.num == 4:
                step = -1
            elif event.num == 5:
                step = 1
            else:
                step = -1 if event.delta > 0 else 1
            scroll_canvas.yview_scroll(step, "units")

        def bind_wheel(event):
            for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                outer.bind_all(sequence, on_mouse_wheel)

        def unbind_wheel(event):
            for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                outer.unbind_all(sequence)

        outer.bind("<Enter>", bind_wheel)
        outer.bind("<Leave>", unbind_wheel)
        return panel

    def build_plot_column(self):
        center = tk.Frame(self.paned)
        self.paned.add(center, minsize=300, stretch="always")

        # Рядок стану під малюнком
        status_bar = tk.Frame(center)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        self.hover_var = tk.StringVar(value="")
        tk.Label(status_bar, textvariable=self.hover_var, anchor="w", fg="#333333").pack(fill=tk.X, padx=4)
        self.status_var = tk.StringVar(value="")
        status_label = tk.Label(status_bar, textvariable=self.status_var, anchor="w", justify=tk.LEFT, fg="#0b5394")
        status_label.pack(fill=tk.X, padx=4)
        status_bar.bind("<Configure>", lambda event: status_label.configure(wraplength=max(200, event.width - 12)))

        self.figure = Figure(figsize=(9, 8), dpi=100)
        self.axes = self.figure.add_axes([0, 0, 1, 1])
        self.canvas = FigureCanvasTkAgg(self.figure, master=center)
        self.drawer = TopologyDrawer(self.figure, self.axes)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("button_press_event", self.on_mouse_click)
        self.canvas.mpl_connect("motion_notify_event", self.on_mouse_move)
        self.canvas.mpl_connect("resize_event", self.on_resize)

    def build_console_column(self):
        # Журнал на всю висоту справа. Ширину міняють перетягуванням межі, ховають кнопкою або F2.
        # Текст можна виділяти мишею і копіювати (Ctrl+C або меню правої кнопки), але не редагувати.
        self.console_frame = tk.Frame(self.paned)
        header = tk.Frame(self.console_frame)
        header.pack(fill=tk.X)
        tk.Label(header, text="Журнал", font=("TkDefaultFont", 10, "bold")).pack(side=tk.LEFT, padx=4)
        tk.Button(header, text="Сховати (F2)", command=self.hide_console).pack(side=tk.RIGHT, padx=2)
        tk.Button(header, text="Очистити", command=self.clear_log).pack(side=tk.RIGHT, padx=2)
        tk.Button(header, text="Зберегти...", command=self.save_log).pack(side=tk.RIGHT, padx=2)
        tk.Button(header, text="Копіювати все", command=self.copy_all_log).pack(side=tk.RIGHT, padx=2)

        body = tk.Frame(self.console_frame)
        body.pack(fill=tk.BOTH, expand=True)
        scrollbar = tk.Scrollbar(body)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text = tk.Text(body, wrap=tk.WORD, font=("Consolas", 9), yscrollcommand=scrollbar.set,
                                exportselection=False, undo=False)
        self.log_text.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.log_text.yview)

        navigation_keys = {"Left", "Right", "Up", "Down", "Prior", "Next", "Home", "End"}

        def on_key(event):
            # Дозволені: Ctrl+C / Ctrl+A / Ctrl+Insert і клавіші навігації; решта (набір тексту) блокується
            if event.state & 0x4 and event.keysym.lower() in ("c", "a", "insert"):
                return None
            if event.keysym in navigation_keys:
                return None
            return "break"

        self.log_text.bind("<Key>", on_key)
        self.log_text.bind("<Button-1>", lambda event: self.log_text.focus_set())
        self.log_text.bind("<Control-a>", lambda event: (self.select_all_log(), "break")[1])
        self.log_text.bind("<Control-A>", lambda event: (self.select_all_log(), "break")[1])
        self.log_text.bind("<Button-3>", self.show_log_menu)

        self.console_width = 460
        self.console_visible = False
        self.show_console()

    def select_all_log(self):
        self.log_text.tag_add("sel", "1.0", "end-1c")

    def copy_selection_log(self):
        try:
            text = self.log_text.get("sel.first", "sel.last")
        except tk.TclError:
            return   # нічого не виділено
        self.root.clipboard_clear()
        self.root.clipboard_append(text)

    def copy_all_log(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.log_text.get("1.0", "end-1c"))
        self.set_status("Журнал скопійовано в буфер обміну.")

    def save_log(self):
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Текст", "*.txt")],
                                            title="Зберегти журнал")
        if path:
            with open(path, "w", encoding="utf-8") as file:
                file.write(self.log_text.get("1.0", "end-1c"))
            self.set_status(f"Журнал збережено: {path}")

    def show_log_menu(self, event):
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label="Копіювати виділене", command=self.copy_selection_log)
        menu.add_command(label="Виділити все", command=self.select_all_log)
        menu.add_command(label="Копіювати все", command=self.copy_all_log)
        menu.add_separator()
        menu.add_command(label="Зберегти в файл...", command=self.save_log)
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def build_parameter_controls(self, panel, config):
        params_frame = tk.LabelFrame(panel, text="Параметри топології")
        params_frame.pack(fill=tk.X, padx=4, pady=(4, 0))
        self.parameter_vars = {}
        for row, (field_name, label, minimum, maximum, step) in enumerate(self.PARAMETER_FIELDS):
            variable = tk.IntVar(value=getattr(config, field_name))
            variable.trace_add("write", lambda *args: self.update_capacity_hint())
            self.parameter_vars[field_name] = variable
            tk.Label(params_frame, text=label, anchor="w").grid(row=row, column=0, sticky="w", padx=4)
            tk.Spinbox(params_frame, from_=minimum, to=maximum, increment=step, width=5,
                       textvariable=variable).grid(row=row, column=1, padx=4)
        self.capacity_var = tk.StringVar()
        tk.Label(params_frame, textvariable=self.capacity_var, anchor="w", justify=tk.LEFT,
                 wraplength=320, fg="#555555").grid(row=len(self.PARAMETER_FIELDS), column=0, columnspan=3, sticky="w")
        tk.Button(params_frame, text="Побудувати заново", command=self.rebuild_topology).grid(
            row=len(self.PARAMETER_FIELDS) + 1, column=0, columnspan=3, sticky="w", padx=4, pady=3)

    def build_view_controls(self, panel):
        view_frame = tk.LabelFrame(panel, text="Вигляд (для великих топологій)")
        view_frame.pack(fill=tk.X, padx=4, pady=4)
        mode_row = tk.Frame(view_frame)
        mode_row.pack(fill=tk.X)
        tk.Label(mode_row, text="Що показувати:").pack(side=tk.LEFT)
        self.view_mode_var = tk.StringVar(value=VIEW_MODE_LABELS[VIEW_ALL])
        tk.OptionMenu(mode_row, self.view_mode_var, *VIEW_MODE_LABELS.values(),
                      command=self.on_view_mode_selected).pack(side=tk.LEFT, padx=4)
        nav_row = tk.Frame(view_frame)
        nav_row.pack(fill=tk.X, pady=2)
        tk.Button(nav_row, text="Вгору", command=self.go_up).pack(side=tk.LEFT)
        tk.Button(nav_row, text="< Сусід", command=lambda: self.switch_sibling(-1)).pack(side=tk.LEFT, padx=2)
        tk.Button(nav_row, text="Сусід >", command=lambda: self.switch_sibling(1)).pack(side=tk.LEFT)
        tk.Button(nav_row, text="Корінь", command=self.go_root).pack(side=tk.LEFT, padx=2)
        find_row = tk.Frame(view_frame)
        find_row.pack(fill=tk.X, pady=2)
        tk.Label(find_row, text="Знайти вузол:").pack(side=tk.LEFT)
        self.focus_entry_var = tk.StringVar()
        focus_entry = tk.Entry(find_row, textvariable=self.focus_entry_var, width=10)
        focus_entry.pack(side=tk.LEFT, padx=4)
        focus_entry.bind("<Return>", lambda event: (self.jump_to_node(), "break")[1])
        tk.Button(find_row, text="Перейти", command=self.jump_to_node).pack(side=tk.LEFT)
        self.view_info_var = tk.StringVar(value="")
        tk.Label(view_frame, textvariable=self.view_info_var, anchor="w", justify=tk.LEFT,
                 wraplength=320, fg="#555555").pack(fill=tk.X)

    def build_route_controls(self, panel):
        routes_frame = tk.LabelFrame(panel, text="Маршрути")
        routes_frame.pack(fill=tk.X, padx=4, pady=4)
        alternatives_row = tk.Frame(routes_frame)
        alternatives_row.pack(fill=tk.X)
        tk.Label(alternatives_row, text="Маршрутів до одного вузла:").pack(side=tk.LEFT)
        self.alternatives_var = tk.IntVar(value=3)
        tk.Spinbox(alternatives_row, from_=1, to=4, width=3, textvariable=self.alternatives_var).pack(side=tk.LEFT, padx=3)
        switch_row = tk.Frame(routes_frame)
        switch_row.pack(fill=tk.X, pady=2)
        tk.Button(switch_row, text="< Попередній", command=lambda: self.switch_route_view(-1)).pack(side=tk.LEFT)
        tk.Button(switch_row, text="Наступний >", command=lambda: self.switch_route_view(1)).pack(side=tk.LEFT, padx=2)
        tk.Button(switch_row, text="Усі", command=self.show_all_routes).pack(side=tk.LEFT)
        self.route_view_var = tk.StringVar(value="")
        tk.Label(routes_frame, textvariable=self.route_view_var, anchor="w", fg="#0b5394").pack(fill=tk.X)
        self.accumulate_routes_var = tk.BooleanVar(value=False)
        tk.Checkbutton(routes_frame, text="Накопичувати маршрути",
                       variable=self.accumulate_routes_var).pack(anchor="w")
        self.show_hosts_var = tk.BooleanVar(value=True)
        tk.Checkbutton(routes_frame, text="Показувати хости", variable=self.show_hosts_var,
                       command=self.redraw).pack(anchor="w")

    def build_action_buttons(self, panel):
        buttons_before = [
            ("Готово (завершити вибір цілей) [Enter]", self.finish_selection),
            ("Скасувати вибір [Esc]", self.cancel_selection),
            ("All-to-all: зсув на пів мережі", lambda: self.add_all_to_all("shift")),
            ("All-to-all: випадкова перестановка", lambda: self.add_all_to_all("random")),
        ]
        for text, command in buttons_before:
            tk.Button(panel, text=text, command=command).pack(fill=tk.X, padx=4, pady=1)

        # Випадкові відмови: відсоток комутаторів обирається
        failure_row = tk.Frame(panel)
        failure_row.pack(fill=tk.X, padx=4, pady=1)
        tk.Button(failure_row, text="Вимкнути випадкові комутатори", command=self.disable_random_switches).pack(
            side=tk.LEFT, fill=tk.X, expand=True)
        self.failure_percent_var = tk.IntVar(value=10)
        tk.Spinbox(failure_row, from_=1, to=90, increment=1, width=3,
                   textvariable=self.failure_percent_var).pack(side=tk.LEFT, padx=(4, 0))
        tk.Label(failure_row, text="%").pack(side=tk.LEFT)

        buttons = [
            ("Увімкнути всі вузли", self.enable_all_nodes),
            ("Очистити маршрути", self.clear_routes),
            ("Метрики поточної мережі", self.show_current_metrics),
            ("Порівняти 2/3/4 рівні", self.compare_levels),
        ]
        for text, command in buttons:
            tk.Button(panel, text=text, command=command).pack(fill=tk.X, padx=4, pady=1)

        compare_row = tk.Frame(panel)
        compare_row.pack(fill=tk.X, padx=4)
        tk.Label(compare_row, text="Відмов у порівнянні, %:").pack(side=tk.LEFT)
        self.compare_failures_var = tk.IntVar(value=0)
        tk.Spinbox(compare_row, from_=0, to=90, increment=5, width=4,
                   textvariable=self.compare_failures_var).pack(side=tk.LEFT, padx=4)
        compare_size_row = tk.Frame(panel)
        compare_size_row.pack(fill=tk.X, padx=4)
        self.compare_by_hosts_var = tk.BooleanVar(value=False)
        tk.Checkbutton(compare_size_row, text="Однакова кількість хостів ~",
                       variable=self.compare_by_hosts_var).pack(side=tk.LEFT)
        self.compare_hosts_var = tk.IntVar(value=1000)
        tk.Entry(compare_size_row, textvariable=self.compare_hosts_var, width=8).pack(side=tk.LEFT)

        experiments_frame = tk.LabelFrame(panel, text="Експерименти")
        experiments_frame.pack(fill=tk.X, padx=4, pady=(6, 2))
        latency_row = tk.Frame(experiments_frame)
        latency_row.pack(fill=tk.X)
        tk.Label(latency_row, text="Затримка, нс: комутатор").pack(side=tk.LEFT)
        self.switch_latency_var = tk.IntVar(value=300)
        tk.Spinbox(latency_row, from_=1, to=100000, increment=50, width=6,
                   textvariable=self.switch_latency_var).pack(side=tk.LEFT, padx=2)
        tk.Label(latency_row, text="лінк").pack(side=tk.LEFT)
        self.link_latency_var = tk.IntVar(value=50)
        tk.Spinbox(latency_row, from_=0, to=100000, increment=10, width=5,
                   textvariable=self.link_latency_var).pack(side=tk.LEFT, padx=2)
        runs_row = tk.Frame(experiments_frame)
        runs_row.pack(fill=tk.X)
        tk.Label(runs_row, text="Випадкових перестановок у тесті:").pack(side=tk.LEFT)
        self.random_runs_var = tk.IntVar(value=5)
        tk.Spinbox(runs_row, from_=1, to=50, width=4, textvariable=self.random_runs_var).pack(side=tk.LEFT, padx=2)
        tk.Button(experiments_frame, text="Тест трафіку (поточна мережа з відмовами)",
                  command=self.run_traffic_benchmark).pack(fill=tk.X, pady=1)
        tk.Button(experiments_frame, text="Серія відмов (повтори, CSV)...",
                  command=self.open_sweep_dialog).pack(fill=tk.X, pady=1)

        self.console_toggle_button = tk.Button(panel, command=self.toggle_console)
        self.console_toggle_button.pack(fill=tk.X, padx=4, pady=(6, 4))
        self.update_console_button()

    # ---------------- журнал ----------------

    def show_console(self):
        if not self.console_visible:
            self.paned.add(self.console_frame, width=self.console_width, minsize=200, stretch="never")
            self.console_visible = True
            if hasattr(self, "console_toggle_button"):
                self.update_console_button()

    def hide_console(self):
        if self.console_visible:
            self.console_width = max(200, self.console_frame.winfo_width())
            self.paned.forget(self.console_frame)
            self.console_visible = False
            self.update_console_button()

    def toggle_console(self):
        if self.console_visible:
            self.hide_console()
        else:
            self.show_console()

    def update_console_button(self):
        self.console_toggle_button.config(text="Сховати журнал (F2)" if self.console_visible else "Показати журнал (F2)")

    def clear_log(self):
        self.log_text.delete("1.0", tk.END)

    def log(self, message):
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)

    def set_status(self, message):
        self.status_var.set(message)

    def read_config_from_fields(self):
        return FatTreeConfig(**{name: var.get() for name, var in self.parameter_vars.items()})

    def update_capacity_hint(self):
        # Підказка: скільки вузлів вийде з поточних параметрів
        if not hasattr(self, "capacity_var") or len(self.parameter_vars) < len(self.PARAMETER_FIELDS):
            return
        try:
            counts = fat_tree_size(self.read_config_from_fields())
        except tk.TclError:
            return
        except ValueError as error:
            self.capacity_var.set(str(error))
            return
        switches = sum(count for level, count in counts.items() if level > 0)
        per_level = ", ".join(f"р.{level}: {count}" for level, count in counts.items() if level > 0)
        text = f"Хостів: {counts[0]}. Комутаторів: {switches} ({per_level}). Усього вузлів: {counts[0] + switches}."
        if counts[0] + switches > MAX_NODES:
            text += f" ЗАБАГАТО (максимум {MAX_NODES})!"
        elif counts[0] + switches > FULL_DRAW_MAX_NODES:
            text += " Велика топологія: за замовчуванням вигляд 'Структура' (групи в блоках)."
        self.capacity_var.set(text)

    # ---------------- топологія ----------------

    def rebuild_topology(self):
        try:
            config = self.read_config_from_fields()
            self.set_status("Будую топологію...")
            self.root.update_idletasks()
            graph = build_fat_tree(config)
        except (ValueError, tk.TclError) as error:
            self.set_status(f"Не вдалося побудувати: {error}")
            return

        self.config = config
        self.full_graph = graph
        self.full_positions = compute_layout_positions(graph)
        self.hosts_count = sum(1 for _, d in graph.nodes(data=True) if d["level"] == 0)
        self.topology_version += 1

        self.disabled_nodes.clear()
        self.route_groups.clear()
        self.pending_selection = None
        self.route_groups_created = 0
        self.route_view_index = None
        self.focus_node = None
        self.view_prefix = ()
        self.structure_view = None

        # Велика топологія за замовчуванням показується у вигляді "Структура" (групи згорнуті в блоки)
        is_large = graph.number_of_nodes() > FULL_DRAW_MAX_NODES
        self.set_view_mode(VIEW_STRUCTURE if is_large else VIEW_ALL)
        self.show_hosts_var.set(True if is_large else self.hosts_count <= 300)

        self.log_text.delete("1.0", tk.END)
        self.log(f"=== Fat-Tree: рівнів {config.levels}, портів на комутатор {config.ports_per_switch} ===")
        self.log(f"Вузлів: {graph.number_of_nodes()}, лінків: {graph.number_of_edges()}. Метрики рахуються у фоні...")
        if is_large:
            self.log("Велика топологія: вигляд 'Структура'. Подвійний клік по блоку (або ПКМ -> 'Зайти всередину')\n"
                     "відкриває групу; 'Вгору' і 'Корінь' повертають назад.\n")
        self.set_status("ПКМ по вузлу - меню. ЛКМ - інформація про вузол.")
        self.redraw()
        self.start_metrics_job("Метрики мережі", frozenset())

    def active_graph(self):
        # Граф без вимкнених вузлів. Для великих мереж це легкий "вигляд" без копіювання (миттєво),
        # для малих - справжня копія (алгоритми працюють швидше), яка кешується.
        if not self.disabled_nodes:
            return self.full_graph
        if self.full_graph.number_of_nodes() > 5000:
            return nx.restricted_view(self.full_graph, self.disabled_nodes, [])
        key = frozenset(self.disabled_nodes)
        if self.active_graph_cache[0] != key:
            alive_nodes = [node for node in self.full_graph.nodes if node not in key]
            self.active_graph_cache = (key, self.full_graph.subgraph(alive_nodes).copy())
        return self.active_graph_cache[1]

    def describe_node(self, node):
        if node not in self.full_graph:   # це блок у вигляді "Структура"
            info = self.structure_view.blocks[node] if self.structure_view else None
            if not info:
                return node
            return (f"{info['label']} | {info['levels_text']} | хостів {info['hosts']}, комутаторів {info['switches']}"
                    + (f" | ВИМКНЕНО {info['dead']}" if info["dead"] else ""))
        data = self.full_graph.nodes[node]
        if node in self.disabled_nodes:
            return f"{node} | {data['kind']} | рівень {data['level']} | ВИМКНЕНО"
        degree = sum(1 for neighbor in self.full_graph.neighbors(node) if neighbor not in self.disabled_nodes)
        return f"{node} | {data['kind']} | рівень {data['level']} | ступінь {degree}"

    # ---------------- малювання ----------------

    def on_resize(self, event):
        # Перемальовуємо після зміни розміру вікна (з невеликою затримкою)
        if self.resize_job:
            self.root.after_cancel(self.resize_job)
        self.resize_job = self.root.after(200, self.redraw)

    def redraw(self):
        # Два шари: статичний (лінки, вузли) перемальовується лише коли змінився вигляд/розмір/вимкнені вузли,
        # а динамічний (маршрути, кільця, підписи, легенда) малюється поверх запам'ятованої картинки
        self.resize_job = None
        self.update_route_view_label()
        self.normalize_view_mode()
        key = self.compute_static_key()
        if key != self.static_key or self.background is None or not self.use_blit:
            self.draw_static_layer(key)
        self.draw_dynamic_layer()

    def normalize_view_mode(self):
        if self.view_mode == VIEW_ROUTES and not select_route_nodes(self.route_groups):
            self.set_status("Маршрутів ще немає - показую структуру.")
            self.set_view_mode(VIEW_STRUCTURE)

    def compute_static_key(self):
        route_signature = frozenset(select_route_nodes(self.route_groups)) if self.view_mode == VIEW_ROUTES else None
        figure_size = tuple(int(value) for value in self.figure.bbox.size)
        return (id(self.full_graph), self.view_mode, self.view_prefix, self.show_hosts_var.get(),
                frozenset(self.disabled_nodes), figure_size, route_signature)

    def draw_static_layer(self, key):
        prepared = self.prepare_view()
        positions = prepared.positions
        self.view_node_names = list(positions)
        self.view_position_array = (np.array([positions[n] for n in self.view_node_names])
                                    if positions else np.zeros((0, 2)))
        self.current_view = TopologyView(
            graph=prepared.graph, config=self.config, positions=positions, width=prepared.width,
            node_names=self.view_node_names, position_array=self.view_position_array,
            disabled_nodes=self.disabled_nodes, show_hosts=self.show_hosts_var.get(),
            route_groups=self.route_groups, route_view_index=self.route_view_index,
            pending_selection=self.pending_selection, focus_node=self.focus_node,
            y_min=prepared.y_min, y_max=prepared.y_max, blocks=prepared.blocks, map_node=prepared.map_node,
            blocks_per_row=prepared.blocks_per_row,
        )
        self.pickable_indices = self.drawer.draw_static(self.current_view)
        self.static_key = key
        self.background = None
        if self.use_blit:
            try:
                self.canvas.draw()
                self.background = self.canvas.copy_from_bbox(self.figure.bbox)
            except Exception:
                self.use_blit = False

    def draw_dynamic_layer(self):
        self.current_view = replace(
            self.current_view, route_groups=self.route_groups, route_view_index=self.route_view_index,
            pending_selection=self.pending_selection, focus_node=self.focus_node)
        self.drawer.draw_dynamic(self.current_view)
        if self.use_blit and self.background is not None:
            try:
                self.drawer.blit_dynamic(self.canvas, self.background)
                return
            except Exception:
                self.use_blit = False   # якщо blitting не працює - перемальовуємо все цілком
        self.canvas.draw()

    def prepare_view(self):
        # Визначає, що малювати зараз: повертає граф, позиції, ширину і дані про блоки
        total_nodes = self.full_graph.number_of_nodes()
        disabled_text = f" Вимкнено вузлів: {len(self.disabled_nodes)}." if self.disabled_nodes else ""

        if self.view_mode == VIEW_ALL:
            self.structure_view = None
            self.view_info_var.set(f"Показано все: {total_nodes} вузлів.{disabled_text}")
            return SimpleNamespace(graph=self.full_graph, positions=self.full_positions, width=self.hosts_count,
                                   y_min=-0.6, y_max=None, blocks={}, map_node=None, blocks_per_row=1)

        if self.view_mode == VIEW_ROUTES:
            self.structure_view = None
            nodes = select_route_nodes(self.route_groups)
            positions, width = layout_subset(self.full_graph, self.full_positions, nodes)
            self.view_info_var.set(f"Лише маршрути: {len(nodes)} із {total_nodes} вузлів.{disabled_text}")
            return SimpleNamespace(graph=self.full_graph.subgraph(nodes), positions=positions, width=width,
                                   y_min=-0.6, y_max=None, blocks={}, map_node=None, blocks_per_row=1)

        view = build_structure_view(self.full_graph, self.full_positions, self.view_prefix, self.disabled_nodes)
        self.structure_view = view
        if view.is_real:
            hint = "реальні вузли; блоки 'Вище' і 'Сусідні групи' - решта мережі"
        else:
            hint = "блоки (подвійний клік по групі - зайти всередину)"
        self.view_info_var.set(f"{' > '.join(view.breadcrumbs)}: {hint}.{disabled_text}")
        return SimpleNamespace(graph=view.graph, positions=view.positions, width=view.width, y_min=view.y_min,
                               y_max=view.y_max, blocks=view.blocks, map_node=view.node_key,
                               blocks_per_row=view.blocks_per_row)

    def set_view_mode(self, mode):
        self.view_mode = mode
        self.view_mode_var.set(VIEW_MODE_LABELS[mode])

    def on_view_mode_selected(self, label):
        self.view_mode = next(mode for mode, text in VIEW_MODE_LABELS.items() if text == label)
        if self.view_mode == VIEW_ALL and self.full_graph.number_of_nodes() > FULL_DRAW_MAX_NODES:
            self.set_status("Увага: велика топологія, малювання всього може бути повільним.")
        self.redraw()

    def go_up(self):
        if self.view_prefix:
            self.view_prefix = self.view_prefix[:-1]
        self.set_view_mode(VIEW_STRUCTURE)
        self.redraw()

    def go_root(self):
        self.view_prefix = ()
        self.set_view_mode(VIEW_STRUCTURE)
        self.redraw()

    def open_group(self, group):
        if len(self.view_prefix) < max_depth(self.config):
            self.view_prefix = self.view_prefix + (group,)
            self.redraw()

    def switch_sibling(self, step):
        # Перехід до сусідньої групи на тому ж рівні
        if self.view_prefix:
            count = sibling_count(self.config, len(self.view_prefix))
            self.view_prefix = self.view_prefix[:-1] + ((self.view_prefix[-1] + step) % count,)
        self.set_view_mode(VIEW_STRUCTURE)
        self.redraw()

    def jump_to_node(self):
        name = self.focus_entry_var.get().strip()
        if name not in self.full_graph:
            self.set_status(f"Вузла '{name}' немає. Приклади імен: H_0, L_3, A2_5, S_7.")
            return
        self.focus_node = name
        if self.view_mode != VIEW_ALL:
            self.view_prefix = prefix_for_node(self.full_graph.graph["structure"], self.config, name)
            self.set_view_mode(VIEW_STRUCTURE)
        self.set_status(f"Вузол {name} позначено зеленим колом (у блоці - кільце навколо блока).")
        self.redraw()

    # ---------------- мишка ----------------

    def find_node_near_pixel(self, pixel_x, pixel_y):
        if len(self.pickable_indices) == 0:
            return None
        display_xy = self.axes.transData.transform(self.view_position_array[self.pickable_indices])
        distances = np.hypot(display_xy[:, 0] - pixel_x, display_xy[:, 1] - pixel_y)
        nearest = int(np.argmin(distances))
        if distances[nearest] > self.PICK_RADIUS_PIXELS:
            return None
        return self.view_node_names[self.pickable_indices[nearest]]

    def on_mouse_move(self, event):
        node = self.find_node_near_pixel(event.x, event.y) if event.inaxes is self.axes else None
        self.hover_var.set(self.describe_node(node) if node else "")

    def on_mouse_click(self, event):
        if event.inaxes is not self.axes:
            return
        node = self.find_node_near_pixel(event.x, event.y)
        if node is None:
            return
        is_block = node not in self.full_graph
        if event.button == 3:
            self.pending_selection = None
            if is_block:
                self.show_block_menu(node, event.guiEvent)
            else:
                self.show_context_menu(node, event.guiEvent)
        elif event.button == 1:
            if is_block:
                info = self.structure_view.blocks[node]
                if getattr(event, "dblclick", False) and info["group"] is not None:
                    self.open_group(info["group"])
                elif self.pending_selection:
                    self.set_status("Це блок. Зайди в нього (подвійний клік), щоб обрати конкретний вузол.")
                else:
                    self.set_status(self.describe_node(node))
            elif self.pending_selection:
                self.handle_target_click(node)
            else:
                self.set_status(self.describe_node(node))

    def show_block_menu(self, key, tk_event):
        info = self.structure_view.blocks[key]
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label=self.describe_node(key), state=tk.DISABLED)
        menu.add_separator()
        if info["group"] is not None and len(self.view_prefix) < max_depth(self.config):
            menu.add_command(label="Зайти всередину групи", command=lambda: self.open_group(info["group"]))
        if info["label"] == "Вище":
            menu.add_command(label="Піднятися на рівень вгору", command=self.go_up)
        percent = self.read_failure_percent()
        menu.add_command(label=f"Вимкнути випадкові {percent}% комутаторів блока",
                         command=lambda: self.disable_random_in_block(key, percent / 100))
        menu.add_command(label="Увімкнути всі вузли блока", command=lambda: self.enable_block(key))
        try:
            menu.tk_popup(tk_event.x_root, tk_event.y_root)
        finally:
            menu.grab_release()

    def block_members(self, key):
        view = self.structure_view
        return np.flatnonzero(view.display_ids == view.block_id_by_key[key])

    def disable_random_in_block(self, key, fraction):
        structure = self.full_graph.graph["structure"]
        members = self.block_members(key)
        switches = [structure.names[i] for i in members
                    if structure.node_levels[i] > 0 and structure.names[i] not in self.disabled_nodes]
        count = max(1, int(fraction * len(switches))) if switches else 0
        failed = random.sample(switches, count)
        self.disabled_nodes.update(failed)
        self.log(f"*** Вимкнено {len(failed)} комутаторів у блоці '{self.structure_view.blocks[key]['label']}'")
        self.refresh_routes()
        self.redraw()

    def enable_block(self, key):
        structure = self.full_graph.graph["structure"]
        names = {structure.names[i] for i in self.block_members(key)}
        restored = names & self.disabled_nodes
        self.disabled_nodes -= restored
        self.log(f"*** Увімкнено вузлів у блоці '{self.structure_view.blocks[key]['label']}': {len(restored)}")
        self.refresh_routes(recompute_all=True)
        self.redraw()

    def show_context_menu(self, node, tk_event):
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(label=self.describe_node(node), state=tk.DISABLED)
        menu.add_separator()
        if node in self.disabled_nodes:
            menu.add_command(label="Увімкнути вузол", command=lambda: self.set_node_disabled(node, False))
        else:
            menu.add_command(label="Надіслати до одного вузла (клікни ціль)",
                             command=lambda: self.start_target_selection(node, multi=False))
            menu.add_command(label="Надіслати до кількох вузлів (клікай цілі, Enter)",
                             command=lambda: self.start_target_selection(node, multi=True))
            menu.add_command(label="Надіслати до вузла (ввести ім'я)...",
                             command=lambda: self.send_to_named_nodes(node))
            menu.add_command(label="Надіслати всім хостам (one-to-all)",
                             command=lambda: self.add_one_to_all(node))
            menu.add_command(label="Усі хости надсилають сюди (all-to-one)",
                             command=lambda: self.add_all_to_one(node))
            menu.add_separator()
            menu.add_command(label="Вимкнути вузол", command=lambda: self.set_node_disabled(node, True))
        try:
            menu.tk_popup(tk_event.x_root, tk_event.y_root)
        finally:
            menu.grab_release()

    # ---------------- вибір цілей ----------------

    def start_target_selection(self, source, multi):
        self.pending_selection = {"source": source, "multi": multi, "targets": []}
        if multi:
            self.set_status(f"Джерело {source} (чорне коло). Клікай ЛКМ по цілях (повторний клік знімає вибір), "
                            f"потім Enter / кнопка 'Готово'. Esc - скасувати.")
        else:
            self.set_status(f"Джерело {source} (чорне коло). Клікни ЛКМ по цільовому вузлу. Esc - скасувати.")
        self.redraw()

    def handle_target_click(self, node):
        selection = self.pending_selection
        if node == selection["source"] or node in self.disabled_nodes:
            self.set_status("Цей вузол не можна обрати ціллю (це джерело або вимкнений вузол).")
            return
        if not selection["multi"]:
            selection["targets"] = [node]
            self.finish_selection()
            return
        if node in selection["targets"]:
            selection["targets"].remove(node)
        else:
            selection["targets"].append(node)
        self.set_status(f"Обрано цілей: {len(selection['targets'])}. Enter - надіслати, Esc - скасувати.")
        self.redraw()

    def finish_selection(self):
        selection = self.pending_selection
        if not selection:
            return
        if not selection["targets"]:
            self.set_status("Спочатку обери хоча б одну ціль.")
            return
        self.pending_selection = None
        self.send_from(selection["source"], selection["targets"])

    def send_from(self, source, targets):
        pairs = [(source, target) for target in targets]
        try:
            alternatives = max(1, self.alternatives_var.get()) if len(targets) == 1 else 1
        except tk.TclError:
            alternatives = 1
        name = f"{source}->{targets[0]}" if len(targets) == 1 else f"{source}->{len(targets)} вузлів"
        self.add_route_group(name, pairs, alternatives)

    def send_to_named_nodes(self, source):
        # Для цілей, яких не видно на екрані (інша частина великої топології)
        answer = simpledialog.askstring("Надіслати", f"Від {source} до (імена через кому, напр. H_100, H_2000):",
                                        parent=self.root)
        if not answer:
            return
        names = [name.strip() for name in answer.split(",") if name.strip()]
        unknown = [name for name in names if name not in self.full_graph]
        active = self.active_graph()
        targets = [name for name in names if name in active and name != source]
        if unknown:
            self.set_status(f"Немає таких вузлів: {', '.join(unknown)}")
        if targets:
            self.send_from(source, targets)

    def cancel_selection(self):
        if self.pending_selection:
            self.pending_selection = None
            self.set_status("Вибір скасовано.")
            self.redraw()

    # ---------------- маршрути ----------------

    def add_one_to_all(self, source):
        targets = [n for n in get_nodes_by_kind(self.active_graph(), NODE_HOST) if n != source]
        self.add_route_group(f"one-to-all від {source}", [(source, t) for t in targets], 1)

    def add_all_to_one(self, target):
        sources = [n for n in get_nodes_by_kind(self.active_graph(), NODE_HOST) if n != target]
        self.add_route_group(f"all-to-one до {target}", [(s, target) for s in sources], 1)

    def add_all_to_all(self, mode):
        alive_hosts = get_nodes_by_kind(self.active_graph(), NODE_HOST)
        if len(alive_hosts) < 2:
            self.set_status("Недостатньо живих хостів.")
            return
        pairs = build_traffic_pairs(alive_hosts, mode=mode, shift_offset=len(alive_hosts) // 2)
        self.add_route_group(f"all-to-all ({mode})", pairs, 1, show_link_load=True, balanced=True)

    def compute_group_paths(self, pairs, alternatives, balanced=False, previous_paths=None):
        return compute_group_paths(self.active_graph(), pairs, alternatives, balanced, previous_paths,
                                   self.disabled_nodes)

    def add_route_group(self, name, pairs, alternatives, show_link_load=False, balanced=False):
        if not self.accumulate_routes_var.get():
            self.route_groups.clear()
        self.set_status("Рахую маршрути...")
        self.root.update_idletasks()
        color_index = self.route_groups_created % len(ROUTE_COLORS)
        self.route_groups_created += 1
        group = {
            "name": name, "pairs": pairs, "alternatives": alternatives, "balanced": balanced,
            "color": ROUTE_COLORS[color_index], "color_index": color_index,
            "paths": self.compute_group_paths(pairs, alternatives, balanced),
        }
        self.route_groups.append(group)
        self.route_view_index = None

        self.log(f"--- Маршрути [{name}] ---")
        best_paths = [paths[0] for paths in group["paths"].values() if paths]
        if len(pairs) == 1:
            paths = group["paths"][pairs[0]]
            if not paths:
                self.log("  маршруту немає")
            switch_ns, link_ns = self.read_latency()
            for index, path in enumerate(paths, start=1):
                self.log(f"  маршрут {index} (довжина {len(path) - 1}, ≈{latency_ns(len(path) - 1, switch_ns, link_ns)} нс): "
                         f"{format_path(path)}")
        else:
            lengths = [len(path) - 1 for path in best_paths]
            self.log(f"  досяжно {len(best_paths)}/{len(pairs)}"
                     + (f", довжина: макс={max(lengths)}, сер={sum(lengths) / len(lengths):.2f}" if lengths else ""))
        if show_link_load and best_paths:
            self.log("  навантаження на лінки (кількість маршрутів через лінк):\n"
                     + summarize_link_load(self.full_graph, best_paths, self.disabled_nodes))

        status = f"Показано маршрути [{name}]. Деталі в журналі."
        if len(pairs) == 1 and len(group["paths"][pairs[0]]) > 1:
            status += " Перемикай маршрути кнопками < > (або стрілками ←/→)."
        if self.view_mode == VIEW_STRUCTURE and self.structure_view and not self.structure_view.is_real:
            status += " Маршрут показано через блоки; деталі - режим 'Лише маршрути'."
        self.set_status(status)
        self.redraw()

    def refresh_routes(self, recompute_all=False):
        # Перебудова збережених маршрутів після зміни мережі. Для all-to-all (balanced) маршрути,
        # які ще працюють, лишаються як були - перебудовуються лише зламані (якщо не recompute_all).
        for group in self.route_groups:
            previous_paths = None if recompute_all else group["paths"]
            new_paths = self.compute_group_paths(group["pairs"], group["alternatives"],
                                                 group.get("balanced", False), previous_paths)
            broken = restored = rerouted = 0
            stretch_total = 0
            for pair in group["pairs"]:
                old, new = group["paths"].get(pair, []), new_paths[pair]
                if old and not new:
                    broken += 1
                elif new and not old:
                    restored += 1
                elif old and new and old[0] != new[0]:
                    rerouted += 1
                    stretch_total += len(new[0]) - len(old[0])
            group["paths"] = new_paths
            if broken or restored or rerouted:
                reachable = sum(1 for paths in new_paths.values() if paths)
                self.log(f"  [{group['name']}] перебудовано: {rerouted}, втрачено: {broken}, "
                         f"відновлено: {restored}; досяжно {reachable}/{len(group['pairs'])}"
                         + (f"; сер. зміна довжини перебудованих: {stretch_total / rerouted:+.2f} хопів" if rerouted else ""))
                if len(group["pairs"]) == 1:
                    new = new_paths[group["pairs"][0]]
                    self.log("    новий маршрут: " + (format_path(new[0]) if new else "немає"))

    def find_single_pair_group(self):
        # Остання група з одним відправником і однією ціллю (для неї є альтернативні маршрути)
        for group in reversed(self.route_groups):
            if len(group["pairs"]) == 1:
                return group
        return None

    def update_route_view_label(self):
        group = self.find_single_pair_group()
        paths = group["paths"][group["pairs"][0]] if group else []
        if self.route_view_index is not None and self.route_view_index >= len(paths):
            self.route_view_index = None
        if len(paths) < 2:
            self.route_view_var.set("")
        elif self.route_view_index is None:
            self.route_view_var.set(f"Показано всі маршрути ({len(paths)})")
        else:
            hops = len(paths[self.route_view_index]) - 1
            self.route_view_var.set(f"Маршрут {self.route_view_index + 1} з {len(paths)} ({hops} хопів)")

    def switch_route_view(self, step):
        # Цикл: усі -> маршрут 1 -> маршрут 2 -> ... -> усі
        group = self.find_single_pair_group()
        paths = group["paths"][group["pairs"][0]] if group else []
        if len(paths) < 2:
            self.set_status("Немає кількох маршрутів для перемикання (постав 'Маршрутів до одного вузла' > 1).")
            return
        options = [None] + list(range(len(paths)))
        current = options.index(self.route_view_index) if self.route_view_index in options else 0
        self.route_view_index = options[(current + step) % len(options)]
        if self.route_view_index is not None:
            self.log(f"  показано маршрут {self.route_view_index + 1}: {format_path(paths[self.route_view_index])}")
        self.redraw()

    def show_all_routes(self):
        self.route_view_index = None
        self.redraw()

    def clear_routes(self):
        self.route_groups.clear()
        self.pending_selection = None
        self.set_status("Маршрути очищено.")
        self.redraw()

    # ---------------- відмови ----------------

    def set_node_disabled(self, node, disabled):
        if disabled:
            self.disabled_nodes.add(node)
            self.log(f"*** Вузол {node} ВИМКНЕНО")
        else:
            self.disabled_nodes.discard(node)
            self.log(f"*** Вузол {node} УВІМКНЕНО")
        self.refresh_routes(recompute_all=not disabled)
        self.redraw()

    def read_failure_percent(self):
        try:
            return max(1, min(90, self.failure_percent_var.get()))
        except tk.TclError:
            return 10

    def disable_random_switches(self):
        alive_switches = [n for n in self.full_graph.nodes
                          if self.full_graph.nodes[n]["kind"] != NODE_HOST and n not in self.disabled_nodes]
        failures_count = max(1, int(self.read_failure_percent() / 100 * len(alive_switches)))
        failed_nodes = random.sample(alive_switches, min(failures_count, len(alive_switches)))
        self.disabled_nodes.update(failed_nodes)
        shown = ", ".join(failed_nodes[:12]) + (f" ... і ще {len(failed_nodes) - 12}" if len(failed_nodes) > 12 else "")
        self.log(f"*** Випадкова відмова комутаторів ({len(failed_nodes)}): {shown}")
        self.refresh_routes()
        self.redraw()

    def enable_all_nodes(self):
        self.disabled_nodes.clear()
        self.log("*** Усі вузли увімкнено")
        self.refresh_routes(recompute_all=True)
        self.redraw()

    def compare_levels(self):
        try:
            ports = self.read_config_from_fields().ports_per_switch
            failure_percent = max(0, min(90, self.compare_failures_var.get()))
            by_hosts = self.compare_by_hosts_var.get()
            target_hosts = max(8, self.compare_hosts_var.get())
        except tk.TclError:
            self.set_status("Перевір числа в полях порівняння.")
            return
        current = (self.full_graph, frozenset(self.disabled_nodes))   # рядок "*" з поточною мережею
        if by_hosts:
            title = f"Порівняння рівнів за кількістю хостів ~{target_hosts}"
            task = lambda: compare_by_host_count(target_hosts, failure_percent=failure_percent, current=current)
        else:
            title = f"Порівняння рівнів при k={ports}"
            task = lambda: compare_fat_tree_levels(ports, failure_percent=failure_percent, current=current)
        self.run_in_background(title, task, version=None)

    def read_latency(self):
        try:
            return max(1, self.switch_latency_var.get()), max(0, self.link_latency_var.get())
        except tk.TclError:
            return 300, 50

    def run_traffic_benchmark(self):
        switch_ns, link_ns = self.read_latency()
        try:
            runs = max(1, self.random_runs_var.get())
        except tk.TclError:
            runs = 5
        graph, disabled = self.full_graph, frozenset(self.disabled_nodes)
        self.run_in_background("Тест трафіку", lambda: traffic_benchmark(graph, disabled, switch_ns, link_ns, runs)[0],
                               version=self.topology_version)

    def open_sweep_dialog(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("Серія відмов")
        dialog.transient(self.root)
        fields = tk.Frame(dialog)
        fields.pack(padx=10, pady=8)

        percents_var = tk.StringVar(value="0, 5, 10, 20, 30")
        trials_var = tk.IntVar(value=5)
        scope_var = tk.StringVar(value=SCOPE_LABELS["all"])
        mode_labels = {"поточна топологія": "current", "2/3/4 рівні, те саме k": "same_k",
                       "2/3/4 рівні, приблизно стільки ж хостів": "same_hosts"}
        mode_var = tk.StringVar(value="поточна топологія")

        tk.Label(fields, text="Відсотки відмов (через кому):").grid(row=0, column=0, sticky="w")
        tk.Entry(fields, textvariable=percents_var, width=24).grid(row=0, column=1, padx=6, pady=2)
        tk.Label(fields, text="Повторів на кожен відсоток:").grid(row=1, column=0, sticky="w")
        tk.Spinbox(fields, from_=1, to=200, width=6, textvariable=trials_var).grid(row=1, column=1, sticky="w", padx=6)
        tk.Label(fields, text="Де вимикати комутатори:").grid(row=2, column=0, sticky="w")
        tk.OptionMenu(fields, scope_var, *SCOPE_LABELS.values()).grid(row=2, column=1, sticky="w", padx=6)
        tk.Label(fields, text="Які топології:").grid(row=3, column=0, sticky="w")
        tk.OptionMenu(fields, mode_var, *mode_labels).grid(row=3, column=1, sticky="w", padx=6)

        def run():
            try:
                percents = [max(0, min(95, int(float(item)))) for item in percents_var.get().replace(";", ",").split(",")
                            if item.strip()]
                trials = max(1, trials_var.get())
            except (ValueError, tk.TclError):
                messagebox.showerror("Серія відмов", "Перевір відсотки (числа через кому) і кількість повторів.", parent=dialog)
                return
            scope = next(key for key, label in SCOPE_LABELS.items() if label == scope_var.get())
            switch_ns, link_ns = self.read_latency()
            configs = sweep_configs(mode_labels[mode_var.get()], self.config, self.hosts_count)
            self.last_experiment_rows = []

            def task():
                text, rows = run_failure_sweeps(configs, percents, trials, scope, switch_ns, link_ns)
                self.last_experiment_rows = rows
                return text + "\n\n(Щоб зберегти всі повторення в CSV: 'Серія відмов...' -> 'Зберегти останній результат в CSV')"

            self.run_in_background(f"Серія відмов ({len(percents)} відсотків x {trials} повторів)", task, version=None)
            dialog.destroy()

        def save_last():
            if not self.last_experiment_rows:
                messagebox.showinfo("Серія відмов", "Ще немає результатів. Спершу запусти серію.", parent=dialog)
                return
            path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                                title="Зберегти результати серії", parent=dialog)
            if path:
                write_csv(path, self.last_experiment_rows)
                self.set_status(f"Результати збережено: {path}")

        buttons = tk.Frame(dialog)
        buttons.pack(pady=(0, 8))
        tk.Button(buttons, text="Запустити", command=run).pack(side=tk.LEFT, padx=4)
        tk.Button(buttons, text="Зберегти останній результат в CSV", command=save_last).pack(side=tk.LEFT, padx=4)
        tk.Button(buttons, text="Закрити", command=dialog.destroy).pack(side=tk.LEFT, padx=4)

    def show_current_metrics(self):
        suffix = f" (вимкнено вузлів: {len(self.disabled_nodes)})" if self.disabled_nodes else ""
        self.start_metrics_job(f"Метрики поточної мережі{suffix}", frozenset(self.disabled_nodes))

    def start_metrics_job(self, title, disabled_snapshot):
        graph = self.full_graph
        self.run_in_background(title, lambda: format_metrics(compute_topology_metrics(graph, disabled_snapshot)),
                               version=self.topology_version)

    def run_in_background(self, title, task, version):
        # Важкі розрахунки йдуть в окремому потоці, щоб вікно не зависало; результат потрапляє в журнал.
        # version - номер топології, для якої рахується (None = не залежить; застарілий результат відкидається)
        results = queue.Queue()

        def worker():
            try:
                results.put(task())
            except Exception as error:
                results.put(f"Помилка розрахунку: {error}")

        threading.Thread(target=worker, daemon=True).start()
        self.set_status(f"Рахую у фоні: {title}...")
        self.root.after(150, lambda: self.poll_background(title, results, version))

    def poll_background(self, title, results, version):
        try:
            text = results.get_nowait()
        except queue.Empty:
            self.root.after(150, lambda: self.poll_background(title, results, version))
            return
        if version is not None and version != self.topology_version:
            return   # за цей час побудовано іншу топологію
        self.log(f"=== {title} ===")
        self.log(text)
        self.log("")
        self.set_status(f"Готово: {title} (див. журнал).")

