import tkinter as tk

from app import FatTreeSimulatorApp
from topology import FatTreeConfig


def main():
    root = tk.Tk()
    # Параметри можна змінити у вікні або задати тут, наприклад FatTreeConfig(levels=4, ports_per_switch=4)
    FatTreeSimulatorApp(root, FatTreeConfig())
    root.mainloop()


if __name__ == "__main__":
    main()
