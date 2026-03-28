import tkinter as tk
from tkinter import messagebox, ttk

from .config import AppConfig
from .core import IRSystem


class BooleanIRGui:
    def __init__(self, root: tk.Tk) -> None:
        # basic window setup
        self.root = root
        self.root.title("Boolean IR Model")
        self.root.geometry("820x560")

        self.config = AppConfig.load()
        self.system = self._make_system(self.config)

        self.query_var = tk.StringVar()
        self.mode_var = tk.StringVar(value="auto")

        # build ui and load index
        self._build_layout()
        self._safe_build(rebuild=False)

    def _build_layout(self) -> None:
        # main frame
        frame = ttk.Frame(self.root, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)

        title = ttk.Label(frame, text="Boolean IR", font=("Segoe UI", 12, "bold"))
        title.pack(anchor="w", pady=(0, 8))

        query_box = ttk.Frame(frame)
        query_box.pack(fill=tk.X, pady=(0, 8))

        ttk.Entry(query_box, textvariable=self.query_var).grid(row=0, column=0, sticky="ew")
        mode_combo = ttk.Combobox(
            query_box,
            textvariable=self.mode_var,
            values=["auto", "boolean", "phrase", "proximity"],
            state="readonly",
            width=12,
        )
        mode_combo.grid(row=0, column=1, padx=(8, 0))

        ttk.Button(query_box, text="Run Query", command=self._run_query).grid(row=0, column=2, padx=(8, 0))

        query_box.columnconfigure(0, weight=1)

        # quick action buttons
        actions = ttk.Frame(frame)
        actions.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(actions, text="Rebuild Index", command=lambda: self._safe_build(True)).pack(side=tk.LEFT)
        ttk.Button(actions, text="Evaluate Gold", command=self._evaluate_gold).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(actions, text="Export", command=self._export_text_files).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(actions, text="Clear", command=lambda: self.output.delete("1.0", tk.END)).pack(side=tk.LEFT, padx=(8, 0))

        # output panel
        output_box = ttk.Frame(frame)
        output_box.pack(fill=tk.BOTH, expand=True)

        self.output = tk.Text(output_box, wrap="word")
        self.output.pack(fill=tk.BOTH, expand=True, side=tk.LEFT)
        scroll = ttk.Scrollbar(output_box, command=self.output.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.output.configure(yscrollcommand=scroll.set)

        self.output.insert(tk.END, "Ready.\n")

    @staticmethod
    def _make_system(config: AppConfig) -> IRSystem:
        return IRSystem(
            docs_dir=config.docs_dir,
            stopwords_file=config.stopwords_file,
            index_file=config.index_file,
            dictionary_output_file=config.dictionary_output_file,
            postings_output_file=config.postings_output_file,
            use_stemming=config.use_stemming,
            enforce_max_three_terms=config.enforce_max_three_terms,
        )

    def _safe_build(self, rebuild: bool) -> None:
        # build or load indexes
        try:
            docs_count, terms_count = self.system.build_or_load(rebuild=rebuild)
            self._print(f"Index ready: documents={docs_count}, terms={terms_count}")
            d, p = self.system.export_dictionary_and_postings()
            self._print(f"Dictionary exported: {d}")
            self._print(f"Postings exported: {p}")
        except Exception as e:
            messagebox.showerror("Build Error", str(e))
            self._print(f"ERROR: {e}")

    def _run_query(self) -> None:
        # run query from input box
        query = self.query_var.get().strip()
        if not query:
            return

        mode = self.mode_var.get().strip() or "auto"
        try:
            result = self.system.query(query, mode)
            self._print(f"Query : {query}")
            self._print(f"Mode  : {mode}")
            self._print(f"Result: {self.system.format_set(result)}")
            self._print("-" * 70)
        except Exception as e:
            self._print(f"Query : {query}")
            self._print(f"ERROR : {e}")
            self._print("-" * 70)

    def _evaluate_gold(self) -> None:
        # compare with gold set
        try:
            self.system.build_or_load(rebuild=False)
            report = self.system.evaluate_gold(self.config.gold_file)
            self._print(report)
            self._print("-" * 70)
        except Exception as e:
            self._print(f"ERROR: {e}")

    def _export_text_files(self) -> None:
        # export dictionary and postings
        try:
            self.system.build_or_load(rebuild=False)
            d, p = self.system.export_dictionary_and_postings()
            self._print(f"Dictionary exported: {d}")
            self._print(f"Postings exported: {p}")
        except Exception as e:
            self._print(f"ERROR: {e}")

    def _print(self, text: str) -> None:
        self.output.insert(tk.END, text + "\n")
        self.output.see(tk.END)


def run_gui() -> None:
    # start app
    root = tk.Tk()
    BooleanIRGui(root)
    root.mainloop()
