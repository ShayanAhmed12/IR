import tkinter as tk

ui_card = None


# open simple gui and run text queries

def open_search_gui(search_engine, alpha=0.005, top_k=20):
    app = tk.Tk()
    app.title("Vector Space Model")
    app.geometry("900x600")
    app.configure(bg="#eef2f7")

    heading = tk.Label(app, text="VSM Search Demo", font=("Segoe UI", 20, "bold"), bg="#eef2f7", fg="#1f2937")
    heading.pack(anchor="w", padx=16, pady=(16, 8))

    panel = tk.Frame(app, bg="#ffffff", bd=1, relief="solid")
    panel.pack(fill="both", expand=True, padx=16, pady=(0, 16))

    global ui_card
    ui_card = panel

    query_text = tk.StringVar()
    alpha_text = tk.StringVar(value=str(alpha))
    topk_text = tk.StringVar(value=str(top_k))
    status_text = tk.StringVar(value="ready")

    tk.Label(panel, text="query", bg="#ffffff", fg="#111827", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w", padx=10, pady=(10, 2))
    query_box = tk.Entry(panel, textvariable=query_text, font=("Consolas", 12), width=60)
    query_box.grid(row=1, column=0, columnspan=4, sticky="ew", padx=10)

    tk.Label(panel, text="alpha", bg="#ffffff", fg="#111827", font=("Segoe UI", 10, "bold")).grid(row=0, column=4, sticky="w", padx=(0, 6), pady=(10, 2))
    tk.Entry(panel, textvariable=alpha_text, font=("Consolas", 11), width=8).grid(row=1, column=4, sticky="w", padx=(0, 6))

    tk.Label(panel, text="top k", bg="#ffffff", fg="#111827", font=("Segoe UI", 10, "bold")).grid(row=0, column=5, sticky="w", padx=(0, 6), pady=(10, 2))
    tk.Entry(panel, textvariable=topk_text, font=("Consolas", 11), width=8).grid(row=1, column=5, sticky="w", padx=(0, 6))

    output_box = tk.Text(panel, font=("Consolas", 11), bg="#f8fafc", fg="#0f172a", wrap="word")
    output_box.grid(row=3, column=0, columnspan=7, sticky="nsew", padx=10, pady=10)

    status_line = tk.Label(panel, textvariable=status_text, bg="#ffffff", fg="#334155", anchor="w", font=("Segoe UI", 10))
    status_line.grid(row=2, column=0, columnspan=7, sticky="ew", padx=10, pady=(8, 0))

    panel.grid_columnconfigure(0, weight=1)
    panel.grid_rowconfigure(3, weight=1)

    # render search response in output area
    def show_result(response):
        output_box.delete("1.0", tk.END)

        score_view = [round(score, 6) for score in response["scores"]]
        lines = [
            f"Query: {response['query']}",
            f"Normalized Terms: {response['normalized_terms']}",
            f"Ranked Docs: {response['ranked_docs']}",
            f"Scores: {score_view}",
            f"Threshold(alpha={response['alpha']}): {response['threshold']:.6f}",
            (
                "Cost: "
                f"postings_touched={response['cost']['postings_touched']}, "
                f"candidate_docs={response['cost']['candidate_docs']}, "
                f"query_terms={response['cost']['query_terms']}"
            ),
            "",
            "Top Matches",
        ]

        for doc_id, score in zip(response["ranked_docs"], response["scores"]):
            doc_name = search_engine.doc_names.get(doc_id, str(doc_id))
            lines.append(f"{doc_name} id={doc_id} score={score:.6f}")

        output_box.insert(tk.END, "\n".join(lines))

    # handle search click and enter key
    def run_search():
        text = query_text.get().strip()
        if not text:
            status_text.set("enter a query")
            return

        try:
            alpha_value = float(alpha_text.get().strip())
            topk_value = int(topk_text.get().strip())
        except ValueError:
            status_text.set("alpha or top k is invalid")
            return

        response = search_engine.run_query(text, alpha=alpha_value, top_k=topk_value)
        show_result(response)
        status_text.set(f"found {len(response['ranked_docs'])} results")

    tk.Button(panel, text="Search", command=run_search, bg="#0f766e", fg="#ffffff", font=("Segoe UI", 10, "bold"), relief="flat", padx=12, pady=4).grid(row=1, column=6, sticky="w")

    query_box.bind("<Return>", lambda _evt: run_search())
    query_box.focus_set()

    app.mainloop()
