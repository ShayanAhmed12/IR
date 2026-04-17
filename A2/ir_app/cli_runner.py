import argparse
import re
from pathlib import Path

try:
    from .gui_launcher import open_search_gui
    from .query_search_engine import QuerySearchEngine
    from .text_indexer import TextIndexer
    from .vector_space_builder import VectorSpaceBuilder
except ImportError:
    from gui_launcher import open_search_gui
    from query_search_engine import QuerySearchEngine
    from text_indexer import TextIndexer
    from vector_space_builder import VectorSpaceBuilder


# build index and vector files

def run_build(root_dir, docs_folder, stop_file, min_tf, min_df):
    indexer = TextIndexer(root_dir=root_dir, docs_folder=docs_folder, stop_file=stop_file)
    indexer.build_index(min_tf=min_tf, min_df=min_df)
    indexer.save_index()

    builder = VectorSpaceBuilder(root_dir=root_dir)
    builder.build_vectors()
    builder.save_vectors()


# load search engine with saved files

def load_search_engine(root_dir):
    engine = QuerySearchEngine(root_dir=root_dir)
    engine.load_index()
    return engine


# parse assignment query file format

def load_query_lines(root_dir, query_file):
    query_path = Path(query_file)
    if not query_path.is_absolute():
        query_path = Path(root_dir) / query_path

    loaded = []
    check = re.compile(r"^\s*query\s*[:=]\s*(.+)$", re.IGNORECASE)

    with query_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.lower().startswith("length"):
                continue
            if line.startswith("{") and line.endswith("}"):
                continue

            match = check.match(line)
            if not match:
                continue

            text = match.group(1).split("//")[0].strip()
            text = text.strip("\"'").strip()
            if text:
                loaded.append(text)

    return loaded


# print one response to terminal

def show_terminal_result(response, doc_names):
    rounded = [round(score, 6) for score in response["scores"]]

    print(f"Query: {response['query']}")
    print(f"Normalized Terms: {response['normalized_terms']}")
    print(f"Ranked Docs: {response['ranked_docs']}")
    print(f"Scores: {rounded}")
    print(f"Threshold(alpha={response['alpha']}): {response['threshold']:.6f}")
    print(
        "Cost: "
        f"postings_touched={response['cost']['postings_touched']}, "
        f"candidate_docs={response['cost']['candidate_docs']}, "
        f"query_terms={response['cost']['query_terms']}"
    )

    if response["ranked_docs"]:
        print("Top Matches")
        for doc_id, score in zip(response["ranked_docs"], response["scores"]):
            name = doc_names.get(doc_id, str(doc_id))
            print(f"  {name} id={doc_id} score={score:.6f}")
    else:
        print("Top Matches []")


# build command handler

def cmd_build(args):
    root_dir = Path(args.base_path)

    run_build(
        root_dir=root_dir,
        docs_folder=args.corpus,
        stop_file=args.stopwords,
        min_tf=args.min_tf,
        min_df=args.min_df,
    )

    engine = load_search_engine(root_dir)
    vocab = engine.get_vocabulary()

    posting_count = 0
    for posting in vocab.values():
        posting_count += len(posting)

    print("Index built")
    print(f"Stats docs={engine.doc_count} vocab={len(vocab)} postings={posting_count}")


# search command handler

def cmd_search(args):
    engine = load_search_engine(Path(args.base_path))
    response = engine.run_query(args.query, alpha=args.alpha, top_k=args.top_k)
    show_terminal_result(response, engine.doc_names)


# batch command handler

def cmd_batch(args):
    root_dir = Path(args.base_path)
    engine = load_search_engine(root_dir)

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = root_dir / output_path
    output_path.write_text("", encoding="utf-8")

    batch_queries = load_query_lines(root_dir, args.query_file)
    print(f"Parsed {len(batch_queries)} queries")

    for query in batch_queries:
        response = engine.run_query(query, alpha=args.alpha, top_k=args.top_k)
        show_terminal_result(response, engine.doc_names)
        engine.append_result(response, file_path=output_path)
        print("-" * 70)


# interactive command handler

def cmd_interactive(args):
    engine = load_search_engine(Path(args.base_path))

    alpha_value = args.alpha
    topk_value = args.top_k

    print("Interactive VSM search")
    print("Type exit to quit")
    print("Use :alpha value and :topk value to change settings")

    while True:
        text = input("vsm> ").strip()
        if not text:
            continue

        if text.lower() in {"exit", "quit"}:
            break

        if text.lower().startswith(":alpha"):
            parts = text.split()
            if len(parts) == 2:
                try:
                    alpha_value = float(parts[1])
                    print(f"alpha updated to {alpha_value}")
                except ValueError:
                    print("invalid alpha")
            else:
                print("usage :alpha value")
            continue

        if text.lower().startswith(":topk"):
            parts = text.split()
            if len(parts) == 2:
                try:
                    topk_value = int(parts[1])
                    print(f"top k updated to {topk_value}")
                except ValueError:
                    print("invalid top k")
            else:
                print("usage :topk value")
            continue

        response = engine.run_query(text, alpha=alpha_value, top_k=topk_value)
        show_terminal_result(response, engine.doc_names)


# gui command handler

def cmd_gui(args):
    engine = load_search_engine(Path(args.base_path))
    open_search_gui(engine, alpha=args.alpha, top_k=args.top_k)


# command line parser

def make_parser():
    parser = argparse.ArgumentParser(description="Simple VSM app")
    sub = parser.add_subparsers(dest="command")

    def add_shared_flags(p):
        p.add_argument("--base-path", default=".", help="workspace path")
        p.add_argument("--corpus", default="Trump Speechs", help="corpus folder")
        p.add_argument("--stopwords", default="Stopword-List.txt", help="stop words file")

    build_cmd = sub.add_parser("build", help="build index and vectors")
    add_shared_flags(build_cmd)
    build_cmd.add_argument("--min-tf", type=int, default=1, help="minimum term frequency")
    build_cmd.add_argument("--min-df", type=int, default=1, help="minimum document frequency")
    build_cmd.set_defaults(handler=cmd_build)

    search_cmd = sub.add_parser("search", help="search one query")
    add_shared_flags(search_cmd)
    search_cmd.add_argument("--query", required=True, help="query text")
    search_cmd.add_argument("--alpha", type=float, default=0.005, help="alpha threshold")
    search_cmd.add_argument("--top-k", type=int, default=20, help="top k docs")
    search_cmd.set_defaults(handler=cmd_search)

    batch_cmd = sub.add_parser("batch", help="run all queries from file")
    add_shared_flags(batch_cmd)
    batch_cmd.add_argument("--query-file", default="Query List VSM.txt", help="query file")
    batch_cmd.add_argument("--alpha", type=float, default=0.005, help="alpha threshold")
    batch_cmd.add_argument("--top-k", type=int, default=20, help="top k docs")
    batch_cmd.add_argument("--output", default="results_vsm.txt", help="result output file")
    batch_cmd.set_defaults(handler=cmd_batch)

    shell_cmd = sub.add_parser("interactive", help="interactive mode")
    add_shared_flags(shell_cmd)
    shell_cmd.add_argument("--alpha", type=float, default=0.005, help="alpha threshold")
    shell_cmd.add_argument("--top-k", type=int, default=20, help="top k docs")
    shell_cmd.set_defaults(handler=cmd_interactive)

    gui_cmd = sub.add_parser("gui", help="open gui")
    add_shared_flags(gui_cmd)
    gui_cmd.add_argument("--alpha", type=float, default=0.005, help="alpha threshold")
    gui_cmd.add_argument("--top-k", type=int, default=20, help="top k docs")
    gui_cmd.set_defaults(handler=cmd_gui)

    return parser


# entry point

def run_cli():
    parser = make_parser()
    args = parser.parse_args()

    if not args.command:
        args = parser.parse_args(["interactive"])

    args.handler(args)


if __name__ == "__main__":
    run_cli()
