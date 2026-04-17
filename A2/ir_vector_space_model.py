import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT / "ir_app"

from ir_app.gui_launcher import open_search_gui
from ir_app.query_search_engine import QuerySearchEngine
from ir_app.text_indexer import TextIndexer
from ir_app.vector_space_builder import VectorSpaceBuilder


# check if all generated index files are present

def index_files_exist(base_path):
    needed = [
        "dictionary.txt",
        "postings.txt",
        "index_meta.json",
        "documentVectors.txt",
        "doc_order.txt",
    ]
    return all((base_path / name).exists() for name in needed)


# build index and vectors once when files are missing

def build_index(base_path, min_tf=1, min_df=1):
    indexer = TextIndexer(
        root_dir=base_path,
        docs_folder="Trump Speechs",
        stop_file="Stopword-List.txt",
    )
    indexer.build_index(min_tf=min_tf, min_df=min_df)
    indexer.save_index()

    builder = VectorSpaceBuilder(root_dir=base_path)
    builder.build_vectors()
    builder.save_vectors()


# load query object and open gui

def launch_gui(base_path, alpha=0.005, top_k=20):
    engine = QuerySearchEngine(root_dir=base_path)
    engine.load_index()
    open_search_gui(engine, alpha=alpha, top_k=top_k)


# parse optional settings from command line

def build_parser():
    parser = argparse.ArgumentParser(description="Run IR Vector Space Model GUI")
    parser.add_argument("--alpha", type=float, default=0.005, help="alpha threshold")
    parser.add_argument("--top-k", type=int, default=20, help="top k results")
    parser.add_argument("--min-tf", type=int, default=1, help="minimum term frequency")
    parser.add_argument("--min-df", type=int, default=1, help="minimum document frequency")
    return parser


# direct entry point

def main():
    args = build_parser().parse_args()

    if not APP_DIR.exists():
        raise FileNotFoundError(f"Expected app folder not found: {APP_DIR}")

    if not index_files_exist(ROOT):
        print("Index files not found building index now")
        build_index(ROOT, min_tf=args.min_tf, min_df=args.min_df)

    launch_gui(ROOT, alpha=args.alpha, top_k=args.top_k)


if __name__ == "__main__":
    main()
