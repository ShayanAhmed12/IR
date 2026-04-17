import json
import math
from pathlib import Path

try:
    from .text_indexer import read_saved_index
except ImportError:
    from text_indexer import read_saved_index


class VectorSpaceBuilder:
    # setup storage for vectors
    def __init__(self, root_dir=Path(".")):
        self.root_dir = Path(root_dir)
        self.term_map = {}
        self.doc_ids = []
        self.term_order = []
        self.doc_vectors = {}
        self.doc_count = 0

    # load index before building vectors
    def _load_index(self):
        self.term_map, meta = read_saved_index(self.root_dir)
        self.doc_count = int(meta.get("total_docs", 0))

        self.term_order = list(self.term_map.keys())
        self.doc_ids = sorted(int(doc_id) for doc_id in meta.get("doc_names", {}).keys())

        if not self.doc_ids:
            found = set()
            for posting in self.term_map.values():
                for doc_id in posting.keys():
                    found.add(doc_id)
            self.doc_ids = sorted(found)
            if self.doc_count == 0:
                self.doc_count = len(self.doc_ids)

    # inverse document frequency used for tf-idf vectors
    def _idf_value(self, df_value):
        if self.doc_count <= 0 or df_value <= 0:
            return 0.0
        return math.log10((self.doc_count - df_value + 0.5) / (df_value + 0.5))

    # build tf idf vectors for all docs
    def build_vectors(self):
        self._load_index()
        self.doc_vectors = {}

        for doc_id in self.doc_ids:
            weights = []
            for term in self.term_order:
                posting = self.term_map[term]
                df_value = len(posting)
                if df_value == 0 or self.doc_count == 0:
                    weights.append(0.0)
                    continue

                tf_value = len(posting[doc_id]) if doc_id in posting else 0
                idf_value = self._idf_value(df_value)
                weights.append(tf_value * idf_value)

            self.doc_vectors[doc_id] = weights

    # save vectors in assignment style files
    def save_vectors(self, vectors_file="documentVectors.txt", order_file="doc_order.txt"):
        vectors_path = self.root_dir / vectors_file
        order_path = self.root_dir / order_file

        with vectors_path.open("w", encoding="utf-8") as vec_handle, order_path.open("w", encoding="utf-8") as ord_handle:
            for doc_id in self.doc_ids:
                ord_handle.write(str(doc_id) + "\n")
                vec_handle.write(json.dumps(self.doc_vectors.get(doc_id, []), separators=(",", ":")) + "\n")
