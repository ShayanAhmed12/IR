import ast
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def _parse_serialized_value(raw_text):
    text = raw_text.strip()
    if not text:
        return None

    try:
        return json.loads(text)
    except Exception:
        try:
            return ast.literal_eval(text)
        except Exception:
            return None


def _read_serialized_records(file_path):
    records = []
    if not file_path.exists():
        return records

    buffer = []
    balance = 0

    with file_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            if not buffer:
                parsed = _parse_serialized_value(line)
                if parsed is not None:
                    records.append(parsed)
                    continue

            buffer.append(line)
            balance += line.count("[") + line.count("{")
            balance -= line.count("]") + line.count("}")

            if balance <= 0:
                joined = " ".join(buffer)
                parsed = _parse_serialized_value(joined)
                if parsed is not None:
                    records.append(parsed)
                buffer = []
                balance = 0

    if buffer:
        parsed = _parse_serialized_value(" ".join(buffer))
        if parsed is not None:
            records.append(parsed)

    return records


class TextIndexer:
    # setup file paths and storage
    def __init__(self, root_dir=Path("."), docs_folder="Trump Speechs", stop_file="Stopword-List.txt"):
        self.root_dir = Path(root_dir)
        self.docs_dir = self.root_dir / docs_folder
        self.stop_path = self.root_dir / stop_file

        self.term_map = {}
        self.stop_words = set()
        self.doc_map = {}

        self.doc_count = 0
        self.min_tf = 1
        self.min_df = 1

    # extract numeric id from speech file name
    def _doc_num(self, path_obj):
        match = re.search(r"(\d+)", path_obj.stem)
        return int(match.group(1)) if match else -1

    # read stop words from file
    def _read_stop_words(self):
        self.stop_words = set()
        if not self.stop_path.exists():
            return
        with self.stop_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                token = line.strip().lower()
                if token:
                    self.stop_words.add(token)

    # simple rule based lemmatization
    def _lemma(self, token):
        if len(token) <= 3:
            return token
        if token.endswith("ies") and len(token) > 4:
            return token[:-3] + "y"
        if token.endswith("ing") and len(token) > 5:
            return token[:-3]
        if token.endswith("ed") and len(token) > 4:
            return token[:-2]
        return token

    # preprocess text into normalized tokens
    def clean_text(self, text):
        lowered = re.sub(r"\s+", " ", text).lower()
        raw_tokens = re.findall(r"[a-zA-Z0-9']+", lowered)

        clean_tokens = []
        for token in raw_tokens:
            token = token.strip("'")
            if not token:
                continue
            token = self._lemma(token)
            if token in self.stop_words:
                continue
            if token.isalnum() and len(token) > 1:
                clean_tokens.append(token)

        return clean_tokens

    # build positional index with tf and df filtering
    def build_index(self, min_tf=1, min_df=1):
        self._read_stop_words()

        self.min_tf = max(1, int(min_tf))
        self.min_df = max(1, int(min_df))

        self.term_map = {}
        self.doc_map = {}

        tf_all = Counter()
        raw_postings = defaultdict(lambda: defaultdict(list))

        speech_files = sorted(self.docs_dir.glob("speech_*.txt"), key=self._doc_num)
        self.doc_count = len(speech_files)

        for speech_path in speech_files:
            doc_id = self._doc_num(speech_path)
            if doc_id < 0:
                continue

            self.doc_map[doc_id] = speech_path.name
            content = speech_path.read_text(encoding="utf-8", errors="ignore")
            tokens = self.clean_text(content)

            local_tf = Counter(tokens)
            for term, count in local_tf.items():
                tf_all[term] += count

            for pos, term in enumerate(tokens):
                raw_postings[term][doc_id].append(pos)

        for term in sorted(raw_postings.keys()):
            posting = dict(sorted(raw_postings[term].items(), key=lambda pair: pair[0]))
            df_value = len(posting)

            if tf_all[term] < self.min_tf or df_value < self.min_df:
                continue

            self.term_map[term] = posting

    # save index in assignment style files
    def save_index(self, terms_file="dictionary.txt", postings_file="postings.txt", meta_file="index_meta.json"):
        term_path = self.root_dir / terms_file
        post_path = self.root_dir / postings_file
        meta_path = self.root_dir / meta_file

        with term_path.open("w", encoding="utf-8") as term_handle, post_path.open("w", encoding="utf-8") as post_handle:
            for term, posting in self.term_map.items():
                term_handle.write(term + "\n")
                post_handle.write(json.dumps([posting], separators=(",", ":")) + "\n")

        payload = {
            "total_docs": self.doc_count,
            "min_tf": self.min_tf,
            "min_df": self.min_df,
            "doc_names": {str(k): v for k, v in self.doc_map.items()},
            "stopwords": sorted(self.stop_words),
        }
        meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# load saved index files into memory

def read_saved_index(root_dir=Path("."), terms_file="dictionary.txt", postings_file="postings.txt", meta_file="index_meta.json"):
    root_dir = Path(root_dir)

    term_path = root_dir / terms_file
    post_path = root_dir / postings_file
    meta_path = root_dir / meta_file

    term_map = {}
    meta = {
        "total_docs": 0,
        "min_tf": 1,
        "min_df": 1,
        "doc_names": {},
        "stopwords": [],
    }

    if term_path.exists() and post_path.exists():
        terms = []
        with term_path.open("r", encoding="utf-8", errors="ignore") as term_handle:
            for line in term_handle:
                term = line.strip()
                if term:
                    terms.append(term)

        serialized_postings = _read_serialized_records(post_path)

        for term, decoded in zip(terms, serialized_postings):
            posting = decoded[0] if isinstance(decoded, list) and decoded else decoded
            if not isinstance(posting, dict):
                continue

            normalized = {}
            for doc_id, positions in posting.items():
                try:
                    clean_doc_id = int(doc_id)
                except Exception:
                    continue

                if isinstance(positions, list):
                    clean_positions = []
                    for pos in positions:
                        try:
                            clean_positions.append(int(pos))
                        except Exception:
                            continue
                else:
                    clean_positions = []

                normalized[clean_doc_id] = clean_positions

            if normalized:
                term_map[term] = normalized

    if meta_path.exists():
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["total_docs"] = int(payload.get("total_docs", 0))
        meta["min_tf"] = int(payload.get("min_tf", 1))
        meta["min_df"] = int(payload.get("min_df", 1))
        meta["doc_names"] = {int(k): v for k, v in payload.get("doc_names", {}).items()}
        meta["stopwords"] = list(payload.get("stopwords", []))

    return term_map, meta
