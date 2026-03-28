import ast
import difflib
import pickle
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

from nltk.stem import PorterStemmer
from unidecode import unidecode


OPERATORS = {"AND", "OR", "NOT"}
PRECEDENCE = {"OR": 1, "AND": 2, "NOT": 3}


@dataclass
class TextPreprocessor:
    stopwords: Set[str]
    use_stemming: bool = True

    def __post_init__(self) -> None:
        # create stemmer once
        self.stemmer = PorterStemmer()

    @staticmethod
    def load_stopwords(stopwords_path: str) -> Set[str]:
        # load stopword list
        stopwords: Set[str] = set()
        with open(stopwords_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                word = line.strip().lower()
                if word:
                    stopwords.add(word)
        return stopwords

    @staticmethod
    def tokenize(text: str) -> List[str]:
        # keep apostrophes inside words
        return re.findall(r"[A-Za-z']+", unidecode(text))

    @staticmethod
    def tokenize_for_positions(text: str) -> List[str]:
        # keep numbers for distance counting
        return re.findall(r"[A-Za-z0-9']+", unidecode(text))

    def normalize_token(self, token: str) -> str:
        t = unidecode(token).lower().strip().strip("'")
        if t.endswith("_set"):
            t = t[:-4]
        if any(ch.isdigit() for ch in t):
            return ""
        if not t or t in self.stopwords:
            return ""
        if self.use_stemming:
            t = self.stemmer.stem(t)
        if t in self.stopwords:
            return ""
        return t

    def preprocess_text(self, text: str) -> List[str]:
        # normalize each token then drop empty
        return [
            n
            for n in (self.normalize_token(tok) for tok in self.tokenize(text))
            if n
        ]


class IRSystem:
    def __init__(
        self,
        docs_dir: str,
        stopwords_file: str,
        index_file: str,
        dictionary_output_file: str,
        postings_output_file: str,
        use_stemming: bool = True,
        enforce_max_three_terms: bool = False,
    ) -> None:
        self.docs_dir = docs_dir
        self.stopwords_file = stopwords_file
        self.index_file = index_file
        self.dictionary_output_file = dictionary_output_file
        self.postings_output_file = postings_output_file
        self.enforce_max_three_terms = enforce_max_three_terms
        self.preprocessor = TextPreprocessor(
            stopwords=TextPreprocessor.load_stopwords(stopwords_file),
            use_stemming=use_stemming,
        )

        self.inverted_index: Dict[str, Set[int]] = defaultdict(set)
        self.positional_index: Dict[str, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
        self.raw_stemmed_positions: Dict[str, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
        self.doc_paths: Dict[int, str] = {}
        self.all_docs: Set[int] = set()

    @staticmethod
    def _extract_doc_id(path: Path) -> int:
        m = re.search(r"speech_(\d+)\.txt$", path.name)
        if m:
            return int(m.group(1))
        return abs(hash(path.name))

    def build(self) -> Tuple[int, int]:
        # clear previous index data
        self.inverted_index = defaultdict(set)
        self.positional_index = defaultdict(lambda: defaultdict(list))
        self.raw_stemmed_positions = defaultdict(lambda: defaultdict(list))
        self.doc_paths = {}
        self.all_docs = set()

        docs_path = Path(self.docs_dir)
        if not docs_path.exists() or not docs_path.is_dir():
            raise FileNotFoundError(f"Documents folder not found: {self.docs_dir}")

        files = sorted(
            [f for f in docs_path.iterdir() if f.is_file() and f.suffix.lower() == ".txt"],
            key=self._extract_doc_id,
        )

        # index each document
        for file_path in files:
            doc_id = self._extract_doc_id(file_path)
            self.doc_paths[doc_id] = str(file_path)
            self.all_docs.add(doc_id)

            text = file_path.read_text(encoding="utf-8", errors="ignore")
            normalized_terms = self.preprocessor.preprocess_text(text)
            for pos, term in enumerate(normalized_terms):
                self.inverted_index[term].add(doc_id)
                self.positional_index[term][doc_id].append(pos)

            # keep raw positions for proximity queries
            raw_terms = self.preprocessor.tokenize_for_positions(text)
            for pos, term in enumerate(raw_terms):
                token = term.lower().strip("'")
                if not token:
                    continue
                normalized = self.preprocessor.stemmer.stem(token) if token.isalpha() else token
                self.raw_stemmed_positions[normalized][doc_id].append(pos)

        self.save_index()
        self.export_dictionary_and_postings()
        return len(self.all_docs), len(self.inverted_index)

    def save_index(self) -> None:
        # store index on disk
        payload = {
            "inverted": {t: sorted(docs) for t, docs in self.inverted_index.items()},
            "positional": {
                t: {doc_id: positions for doc_id, positions in posting.items()}
                for t, posting in self.positional_index.items()
            },
            "raw_stemmed": {
                t: {doc_id: positions for doc_id, positions in posting.items()}
                for t, posting in self.raw_stemmed_positions.items()
            },
            "doc_paths": self.doc_paths,
            "all_docs": sorted(self.all_docs),
        }
        with open(self.index_file, "wb") as f:
            pickle.dump(payload, f)

    def load_index(self) -> None:
        # load index from disk
        with open(self.index_file, "rb") as f:
            payload = pickle.load(f)

        inverted_payload = payload.get("inverted", payload.get("inverted_index", {}))
        positional_payload = payload.get("positional", payload.get("positional_index", {}))
        raw_payload = payload.get("raw_stemmed", payload.get("stemmed_raw_positional_index", {}))

        self.inverted_index = defaultdict(set)
        for term, docs in inverted_payload.items():
            self.inverted_index[term] = set(docs)

        self.positional_index = defaultdict(lambda: defaultdict(list))
        for term, postings in positional_payload.items():
            for doc_id, positions in postings.items():
                self.positional_index[term][int(doc_id)] = list(positions)

        self.raw_stemmed_positions = defaultdict(lambda: defaultdict(list))
        for term, postings in raw_payload.items():
            for doc_id, positions in postings.items():
                self.raw_stemmed_positions[term][int(doc_id)] = list(positions)

        self.doc_paths = {int(k): v for k, v in payload["doc_paths"].items()}
        self.all_docs = set(payload["all_docs"])

    def build_or_load(self, rebuild: bool = False) -> Tuple[int, int]:
        # rebuild when needed
        if rebuild or not Path(self.index_file).exists():
            return self.build()
        try:
            self.load_index()
        except Exception:
            # fallback for old or broken files
            return self.build()
        self.export_dictionary_and_postings()
        return len(self.all_docs), len(self.inverted_index)

    def export_dictionary_and_postings(self) -> Tuple[str, str]:
        # write dictionary list
        with open(self.dictionary_output_file, "w", encoding="utf-8") as f:
            for term in sorted(self.inverted_index.keys()):
                f.write(f"{term}\n")

        # write posting list
        with open(self.postings_output_file, "w", encoding="utf-8") as f:
            for term in sorted(self.inverted_index.keys()):
                docs = ", ".join(str(x) for x in sorted(self.inverted_index[term]))
                f.write(f"{term}: [{docs}]\n")

        return self.dictionary_output_file, self.postings_output_file

    def _tokenize_query(self, query: str) -> List[str]:
        pattern = r"\(|\)|\bAND\b|\bOR\b|\bNOT\b|[A-Za-z_]+"
        return re.findall(pattern, query, flags=re.IGNORECASE)

    @staticmethod
    def _is_term(token: str) -> bool:
        return token not in OPERATORS and token not in {"(", ")"}

    def _to_postfix(self, tokens: List[str]) -> List[str]:
        # convert infix to postfix
        out: List[str] = []
        stack: List[str] = []

        for token in tokens:
            if self._is_term(token):
                out.append(token)
            elif token in OPERATORS:
                while stack and stack[-1] in OPERATORS:
                    top = stack[-1]
                    if PRECEDENCE[top] > PRECEDENCE[token] or (
                        PRECEDENCE[top] == PRECEDENCE[token] and token != "NOT"
                    ):
                        out.append(stack.pop())
                    else:
                        break
                stack.append(token)
            elif token == "(":
                stack.append(token)
            elif token == ")":
                while stack and stack[-1] != "(":
                    out.append(stack.pop())
                if not stack:
                    raise ValueError("Mismatched parentheses")
                stack.pop()

        while stack:
            top = stack.pop()
            if top in {"(", ")"}:
                raise ValueError("Mismatched parentheses")
            out.append(top)

        return out

    def _normalize_boolean_tokens(self, query: str) -> List[str]:
        # clean tokens and add implicit and
        raw = self._tokenize_query(query)
        normalized: List[str] = []
        for tok in raw:
            upper = tok.upper()
            if upper in OPERATORS or tok in {"(", ")"}:
                normalized.append(upper if upper in OPERATORS else tok)
            else:
                n = self._resolve_query_term(tok)
                if n:
                    normalized.append(n)

        if not normalized:
            return normalized

        out: List[str] = [normalized[0]]
        for cur in normalized[1:]:
            prev = out[-1]
            prev_is_value = self._is_term(prev) or prev == ")"
            cur_is_value = self._is_term(cur) or cur in {"(", "NOT"}
            if prev_is_value and cur_is_value:
                out.append("AND")
            out.append(cur)
        return out

    def _resolve_query_term(self, token: str) -> str:
        # normalize input term
        n = self.preprocessor.normalize_token(token)
        if not n:
            return ""
        if n in self.inverted_index:
            return n

        # try closest known term
        candidates = difflib.get_close_matches(n, self.inverted_index.keys(), n=1, cutoff=0.85)
        if candidates:
            return candidates[0]
        return n

    @staticmethod
    def _count_terms(tokens: List[str]) -> int:
        return sum(1 for t in tokens if t not in OPERATORS and t not in {"(", ")"})

    def _eval_postfix(self, postfix: List[str]) -> Set[int]:
        # evaluate boolean expression
        stack: List[Set[int]] = []
        all_docs = set(self.all_docs)

        for token in postfix:
            if self._is_term(token):
                stack.append(set(self.inverted_index.get(token, set())))
            elif token == "NOT":
                if not stack:
                    raise ValueError("Invalid NOT query")
                stack.append(all_docs - stack.pop())
            else:
                if len(stack) < 2:
                    raise ValueError("Invalid Boolean query")
                b = stack.pop()
                a = stack.pop()
                stack.append(a & b if token == "AND" else a | b)

        if len(stack) != 1:
            raise ValueError("Invalid Boolean query")
        return stack[0]

    def query_boolean(self, query: str) -> Set[int]:
        # run boolean query
        tokens = self._normalize_boolean_tokens(query)
        if not tokens:
            return set()
        if self.enforce_max_three_terms and self._count_terms(tokens) > 3:
            raise ValueError("This mode allows at most 3 terms in a Boolean query.")
        postfix = self._to_postfix(tokens)
        return self._eval_postfix(postfix)

    def query_phrase(self, query: str) -> Set[int]:
        # run phrase query
        q = query.strip()
        if q.startswith('"') and q.endswith('"'):
            q = q[1:-1]

        terms = [self._resolve_query_term(t) for t in self.preprocessor.tokenize(q)]
        terms = [t for t in terms if t]
        if not terms:
            return set()
        if len(terms) == 1:
            return set(self.inverted_index.get(terms[0], set()))

        docs = set(self.inverted_index.get(terms[0], set()))
        for t in terms[1:]:
            docs &= set(self.inverted_index.get(t, set()))

        result: Set[int] = set()
        for doc_id in docs:
            starts = set(self.positional_index[terms[0]][doc_id])
            for offset, term in enumerate(terms[1:], start=1):
                positions = set(self.positional_index[term][doc_id])
                starts = {s for s in starts if s + offset in positions}
                if not starts:
                    break
            if starts:
                result.add(doc_id)
        return result

    def query_proximity(self, query: str) -> Set[int]:
        # run proximity query
        m = re.match(r"^\s*([A-Za-z]+)\s+([A-Za-z]+)\s*/\s*(\d+)\s*$", query)
        if not m:
            raise ValueError("Use format: term1 term2 /k")

        w1 = m.group(1).lower().strip("'")
        w2 = m.group(2).lower().strip("'")
        t1 = self.preprocessor.stemmer.stem(w1)
        t2 = self.preprocessor.stemmer.stem(w2)
        k = int(m.group(3))

        postings1 = self.raw_stemmed_positions.get(t1, {})
        postings2 = self.raw_stemmed_positions.get(t2, {})
        docs = set(postings1.keys()) & set(postings2.keys())

        result: Set[int] = set()
        for doc_id in docs:
            p1 = postings1[doc_id]
            p2 = postings2[doc_id]
            i = j = 0
            # use two pointers on positions
            while i < len(p1) and j < len(p2):
                gap = abs(p1[i] - p2[j]) - 1
                if gap == k:
                    result.add(doc_id)
                    break
                if p1[i] < p2[j]:
                    i += 1
                else:
                    j += 1
        return result

    def query(self, query: str, mode: str = "auto") -> Set[int]:
        if mode == "boolean":
            return self.query_boolean(query)
        if mode == "phrase":
            return self.query_phrase(query)
        if mode == "proximity":
            return self.query_proximity(query)

        # slash means proximity
        if "/" in query:
            return self.query_proximity(query)

        # plain multiword text means phrase mode
        raw_tokens = self._tokenize_query(query)
        has_boolean_ops = any(t.upper() in OPERATORS for t in raw_tokens)
        term_count = sum(1 for t in raw_tokens if t.upper() not in OPERATORS and t not in {"(", ")"})
        if not has_boolean_ops and term_count > 1:
            return self.query_phrase(query)

        # quoted text means phrase mode
        if query.strip().startswith('"') and query.strip().endswith('"'):
            return self.query_phrase(query)
        return self.query_boolean(query)

    def evaluate_gold(self, gold_file: str) -> str:
        with open(gold_file, "r", encoding="utf-8", errors="ignore") as f:
            lines = [line.rstrip("\n") for line in f]

        pairs: List[Tuple[str, Set[int]]] = []
        i = 0
        while i < len(lines):
            while i < len(lines) and not lines[i].strip():
                i += 1
            if i >= len(lines):
                break

            q = lines[i].strip()
            i += 1

            while i < len(lines) and not lines[i].strip():
                i += 1
            if i >= len(lines):
                break

            try:
                expected = {int(x) for x in ast.literal_eval(lines[i].strip())}
                pairs.append((q, expected))
            except Exception:
                pass
            i += 1

        if not pairs:
            return "No valid query/gold pairs found."

        # compare actual and expected for each query
        correct = 0
        out: List[str] = ["Evaluation Results", "=" * 80]
        for idx, (q, expected) in enumerate(pairs, start=1):
            try:
                actual = self.query(q, "auto")
                ok = actual == expected
            except Exception as e:
                out.append(f"[{idx}] {q}")
                out.append(f"    ERROR: {e}")
                continue

            if ok:
                correct += 1

            out.append(f"[{idx}] {q}")
            out.append(f"    Expected: {self.format_set(expected)}")
            out.append(f"    Actual  : {self.format_set(actual)}")
            out.append(f"    Match   : {'YES' if ok else 'NO'}")

        out.append("-" * 80)
    
        return "\n".join(out)

    @staticmethod
    def format_set(items: Iterable[int]) -> str:
        return "{" + ", ".join(str(x) for x in sorted(items)) + "}"
