import ast
import json
import math
import re
from collections import Counter
from pathlib import Path

try:
    from .text_indexer import TextIndexer, read_saved_index
except ImportError:
    from text_indexer import TextIndexer, read_saved_index


class QuerySearchEngine:
    # setup search state and file paths
    def __init__(self, root_dir=Path(".")):
        self.root_dir = Path(root_dir)

        self.vectors_file = self.root_dir / "documentVectors.txt"
        self.order_file = self.root_dir / "doc_order.txt"

        self.term_map = {}
        self.doc_names = {}
        self.doc_count = 0
        self.stop_words = set()

        self.result_docs = []
        self.result_scores = []
        self._doc_vector_map = None

        self.cleaner = TextIndexer(root_dir=self.root_dir)

    # load index metadata and postings
    def load_index(self):
        self.term_map, meta = read_saved_index(self.root_dir)
        self.doc_names = {int(k): v for k, v in meta.get("doc_names", {}).items()}
        self.doc_count = int(meta.get("total_docs", 0))
        self.stop_words = set(meta.get("stopwords", []))
        self._doc_vector_map = None

        self.cleaner.stop_words = set(self.stop_words)

        if self.doc_count == 0:
            self.doc_count = len(self.doc_names)

    # extract scoring terms and candidate docs with same parsing used by run_query
    def _prepare_query_terms_and_candidates(self, lowered_query):
        if re.search(r"\bAND\b|\bOR\b|\bNOT\b|[()]", lowered_query, flags=re.IGNORECASE):
            score_terms = self._terms_for_scoring(lowered_query)
            candidate_docs = sorted(self._docs_for_boolean(lowered_query))
        elif '"' in lowered_query:
            score_terms = []
            phrase_parts = re.findall(r'"([^"]+)"', lowered_query)

            phrase_docs = None
            for piece in phrase_parts:
                score_terms.extend(self.cleaner.clean_text(piece))
                docs = self._docs_for_phrase(piece)
                phrase_docs = docs if phrase_docs is None else (phrase_docs & docs)

            leftover = re.sub(r'"[^"]+"', " ", lowered_query)
            leftover_terms = self.cleaner.clean_text(leftover)
            score_terms.extend(leftover_terms)
            leftover_docs = set(self.docs_union(leftover_terms))

            if phrase_docs is None:
                candidate_docs = sorted(leftover_docs)
            elif leftover_terms:
                candidate_docs = sorted(phrase_docs & leftover_docs)
            else:
                candidate_docs = sorted(phrase_docs)
        else:
            score_terms = self.cleaner.clean_text(lowered_query)
            candidate_docs = self.docs_union(score_terms)

        return score_terms, candidate_docs

    # read all vocabulary terms
    def get_vocabulary(self):
        return self.term_map

    # get docs for single term
    def docs_for_term(self, term):
        posting = self.term_map.get(term)
        if not posting:
            return []
        return sorted(posting.keys())

    # union docs for many terms
    def docs_union(self, token_list):
        merged = set()
        for token in token_list:
            posting = self.term_map.get(token)
            if posting:
                merged.update(posting.keys())
        return sorted(merged)

    # split boolean expression into tokens
    def _split_expression(self, expression):
        rule = r'"[^"]+"|\(|\)|\bAND\b|\bOR\b|\bNOT\b|[^\s()]+'
        return [m.group(0) for m in re.finditer(rule, expression, flags=re.IGNORECASE)]

    # convert expression tokens to postfix
    def _to_postfix(self, token_stream):
        weight = {"NOT": 3, "AND": 2, "OR": 1}
        right_side = {"NOT"}

        postfix = []
        stack = []

        for token in token_stream:
            upper = token.upper()
            if upper in weight:
                while stack and stack[-1] in weight:
                    head = stack[-1]
                    if (
                        (upper not in right_side and weight[upper] <= weight[head])
                        or (upper in right_side and weight[upper] < weight[head])
                    ):
                        postfix.append(stack.pop())
                    else:
                        break
                stack.append(upper)
            elif token == "(":
                stack.append(token)
            elif token == ")":
                while stack and stack[-1] != "(":
                    postfix.append(stack.pop())
                if stack and stack[-1] == "(":
                    stack.pop()
            else:
                postfix.append(token)

        while stack:
            item = stack.pop()
            if item not in {"(", ")"}:
                postfix.append(item)

        return postfix

    # find docs where a phrase appears by position
    def _docs_for_phrase(self, phrase_text):
        parts = self.cleaner.clean_text(phrase_text)
        if not parts:
            return set()

        lead = parts[0]
        if lead not in self.term_map:
            return set()

        candidates = set(self.term_map[lead].keys())
        for token in parts[1:]:
            if token not in self.term_map:
                return set()
            candidates &= set(self.term_map[token].keys())
            if not candidates:
                return set()

        matched = set()
        for doc_id in candidates:
            starts = set(self.term_map[lead][doc_id])
            for shift, token in enumerate(parts[1:], start=1):
                positions = set(self.term_map[token][doc_id])
                starts = {p for p in starts if (p + shift) in positions}
                if not starts:
                    break
            if starts:
                matched.add(doc_id)

        return matched

    # resolve docs for term or phrase operand
    def _docs_for_operand(self, operand):
        if len(operand) >= 2 and operand.startswith('"') and operand.endswith('"'):
            return self._docs_for_phrase(operand[1:-1])

        clean_terms = self.cleaner.clean_text(operand)
        hits = set()
        for term in clean_terms:
            posting = self.term_map.get(term)
            if posting:
                hits.update(posting.keys())
        return hits

    # evaluate boolean expression docs
    def _docs_for_boolean(self, expression):
        tokens = self._split_expression(expression)
        postfix = self._to_postfix(tokens)

        universe = set(self.doc_names.keys())
        stack = []

        for token in postfix:
            upper = token.upper()
            if upper == "NOT":
                right = stack.pop() if stack else set()
                stack.append(universe - right)
            elif upper in {"AND", "OR"}:
                right = stack.pop() if stack else set()
                left = stack.pop() if stack else set()
                if upper == "AND":
                    stack.append(left & right)
                else:
                    stack.append(left | right)
            else:
                stack.append(self._docs_for_operand(token))

        if not stack:
            return set()

        final_set = stack[0]
        for extra in stack[1:]:
            final_set |= extra
        return final_set

    # get terms used for scoring only
    def _terms_for_scoring(self, expression):
        tokens = self._split_expression(expression)
        result_terms = []
        skip_next = False

        for token in tokens:
            upper = token.upper()
            if upper in {"AND", "OR", "(", ")"}:
                continue
            if upper == "NOT":
                skip_next = True
                continue

            if not skip_next:
                if len(token) >= 2 and token.startswith('"') and token.endswith('"'):
                    result_terms.extend(self.cleaner.clean_text(token[1:-1]))
                else:
                    result_terms.extend(self.cleaner.clean_text(token))
            skip_next = False

        return result_terms

    # inverse document frequency for strict VSM weighting
    def _idf_value(self, df_value):
        if self.doc_count <= 0 or df_value <= 0:
            return 0.0
        return math.log10((self.doc_count - df_value + 0.5) / (df_value + 0.5))

    # create weighted query vector in vocabulary order
    def _query_vector(self, clean_terms):
        if self.doc_count <= 0:
            self.doc_count = max(1, len(self.doc_names))

        counts = Counter(clean_terms)
        vector = []

        temp_tfid = -1

        for term, posting in self.term_map.items():
            tf_value = counts.get(term, 0)
            df_value = len(posting)
            if df_value == 0:
                temp_tfid = 0
            else:
                idf_value = self._idf_value(df_value)
                temp_tfid = tf_value * idf_value
            vector.append(temp_tfid)

        return vector

    # parse one serialized vector line
    def _parse_vector_line(self, raw_line):
        line = raw_line.strip()
        if not line:
            return None

        try:
            parsed = json.loads(line)
        except Exception:
            try:
                parsed = ast.literal_eval(line)
            except Exception:
                return None

        if not isinstance(parsed, list):
            return None

        clean_values = []
        for value in parsed:
            try:
                clean_values.append(float(value))
            except Exception:
                clean_values.append(0.0)

        return clean_values

    # read vectors once and cache them by doc id
    def _load_vector_cache(self):
        if self._doc_vector_map is not None:
            return

        self._doc_vector_map = {}

        if not self.vectors_file.exists() or not self.order_file.exists():
            return

        ordered_doc_ids = []
        with self.order_file.open("r", encoding="utf-8", errors="ignore") as ord_handle:
            for raw_line in ord_handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    ordered_doc_ids.append(int(line))
                except Exception:
                    continue

        vectors = []
        with self.vectors_file.open("r", encoding="utf-8", errors="ignore") as vec_handle:
            for raw_line in vec_handle:
                parsed = self._parse_vector_line(raw_line)
                if parsed is not None:
                    vectors.append(parsed)

        for doc_id, vector in zip(ordered_doc_ids, vectors):
            self._doc_vector_map[int(doc_id)] = vector

    # collect vectors for candidate docs
    def _candidate_vectors(self, candidate_docs):
        vectors = []
        tracking = []

        self._load_vector_cache()
        if not self._doc_vector_map:
            return vectors, tracking

        for doc_id in candidate_docs:
            mapped = self._doc_vector_map.get(int(doc_id))
            if mapped is None:
                continue
            vectors.append(mapped)
            tracking.append(int(doc_id))

        return vectors, tracking

    # cosine similarity scores
    def _cosine_scores(self, query_vec, doc_vecs):
        if not doc_vecs:
            return []

        query_norm = math.sqrt(sum(v * v for v in query_vec))
        if query_norm == 0:
            return [0.0 for _ in doc_vecs]

        scores = []
        for doc_vec in doc_vecs:
            doc_norm = math.sqrt(sum(v * v for v in doc_vec))
            if doc_norm == 0:
                scores.append(0.0)
                continue

            dot_val = 0.0
            for d_val, q_val in zip(doc_vec, query_vec):
                dot_val += d_val * q_val
            scores.append(float(dot_val / (doc_norm * query_norm)))

        return scores

    # main query execution
    def run_query(self, text_query, alpha=0.005, top_k=20):
        lowered_query = text_query.lower().strip()
        self.result_docs = []
        self.result_scores = []

        if not lowered_query:
            return {
                "query": lowered_query,
                "normalized_terms": [],
                "ranked_docs": [],
                "scores": [],
                "threshold": 0.0,
                "alpha": alpha,
                "cost": {"postings_touched": 0, "candidate_docs": 0, "query_terms": 0},
            }

        phrasequery = ""
        complexquery = ""

        score_terms, candidate_docs = self._prepare_query_terms_and_candidates(lowered_query)

        query_vec = self._query_vector(score_terms)
        doc_vecs, tracked_docs = self._candidate_vectors(candidate_docs)
        score_list = self._cosine_scores(query_vec, doc_vecs)

        if score_list:
            threshold = max(0.0, float(alpha)) * 2.0 * max(score_list)
            pairs = [(int(doc_id), float(score)) for doc_id, score in zip(tracked_docs, score_list)]
            pairs.sort(key=lambda pair: (-pair[1], pair[0]))

            for doc_id, score in pairs:
                if score > 0 and score >= threshold:
                    self.result_docs.append(doc_id)
                    self.result_scores.append(score)

            if top_k and top_k > 0:
                self.result_docs = self.result_docs[:top_k]
                self.result_scores = self.result_scores[:top_k]
        else:
            threshold = 0.0

        touched = 0
        used = 0
        for term in set(score_terms):
            if term in self.term_map:
                touched += len(self.term_map[term])
                used += 1

        return {
            "query": lowered_query,
            "normalized_terms": score_terms,
            "ranked_docs": self.result_docs,
            "scores": self.result_scores,
            "threshold": threshold,
            "alpha": alpha,
            "cost": {
                "postings_touched": touched,
                "candidate_docs": len(candidate_docs),
                "query_terms": used,
            },
        }

    # save one response block to file
    def append_result(self, response, file_path="results_vsm.txt"):
        output_path = Path(file_path)
        if not output_path.is_absolute():
            output_path = self.root_dir / output_path

        with output_path.open("a", encoding="utf-8") as handle:
            handle.write(f"Query: {response['query']}\n")
            handle.write(f"Normalized Terms: {response['normalized_terms']}\n")
            handle.write(f"Ranked Docs: {response['ranked_docs']}\n")
            rounded = [round(score, 6) for score in response["scores"]]
            handle.write(f"Scores: {rounded}\n")
            cost = response["cost"]
            handle.write(
                "Cost: "
                f"postings_touched={cost['postings_touched']}, "
                f"candidate_docs={cost['candidate_docs']}, "
                f"query_terms={cost['query_terms']}\n\n"
            )
