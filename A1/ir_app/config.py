import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict


@dataclass
class AppConfig:
    docs_dir: str = "Trump Speechs"
    stopwords_file: str = "Stopword-List.txt"
    index_file: str = "indexes.pkl"
    gold_file: str = "Querry List.txt"
    dictionary_output_file: str = "dictionary_list.txt"
    postings_output_file: str = "postings_list.txt"
    use_stemming: bool = True
    enforce_max_three_terms: bool = False

    @classmethod
    def load(cls, config_path: str = "config.json") -> "AppConfig":
        p = Path(config_path)
        if not p.exists():
            cfg = cls()
            cfg.save(config_path)
            return cfg

        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        defaults: Dict[str, Any] = asdict(cls())
        filtered = {k: v for k, v in data.items() if k in defaults}
        defaults.update(filtered)
        return cls(**defaults)

    def save(self, config_path: str = "config.json") -> None:
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
