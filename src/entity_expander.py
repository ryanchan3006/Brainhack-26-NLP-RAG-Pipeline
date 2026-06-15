"""Canonical entity expansion for BM25 query enhancement."""

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

class EntityExpander:
    """Expands queries with canonical entity names based on known variant mappings."""

    def __init__(self, canonical_path: Optional[Path] = None):
        self.canonical_entities: Dict[str, List[str]] = {}
        self._variant_to_canonical: Dict[str, str] = {}
        self._canonical_regex: Optional[re.Pattern] = None
        self._canonical_lookup: Dict[str, str] = {}

        if canonical_path and canonical_path.exists():
            try:
                with open(canonical_path, "r", encoding="utf-8") as f:
                    self.canonical_entities = json.load(f)
                
                # Build reverse lookup map
                for canonical, variants in self.canonical_entities.items():
                    for v in variants:
                        self._variant_to_canonical[v.lower()] = canonical
                        
                self._build_canonical_regex()
                logger.info(
                    f"Loaded {len(self.canonical_entities)} canonical entity groups "
                    f"({len(self._variant_to_canonical)} variant mappings)"
                )
            except Exception as e:
                logger.error(f"Failed to load canonical entities from {canonical_path}: {e}")
        else:
            if canonical_path:
                logger.info(f"Canonical entities file not found at {canonical_path}")

    def _build_canonical_regex(self) -> None:
        """Compile a single regex that matches any variant or canonical name.

        Sorts key by length descending to match longer entities first (e.g. 'Dr. Hiran Voss' before 'Voss').
        """
        lookup: Dict[str, str] = {}
        # Variants -> canonical
        for variant_lower, canonical in self._variant_to_canonical.items():
            if variant_lower:
                lookup[variant_lower] = canonical
        # Canonicals themselves -> canonicals (prevents redundant addition if already present)
        for canonical in self.canonical_entities:
            c_lower = canonical.lower()
            if c_lower not in lookup:
                lookup[c_lower] = canonical
                
        self._canonical_lookup = lookup
        if not lookup:
            self._canonical_regex = None
            return

        # Sort keys by length descending
        keys = sorted(lookup.keys(), key=len, reverse=True)
        self._canonical_regex = re.compile(
            "|".join(re.escape(k) for k in keys), re.IGNORECASE
        )

    def expand(self, query: str) -> str:
        """Append canonical entity names to the query if any variant matches."""
        if self._canonical_regex is None or not self._canonical_lookup:
            return query
            
        q_lower = query.lower()
        matches = self._canonical_regex.findall(q_lower)
        if not matches:
            return query
            
        additions: List[str] = []
        seen: set[str] = set()
        for m in matches:
            canonical = self._canonical_lookup.get(m.lower())
            if canonical is None or canonical in seen:
                continue
            seen.add(canonical)
            # Append if not already present in the query verbatim (case-insensitive)
            if canonical.lower() not in q_lower:
                additions.append(canonical)
                
        if additions:
            return query + " " + " ".join(additions)
        return query
