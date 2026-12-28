"""Data-bound lookup tools; signatures and docstrings are used as model schemas."""

from typing import Literal
import unicodedata

import pandas as pd

Region = Literal["Norte", "Nordeste", "Centro-Oeste", "Sudeste", "Sul"]
RegionOrNational = Literal["Norte", "Nordeste", "Centro-Oeste", "Sudeste", "Sul", "Brasil"]
FilterCriterion = Literal[
    "emissor_nacional", "padrao_emissao_rfb", "aderente_man", "encontrado_na_api"
]
MetricCriterion = Literal["emissor_nacional", "padrao_emissao_rfb", "aderente_man"]
YesNo = Literal["sim", "nao"]
RankOrder = Literal["maior", "menor"]

_VALID_FILTER_CRITERIA = frozenset(
    {"emissor_nacional", "padrao_emissao_rfb", "aderente_man", "encontrado_na_api"}
)
_VALID_METRIC_CRITERIA = frozenset(
    {"emissor_nacional", "padrao_emissao_rfb", "aderente_man"}
)
_VALID_YES_NO = frozenset({"sim", "nao"})
_NATIONAL_ALIASES = frozenset({"", "brasil", "brazil", "nacional", "todos", "all"})
_REGION_CANONICAL = {
    "norte": "Norte",
    "nordeste": "Nordeste",
    "centro-oeste": "Centro-Oeste",
    "centro oeste": "Centro-Oeste",
    "sudeste": "Sudeste",
    "sul": "Sul",
}


def collapse_name(text: str) -> str:
    """Fold case and collapse/trim whitespace, keeping diacritics intact."""
    return " ".join(unicodedata.normalize("NFC", str(text)).split()).casefold()


def normalize_name(text: str) -> str:
    """Like :func:`collapse_name`, but also strips diacritics via NFD decomposition."""
    decomposed = unicodedata.normalize("NFD", str(text))
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return collapse_name(stripped)


def _normalize_region(regiao: str | None) -> str | None:
    """Return canonical region name, 'Brasil' for national scope, or None if invalid."""
    if regiao is None:
        return "Brasil"
    key = normalize_name(regiao)
    if key in _NATIONAL_ALIASES:
        return "Brasil"
    return _REGION_CANONICAL.get(key)


def _to_records(frame: pd.DataFrame) -> list[dict]:
    """Convert dataframe rows to plain JSON-friendly dicts with None for missing values."""
    records = []
    for row in frame.to_dict(orient="records"):
        clean = {}
        for key, value in row.items():
            if pd.isna(value):
                clean[key] = None
            elif hasattr(value, "item"):
                clean[key] = value.item()
            else:
                clean[key] = value
        records.append(clean)
    return records


def _column_summary(frame: pd.DataFrame, column: str) -> dict:
    """Compute sim/nao/unknown counts and adoption percentage for one status column."""
    total = len(frame)
    if column not in frame.columns:
        return {"sim": 0, "nao": 0, "unknown": total, "rate": 0.0}
    series = frame[column].map(lambda v: v.strip().lower() if isinstance(v, str) else v)
    sim = int(series.eq("sim").sum())
    nao = int(series.eq("nao").sum())
    unknown = int(series.isna().sum())
    return {
        "sim": sim,
        "nao": nao,
        "unknown": unknown,
        "rate": round(100 * sim / total, 2) if total else 0.0,
    }


def _match_municipality_rows(frame: pd.DataFrame, municipio: str) -> pd.DataFrame:
    """Match city names strictly first, then fall back to accent-insensitive matching."""
    names = frame["municipio"].astype(str)
    matches = frame[names.map(collapse_name) == collapse_name(municipio)]
    if matches.empty:
        matches = frame[names.map(normalize_name) == normalize_name(municipio)]
    return matches


class LookupTools:
    """Bind lookup functions to a dataframe without mutable module-level state."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def state_rows(self, uf: str) -> pd.DataFrame:
        return self.df[self.df["uf"].str.strip().str.upper() == uf.strip().upper()]

    def _region_rows(self, canonical_region: str) -> pd.DataFrame:
        if canonical_region == "Brasil":
            return self.df
        if "regiao" not in self.df.columns:
            return self.df.iloc[:0]
        target = normalize_name(canonical_region)
        return self.df[self.df["regiao"].astype(str).map(normalize_name) == target]

    def _statistics_payload(self, subset: pd.DataFrame) -> dict:
        emissor = _column_summary(subset, "emissor_nacional")
        return {
            "total_municipalities": len(subset),
            "adopted": emissor["sim"],
            "not_adopted": emissor["nao"],
            "unknown": emissor["unknown"],
            "adoption_rate": emissor["rate"],
            "padrao_emissao_rfb": _column_summary(subset, "padrao_emissao_rfb"),
            "aderente_man": _column_summary(subset, "aderente_man"),
        }

    def get_municipality_info(self, municipio: str, uf: str) -> list[dict]:
        """Get NFS-e details for one city and state.

        Args:
            municipio: City name.
            uf: Two-letter UF.
        """
        # Strict match first (case/whitespace only) so accent-distinct names never
        # collide; fall back to accent-insensitive matching to recover drift such as
        # "Sao  Paulo" -> "São Paulo". Evaluation exact-match scores the parsed call
        # arguments, not this lookup, so it stays strict regardless.
        state = self.state_rows(uf)
        return _to_records(_match_municipality_rows(state, municipio))

    def get_municipality_by_ibge(self, codigo_ibge: str) -> list[dict]:
        """Get NFS-e details by 7-digit IBGE code.

        Args:
            codigo_ibge: 7-digit IBGE code.
        """
        if "codigo_ibge" not in self.df.columns:
            return []
        code = str(codigo_ibge).strip()
        if not code:
            return []
        matches = self.df[self.df["codigo_ibge"].astype(str).str.strip() == code]
        return _to_records(matches)

    def search_municipality(self, municipio: str) -> list[dict]:
        """Search a city across all states without UF.

        Args:
            municipio: City name.
        """
        matches = _match_municipality_rows(self.df, municipio)
        if matches.empty:
            return []
        sort_cols = [c for c in ("uf", "municipio", "codigo_ibge") if c in matches.columns]
        if sort_cols:
            matches = matches.sort_values(sort_cols, kind="mergesort")
        return _to_records(matches)

    def get_state_statistics(self, uf: str) -> dict:
        """Get NFS-e adoption stats for one state.

        Args:
            uf: Two-letter UF.
        """
        state = self.state_rows(uf)
        if state.empty:
            return {"error": "Invalid state abbreviation"}
        result = {"uf": uf.strip().upper()}
        if "regiao" in state.columns:
            regions = state["regiao"].dropna().astype(str).str.strip().unique()
            if len(regions) == 1:
                result["regiao"] = regions[0]
        result.update(self._statistics_payload(state))
        return result

    def get_region_statistics(self, regiao: RegionOrNational = "Brasil") -> dict:
        """Get NFS-e stats for a region or Brazil.

        Args:
            regiao: Region or Brasil.
        """
        canonical = _normalize_region(regiao)
        if canonical is None:
            return {"error": "Invalid region"}
        subset = self._region_rows(canonical)
        if subset.empty:
            return {"error": "Invalid region"}
        states = sorted(subset["uf"].dropna().astype(str).str.strip().str.upper().unique())
        return {
            "regiao": canonical,
            "total_states": len(states),
            "states": states,
            **self._statistics_payload(subset),
        }

    def list_municipalities(
        self,
        uf: str,
        criterio: FilterCriterion = "emissor_nacional",
        valor: YesNo = "sim",
    ) -> list[str]:
        """List cities in a state by NFS-e status.

        Args:
            uf: Two-letter UF.
            criterio: Status column.
            valor: Filter value.
        """
        col = str(criterio).strip().lower()
        val = str(valor).strip().lower()
        if col not in _VALID_FILTER_CRITERIA or val not in _VALID_YES_NO:
            return []
        if col not in self.df.columns:
            return []
        state = self.state_rows(uf)
        series = state[col].map(lambda v: v.strip().lower() if isinstance(v, str) else v)
        return state.loc[series.eq(val), "municipio"].tolist()

    def rank_states(
        self,
        criterio: MetricCriterion = "emissor_nacional",
        ordem: RankOrder = "maior",
        limite: int = 5,
        regiao: Region | None = None,
    ) -> list[dict]:
        """Rank states by NFS-e adoption rate.

        Args:
            criterio: Metric column.
            ordem: Sort order.
            limite: Max states.
            regiao: Optional region.
        """
        col = str(criterio).strip().lower()
        direction = normalize_name(ordem)
        if col not in _VALID_METRIC_CRITERIA or direction not in ("maior", "menor"):
            return []
        if isinstance(limite, bool):
            return []
        try:
            limit = int(limite)
        except (TypeError, ValueError):
            return []
        if limit < 1:
            return []

        canonical_region = _normalize_region(regiao)
        if canonical_region is None:
            return []
        subset = self._region_rows(canonical_region)
        if subset.empty:
            return []

        rows = []
        for uf in sorted(subset["uf"].dropna().astype(str).str.strip().str.upper().unique()):
            state = subset[subset["uf"].str.strip().str.upper() == uf]
            stats = _column_summary(state, col)
            entry = {
                "uf": uf,
                "criterio": col,
                "total_municipalities": len(state),
                **stats,
            }
            if "regiao" in state.columns:
                regions = state["regiao"].dropna().astype(str).str.strip().unique()
                if len(regions) == 1:
                    entry["regiao"] = regions[0]
            rows.append(entry)

        if direction == "maior":
            rows.sort(key=lambda r: (-r["rate"], -r["sim"], r["uf"]))
        else:
            rows.sort(key=lambda r: (r["rate"], r["sim"], r["uf"]))

        ranked = []
        for idx, entry in enumerate(rows[:limit], 1):
            ranked.append({"rank": idx, **entry})
        return ranked

    def list_capitals(
        self,
        regiao: Region | None = None,
        criterio: MetricCriterion | None = None,
        valor: YesNo | None = None,
    ) -> list[dict]:
        """List state capitals with NFS-e details.

        Args:
            regiao: Optional region.
            criterio: Optional metric.
            valor: Optional value.
        """
        if "capital" not in self.df.columns:
            return []
        capitals = self.df[
            self.df["capital"].map(lambda v: v.strip().lower() if isinstance(v, str) else v).eq("sim")
        ]
        if regiao is not None:
            canonical_region = _normalize_region(regiao)
            if canonical_region is None:
                return []
            if canonical_region != "Brasil":
                if "regiao" not in capitals.columns:
                    return []
                target = normalize_name(canonical_region)
                capitals = capitals[capitals["regiao"].astype(str).map(normalize_name) == target]

        if criterio is not None or valor is not None:
            col = "emissor_nacional" if criterio is None else str(criterio).strip().lower()
            val = "sim" if valor is None else str(valor).strip().lower()
            if col not in _VALID_METRIC_CRITERIA or val not in _VALID_YES_NO:
                return []
            if col not in capitals.columns:
                return []
            series = capitals[col].map(lambda v: v.strip().lower() if isinstance(v, str) else v)
            capitals = capitals[series.eq(val)]

        if "uf" in capitals.columns:
            capitals = capitals.sort_values("uf", kind="mergesort")
        return _to_records(capitals)

    @property
    def registry(self) -> dict:
        return {fn.__name__: fn for fn in (
            self.get_municipality_info,
            self.get_municipality_by_ibge,
            self.search_municipality,
            self.get_state_statistics,
            self.get_region_statistics,
            self.list_municipalities,
            self.rank_states,
            self.list_capitals,
        )}
