"""Data-bound lookup tools; signatures and docstrings are used as model schemas."""

import pandas as pd


class LookupTools:
    """Bind lookup functions to a dataframe without mutable module-level state."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def state_rows(self, uf: str) -> pd.DataFrame:
        return self.df[self.df["uf"].str.strip().str.upper() == uf.strip().upper()]

    def get_municipality_info(self, municipio: str, uf: str) -> list[dict]:
        """Look up the national NFS-e issuer status for exactly one Brazilian city.

        Use this function when asked whether a specific city or municipality uses or
        has adopted the national issuer. Do not use it for state-wide statistics.

        Args:
            municipio: Name of one city or municipality, for example Campinas.
            uf: Two-letter Brazilian state abbreviation, for example SP.
        """
        state = self.state_rows(uf)
        matches = state[state["municipio"].str.strip().str.casefold() == municipio.strip().casefold()]
        return matches.to_dict(orient="records")

    def get_state_statistics(self, uf: str) -> dict:
        """Get NFS-e adoption statistics for all municipalities in one state.

        Use only for state-wide counts, totals, or adoption percentages, never for
        a question about one specific city.

        Args:
            uf: Two-letter Brazilian state abbreviation, for example SP.
        """
        state = self.state_rows(uf)
        if state.empty:
            return {"error": "Invalid state abbreviation"}
        status = state["emissor_nacional"]
        total = len(state)
        adopted = int(status.eq("sim").sum())
        return {
            "uf": uf.strip().upper(),
            "total_municipalities": total,
            "adopted": adopted,
            "not_adopted": int(status.eq("nao").sum()),
            "unknown": int(status.isna().sum()),
            "adoption_rate": round(100 * adopted / total, 2),
        }

    def list_municipalities(self, uf: str, emissor_nacional: str) -> list[str]:
        """List cities in a state filtered by national NFS-e issuer status.

        Args:
            uf: Two-letter Brazilian state abbreviation, for example SP.
            emissor_nacional: Availability status: sim for adopted or nao for not adopted.
        """
        state = self.state_rows(uf)
        return state.loc[
            state["emissor_nacional"].eq(emissor_nacional.strip().lower()), "municipio"
        ].tolist()

    @property
    def registry(self) -> dict:
        return {fn.__name__: fn for fn in (
            self.get_municipality_info, self.get_state_statistics, self.list_municipalities
        )}
