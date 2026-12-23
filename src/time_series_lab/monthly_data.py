"""Realizations and publication vintages for an ordered monthly input snapshot."""

from collections.abc import Iterator, Mapping, Sequence

import pandas as pd

from .contracts import TimeSeries, ValidationError
from .monthly_workflow import KnownVintage, _is_month_end


class MonthlyData:
    """Split realized inputs at the first forecast cutoff and date each closing."""

    def __init__(
        self,
        realized: pd.DataFrame | Mapping[str, pd.Series],
        *,
        initial_cutoff,
        known: Sequence[str] = (),
        vintages: pd.DataFrame | Sequence[KnownVintage] = (),
    ):
        if isinstance(realized, Mapping):
            if any(not isinstance(series, pd.Series) for series in realized.values()):
                raise ValidationError("realized exige um DataFrame ou um dicionário de pd.Series")
            realized = pd.DataFrame(realized)
        if not isinstance(realized, pd.DataFrame) or not len(realized.index):
            raise ValidationError("informe uma tabela mensal de realizados")
        if (not realized.columns.is_unique
                or any(not isinstance(name, str) or not name.strip() for name in realized.columns)):
            raise ValidationError("as colunas de realizados exigem nomes únicos e não vazios")
        known = (known,) if isinstance(known, str) else tuple(known)
        if len(set(known)) != len(known) or set(known) - set(realized.columns):
            raise ValidationError("known deve listar colunas distintas da tabela de realizados")
        predicted = tuple(name for name in realized.columns if name not in known)
        if not predicted:
            raise ValidationError("informe pelo menos uma entrada prevista")

        try:
            dates = pd.DatetimeIndex(realized.index)
            cutoff = pd.Timestamp(initial_cutoff)
            frame = realized.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValidationError("realizados exigem datas e valores numéricos válidos") from exc
        if dates.tz is None:
            dates = dates.tz_localize("UTC")
        cutoff = cutoff.tz_localize(dates.tz) if cutoff.tz is None else cutoff.tz_convert(dates.tz)
        if (not _is_month_end(cutoff) or cutoff not in dates or not dates.is_unique
                or any(not _is_month_end(month) for month in dates)):
            raise ValidationError("use fins de mês únicos e um corte inicial presente nos realizados")
        frame.index = dates
        frame = frame.sort_index()
        for name in frame:
            values = frame[name].dropna()
            if values.empty or values.index[0] > cutoff or values.index[-1] != frame.index[-1]:
                raise ValidationError(f"{name} deve ter dados no corte inicial e até o último mês")
            TimeSeries(name, values.index, values.to_numpy(), "ME")

        if isinstance(vintages, pd.DataFrame):
            columns = ["input_name", "target", "as_of", "value"]
            if not vintages.columns.is_unique or not set(columns).issubset(vintages.columns):
                raise ValidationError("vintages exige as colunas input_name, target, as_of e value")
            vintages = tuple(KnownVintage(*row) for row in vintages[columns].itertuples(index=False, name=None))
        else:
            vintages = tuple(vintages)
            if any(not isinstance(vintage, KnownVintage) for vintage in vintages):
                raise ValidationError("informe KnownVintage ou uma tabela de vintages")
        if any(v.input_name not in known or str(v.target.tz) != str(dates.tz) for v in vintages):
            raise ValidationError("vintages exigem uma entrada conhecida e alvos no fuso dos realizados")

        self._frame = frame
        self._initial_cutoff = cutoff
        self._predicted = predicted
        self._known = known
        self._vintages = tuple(sorted(vintages, key=lambda v: v.as_of))

    @property
    def initial_cutoff(self) -> pd.Timestamp:
        return self._initial_cutoff

    def initial_inputs(self) -> dict:
        """Keyword arguments for `start_workflow` at the initial cutoff."""
        initial = self._frame.loc[:self.initial_cutoff]
        return {
            "histories": {name: initial[name].dropna() for name in self._predicted},
            "known_actuals": {name: initial[name].dropna() for name in self._known},
            "vintages": tuple(v for v in self._vintages if v.as_of <= self.initial_cutoff),
        }

    def manifest(self) -> dict:
        """Metadata for monitoring ingestion without logging the observations."""
        return {
            "first_month": self._frame.index[0],
            "last_month": self._frame.index[-1],
            "initial_cutoff": self.initial_cutoff,
            "months": len(self._frame),
            "columns": [
                {"input": name, "mode": "known" if name in self._known else "forecast",
                 "observations": int(series.count()), "start": series.first_valid_index(),
                 "end": series.last_valid_index()} for name, series in self._frame.items()
            ],
            "vintages": len(self._vintages),
        }

    def iter_closings(self) -> Iterator[dict]:
        """Keyword arguments for `close_month`, in calendar order."""
        next_vintage = iter(v for v in self._vintages if v.as_of > self.initial_cutoff)
        vintage = next(next_vintage, None)
        for month, row in self._frame.loc[self._frame.index > self.initial_cutoff].iterrows():
            available = []
            while vintage is not None and vintage.as_of <= month:
                available.append(vintage)
                vintage = next(next_vintage, None)
            yield {
                "month": month,
                "actuals": {name: float(row[name]) for name in self._predicted},
                "known_actuals": {name: float(row[name]) for name in self._known},
                "vintages": tuple(available),
            }
