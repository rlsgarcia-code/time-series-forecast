"""Execute na raiz do projeto com python -m examples.fluxo_mensal."""

from pathlib import Path

from time_series_lab import BacktestConfig, MonthlyWorkflow, open_engine

from examples.dados_mensais import arvore, dados, formulas


def main():
    destino = Path("saida_lab")
    destino.mkdir(parents=True, exist_ok=True)
    painel = destino / "backtest.html"
    workflow_id = "exemplo-mensal"
    with open_engine(destino / "forecast.sqlite3") as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        fechamentos, relatorio = app.sync_and_report(
            workflow_id,
            arvore,
            dados,
            # Para uma demonstração rápida, compare os candidatos a cada seis meses.
            backtest=BacktestConfig(30, horizon=24, step=6),
            monthly_start="2025-01-31",
            monthly_horizon=48,
            calendar_window=("2027-01", "2027-12"),
        )
        relatorio.to_html(painel)
        print("Publicação no último corte:", app.get_publication(workflow_id)["status"])
        print(f"Novos fechamentos: {len(fechamentos)}")
        for recibo in fechamentos:
            print(recibo["month"].date(), recibo["publication"]["status"])
        mensal = relatorio.monthly_view
        if mensal is not None:
            print(f"Cortes calculados: {mensal.computed_cuts} · reutilizados: {mensal.reused_cuts}")
            for corte in mensal.events.itertuples():
                if corte.status != "published":
                    print(corte.cutoff.date(), corte.status, corte.failure)
        print(f"Painel: {painel.resolve()}")


if __name__ == "__main__":
    main()
