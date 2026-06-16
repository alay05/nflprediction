from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from nflprediction.paths import project_paths

app = typer.Typer(help="NFL prediction modeling CLI.")
data_app = typer.Typer(help="Data snapshot and curated warehouse commands.")
features_app = typer.Typer(help="Feature generation commands.")
models_app = typer.Typer(help="Model training commands.")
backtest_app = typer.Typer(help="Backtesting commands.")
player_stats_app = typer.Typer(help="Player stat projection commands.")
markets_app = typer.Typer(help="Market data commands.")
app.add_typer(data_app, name="data")
app.add_typer(features_app, name="features")
app.add_typer(models_app, name="models")
app.add_typer(backtest_app, name="backtest")
app.add_typer(player_stats_app, name="player-stats")
app.add_typer(markets_app, name="markets")


def _parse_season_range(value: str) -> list[int]:
    if ":" in value:
        start_text, end_text = value.split(":", 1)
        start = int(start_text)
        end = int(end_text)
        if end < start:
            raise typer.BadParameter("season range end must be >= start")
        return list(range(start, end + 1))
    return [int(value)]


@data_app.command("fetch")
def fetch_data(
    seasons: Annotated[
        str,
        typer.Option(help="Season or inclusive range, e.g. 2010:2025"),
    ] = "2010:2025",
    root: Annotated[Path | None, typer.Option(help="Project root override")] = None,
) -> None:
    from nflprediction.data.fetch import fetch_nflverse_core

    paths = project_paths(root)
    manifest = fetch_nflverse_core(paths=paths, seasons=_parse_season_range(seasons))
    typer.echo(f"Wrote manifest: {manifest}")


@data_app.command("build-curated")
def build_curated(
    root: Annotated[Path | None, typer.Option(help="Project root override")] = None,
) -> None:
    from nflprediction.data.curate import build_curated_tables

    outputs = build_curated_tables(project_paths(root))
    for name, path in outputs.items():
        typer.echo(f"{name}: {path}")


@features_app.command("build")
def build_features(
    target: Annotated[str, typer.Option(help="Prediction target")] = "home_win",
    root: Annotated[Path | None, typer.Option(help="Project root override")] = None,
) -> None:
    from nflprediction.features.pregame import build_training_games

    output = build_training_games(project_paths(root), target=target)
    typer.echo(f"Wrote features: {output}")


@features_app.command("build-player-receiving")
def build_player_receiving_features(
    root: Annotated[Path | None, typer.Option(help="Project root override")] = None,
) -> None:
    from nflprediction.features.player_receiving import build_player_receiving_games

    output = build_player_receiving_games(project_paths(root))
    typer.echo(f"Wrote player receiving features: {output}")


@models_app.command("train")
def train_model(
    model: Annotated[str, typer.Option(help="Model family: logistic or histgb")] = "logistic",
    start_season: Annotated[int, typer.Option(help="First validation season")] = 2018,
    end_season: Annotated[int, typer.Option(help="Last validation season")] = 2025,
    root: Annotated[Path | None, typer.Option(help="Project root override")] = None,
) -> None:
    from nflprediction.models.train import train_and_evaluate

    report = train_and_evaluate(
        paths=project_paths(root),
        model_name=model,
        start_season=start_season,
        end_season=end_season,
    )
    typer.echo(f"Wrote model report: {report}")


@app.command("evaluate")
def evaluate(
    model: Annotated[str, typer.Option(help="Model family: logistic or histgb")] = "logistic",
    start_season: Annotated[int, typer.Option(help="First validation season")] = 2018,
    end_season: Annotated[int, typer.Option(help="Last validation season")] = 2025,
    root: Annotated[Path | None, typer.Option(help="Project root override")] = None,
) -> None:
    from nflprediction.evaluation.replay import replay_predictions

    report = replay_predictions(
        paths=project_paths(root),
        model_name=model,
        start_season=start_season,
        end_season=end_season,
    )
    typer.echo(f"Wrote evaluation report: {report}")


@backtest_app.command("walk-forward")
def walk_forward_backtest(
    model: Annotated[str, typer.Option(help="Model family: logistic or histgb")] = "logistic",
    start_season: Annotated[int, typer.Option(help="First validation season")] = 2018,
    end_season: Annotated[int, typer.Option(help="Last validation season")] = 2025,
    root: Annotated[Path | None, typer.Option(help="Project root override")] = None,
) -> None:
    from nflprediction.evaluation.backtest import run_walk_forward_backtest

    report = run_walk_forward_backtest(
        paths=project_paths(root),
        model_name=model,
        start_season=start_season,
        end_season=end_season,
    )
    typer.echo(f"Wrote backtest report: {report}")


@player_stats_app.command("backtest-receiving")
def backtest_player_receiving_stats(
    model: Annotated[str, typer.Option(help="Model family: ridge or histgb")] = "ridge",
    start_season: Annotated[int, typer.Option(help="First validation season")] = 2018,
    end_season: Annotated[int, typer.Option(help="Last validation season")] = 2025,
    root: Annotated[Path | None, typer.Option(help="Project root override")] = None,
) -> None:
    from nflprediction.evaluation.player_stats import run_receiving_stats_backtest

    report = run_receiving_stats_backtest(
        paths=project_paths(root),
        model_name=model,
        start_season=start_season,
        end_season=end_season,
    )
    typer.echo(f"Wrote player stat report: {report}")


@markets_app.command("normalize-props")
def normalize_prop_market_data(
    input_path: Annotated[
        Path,
        typer.Option(help="CSV or parquet prop market export"),
    ],
    output_name: Annotated[str, typer.Option(help="Output file name")] = "prop_markets.parquet",
    root: Annotated[Path | None, typer.Option(help="Project root override")] = None,
) -> None:
    from nflprediction.market import normalize_prop_markets

    output = normalize_prop_markets(
        paths=project_paths(root),
        input_path=input_path,
        output_name=output_name,
    )
    typer.echo(f"Wrote normalized prop markets: {output}")


@markets_app.command("evaluate-receiving")
def evaluate_receiving_prop_market_data(
    predictions_report: Annotated[
        Path,
        typer.Option(help="Player receiving prediction report directory"),
    ],
    markets_path: Annotated[
        Path | None,
        typer.Option(help="Normalized prop markets path"),
    ] = None,
    edge_threshold: Annotated[float, typer.Option(help="Minimum betting edge")] = 0.02,
    selected_book: Annotated[
        str | None,
        typer.Option(help="Sportsbook filter"),
    ] = None,
    root: Annotated[Path | None, typer.Option(help="Project root override")] = None,
) -> None:
    from nflprediction.evaluation.prop_markets import evaluate_receiving_prop_markets

    report = evaluate_receiving_prop_markets(
        paths=project_paths(root),
        predictions_report=predictions_report,
        markets_path=markets_path,
        edge_threshold=edge_threshold,
        selected_book=selected_book,
    )
    typer.echo(f"Wrote receiving prop evaluation: {report}")


if __name__ == "__main__":
    app()
