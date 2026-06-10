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
app.add_typer(data_app, name="data")
app.add_typer(features_app, name="features")
app.add_typer(models_app, name="models")
app.add_typer(backtest_app, name="backtest")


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


if __name__ == "__main__":
    app()
