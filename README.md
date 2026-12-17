# Fourth Down Decision Lab

[Open the interactive decision lab](https://fourth-down-decision-model.vercel.app/)

Compare going for it, kicking a field goal and punting from the same NFL fourth down. Build a situation, explore historical plays or try to match the model’s recommendation in the decision game. **How It Works** explains the calculations.

![Fourth Down Decision Lab game with scoreboard, field position and three possible calls](docs/decision-game.png)

## Decision framework

| Quarter | What the engine maximizes | Model |
|---|---|---|
| Q1 and Q2 | Expected halftime point differential | One Ridge regression fitted on both quarters |
| Q3 and Q4 | Win probability | Separate L2 logistic regressions, with a score and time interaction in Q4 |

First-half win probability is shown for context. Timeout advice and the break-even conversion probability apply only in the second half.

For each action, the engine sums the probability of each outcome multiplied by the value of the resulting state. It recommends the action with the highest total. The calculation always uses the perspective of the team that faced fourth down.

~~~mermaid
flowchart LR
    S[Fourth down] --> G[Go]
    S --> F[Field goal]
    S --> P[Punt]
    G & F & P --> T[Apply outcomes and game rules]
    T --> M[First half · point margin]
    T --> W[Second half · win probability]
    M & W --> E[Compare expected values]
~~~

The [transition rules](src/state_transition.py) update field position, possession, score, clock and timeouts. The [resolver](src/recursive_resolver.py) follows extra points, kickoffs and period endings. It multiplies probabilities along each path and checks that the final probabilities sum to one. After possession changes, it negates the opponent’s predicted margin or subtracts the opponent’s win probability from one.

## Action models

| Action | Method | Reason for the choice |
|---|---|---|
| Go | Multinomial logistic regression for failure, conversion without a touchdown and touchdown | A separate fit for one or two yards to go modestly improved historical log loss. Longer attempts use the pooled model. |
| Field goal | Logistic regression with a cubic distance spline and partially pooled kicker effects | The spline captures changes in accuracy with distance. Partial pooling keeps estimates closer to league average when kicker data are limited. A separate 1.8% block probability covers five defensive outcomes. |
| Punt | CatBoost for 11 outcomes on unblocked punts | Trees can capture how field position changes the distribution of landing spots and touchbacks. CatBoost had the lowest average log loss and Brier score in forward validation. |

## Evidence for model selection

The [halftime comparison](reports/halftime_margin_model.json) trained through 2022. On 2023 first-half states, Ridge reduced root mean squared error from 8.21 points for the current margin baseline to 7.49. XGBoost scored 7.54. In the [short-yardage comparison](reports/go_logistic_ydstogo_split.json), pooled 2024–2025 log loss was 0.759 for the hybrid and 0.763 for the global regression.

The punt comparison trained on 2016 through the year before each evaluation season. All three candidates used the same features and plays. Each game has equal weight within a season, and the mean weights seasons equally. Lower scores are better. CatBoost beat XGBoost on log loss in all six seasons and logistic regression in five.

<details>
<summary>Annual punt results and reproduction instructions</summary>

| Season | Logistic log loss | XGBoost log loss | CatBoost log loss | Logistic Brier | XGBoost Brier | CatBoost Brier |
|---|---:|---:|---:|---:|---:|---:|
| 2020 | 1.71106 | 1.71127 | 1.70343 | 0.77012 | 0.76728 | 0.76655 |
| 2021 | 1.69515 | 1.69820 | 1.68397 | 0.76603 | 0.76725 | 0.76305 |
| 2022 | 1.73000 | 1.72544 | 1.72047 | 0.77324 | 0.77118 | 0.77178 |
| 2023 | 1.73500 | 1.73735 | 1.73567 | 0.77435 | 0.77426 | 0.77572 |
| 2024 | 1.75503 | 1.75193 | 1.74223 | 0.78208 | 0.78150 | 0.77854 |
| 2025 | 1.72768 | 1.72997 | 1.72356 | 0.77598 | 0.77478 | 0.77369 |
| Mean | 1.72565 | 1.72569 | 1.71822 | 0.77363 | 0.77271 | 0.77155 |

In a separate research environment, install `requirements-model.txt` and run `python -m scripts.compare_punt_forward /path/to/nfl.db`. This requires the full nflverse play by play table `nfl_data_1`, including subsequent scrimmage plays. The compact deployment database is insufficient for training.

</details>

## Interpreting a recommendation

The halftime cutoff is a modeling choice. The [historical objective comparison](reports/first_half_objective_comparison.json) measures agreement with coaches on seasons also used for fitting. Only the chosen action has an observed outcome, and coaches may have information unavailable to the model. These comparisons cannot establish how many additional games a different policy would win.

The engine uses representative gains and clock runoff, excludes blocked punts, assumes an extra point attempt after touchdowns and values a regulation tie at 0.5. Close decisions can depend on these assumptions. Recommendation strength describes the gap between the top two estimates. It is not a confidence interval.

## Run locally

From the repository root, use a fresh Python environment with the pinned inference dependencies and the included SQLite files.

~~~bash
python -m pip install -r requirements-api.txt
export NFL_DB_PATH="$PWD/data/deployment_nfl.sqlite"
export NFL_PREDICTION_DB="$PWD/data/deployment_predictions.sqlite"
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
~~~

In another terminal, start the web interface.

~~~bash
cd web
npm ci
npm run dev
~~~

Open [the local app](http://localhost:3000) or [the API documentation](http://localhost:8000/docs). Recommendation filters use the versioned prediction index, which covers 2025 for this release.

## Repository guide

- [Decision engine](src/decision_engine.py) and [model adapters](src/production_models.py) load the [fitted models](artifacts/) and rank the three actions.
- [Training and evaluation scripts](scripts/) generate the [historical reports](reports/). The archive includes earlier experiments and candidate models.
- [Python tests](tests/) cover transitions, models, decision calculations and the [API](api/). Run `python -m pytest -q` with the research dependencies installed.
- [Web interface](web/) and [deployment instructions](DEPLOYMENT.md) cover the Next.js frontend on Vercel and FastAPI backend on Render.
