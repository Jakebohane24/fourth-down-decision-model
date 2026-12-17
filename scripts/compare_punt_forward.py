"""Compare three punt candidates on successive future seasons."""

import argparse
from pathlib import Path

from scripts.train_punt_three_models import punt_metrics
from src.go_model.training import OneStageBoosted, OneStageLogistic
from src.punt_model.data import PUNT_FEATURES, PUNT_OUTCOME_CLASSES, load_punt_frame_from_sqlite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    frame = load_punt_frame_from_sqlite(args.database)
    print("season,model,rows,log_loss,brier")
    for year in range(2020, 2026):
        train = frame.loc[frame.season < year]
        future = frame.loc[frame.season == year]
        if future.empty or set(train.season) != set(range(2016, year)):
            raise ValueError(f"Incomplete schedule for {year}")
        if set(train.game_id).intersection(future.game_id):
            raise ValueError("Game appears in both partitions")
        for name, model in [
            ("logistic", OneStageLogistic(PUNT_FEATURES, PUNT_OUTCOME_CLASSES)),
            ("xgboost", OneStageBoosted("xgboost", PUNT_FEATURES, PUNT_OUTCOME_CLASSES)),
            ("catboost", OneStageBoosted("catboost", PUNT_FEATURES, PUNT_OUTCOME_CLASSES)),
        ]:
            model.fit(train)
            scores = punt_metrics(model, future)
            print(f"{year},{name},{len(future)},{scores['multiclass_log_loss']:.5f},"
                  f"{scores['multiclass_brier']:.5f}", flush=True)


if __name__ == "__main__":
    main()
