"""Reconstruct sale-level performance and evaluate annual held-out forecasts."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "sales": "data/acquisitions/auction_all_years.parquet",
    "aliases": "data/acquisitions/name_aliases.csv",
    "balls": "data/perf/sources/kaggle/ball_by_ball_ipl.csv.zip",
    "constants": "data/perf/ipl_constants_by_year.csv",
    "original": "data/perf/ipl/player_season_war.csv",
    "historical": "tabs/retroactive_predictions.csv",
}
TEAMS = {
    "Chennai Super Kings": "CSK",
    "Delhi Daredevils": "DC",
    "Delhi Capitals": "DC",
    "Deccan Chargers": "DCH",
    "Gujarat Lions": "GL",
    "Gujarat Titans": "GT",
    "Kings XI Punjab": "PBKS",
    "Kochi Tuskers Kerala": "KTK",
    "Kolkata Knight Riders": "KKR",
    "Lucknow Super Giants": "LSG",
    "Mumbai Indians": "MI",
    "Punjab Kings": "PBKS",
    "Pune Warriors": "PWI",
    "Rajasthan Royals": "RR",
    "Rising Pune Supergiant": "RPS",
    "Rising Pune Supergiants": "RPS",
    "Royal Challengers Bangalore": "RCB",
    "Sunrisers Hyderabad": "SRH",
}
KEY = ["year", "player_name", "team"]
HISTORY = ["last", "played_last", "prior_mean", "prior_seasons"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load():
    tables = {}
    for key, filename in FILES.items():
        path = ROOT / filename
        if key == "sales":
            tables[key] = pd.read_parquet(path)
        else:
            tables[key] = pd.read_csv(path, low_memory=False)
    return tables


def manifest():
    return "".join(
        f"{hashlib.sha256((ROOT / path).read_bytes()).hexdigest()}  {path}\n"
        for path in FILES.values()
    )


def performance(balls, constants):
    y = pd.to_datetime(balls.Date).dt.year
    first = balls.Innings.eq(1)
    check(balls.Innings.isin([1, 2]).all(), "unknown innings")
    check(balls["Valid Ball"].isin([0, 1]).all(), "invalid ball indicator")
    on = balls["Bat First"].where(first, balls["Bat Second"]).map(TEAMS)
    off = balls["Bat Second"].where(first, balls["Bat First"]).map(TEAMS)
    check(on.notna().all() and off.notna().all(), "unknown team")
    keys = ["year", "player", "team"]
    frame = pd.DataFrame(
        dict(
            year=y,
            team=on,
            player=balls.Batter,
            faced=~balls["Extra Type"].str.contains("wides"),
            runs=balls["Batter Runs"],
        )
    )
    batting = frame.groupby(keys)[["faced", "runs"]].sum()
    dismissed = balls["Player Out"].notna() & balls.Method.ne("retired hurt")
    frame["player"] = balls["Player Out"]
    outs = frame[dismissed].groupby(keys).size().rename("outs")
    wickets = ["bowled", "caught", "caught and bowled", "stumped", "hit wicket", "lbw"]
    frame = pd.DataFrame(
        dict(
            year=y,
            team=off,
            player=balls.Bowler,
            bowled=balls["Valid Ball"],
            conceded=balls["Bowler Runs Conceded"],
            wickets=balls.Method.isin(wickets),
        )
    )
    bowling = frame.groupby(keys)[["bowled", "conceded", "wickets"]].sum()
    p = pd.concat([batting, outs, bowling], axis=1).fillna(0).reset_index()
    bat = p[p.faced >= 30]
    bowl = p[p.bowled >= 60]
    p["bat_rate"] = p.year.map((bat.runs / bat.faced).groupby(bat.year).quantile(0.15))
    p["bowl_rate"] = p.year.map(
        (bowl.conceded / bowl.bowled).groupby(bowl.year).quantile(0.80)
    )
    p = p.merge(constants, on="year", how="left", validate="m:1")
    p["score"] = (
        p.runs
        - p.faced * p.bat_rate
        + p.bowled * p.bowl_rate
        - p.conceded
        + (p.wickets - p.outs) * p.runs_per_wicket
    ) / p.runs_per_win
    check(np.isfinite(p.score).all(), "missing score")
    return p[keys + ["score"]]


def sales_panel(sales, aliases, perf):
    check(not sales.duplicated(KEY).any(), "duplicate sale key")
    check(aliases.year.isna().all(), "year-specific alias needs review")
    d = sales.query("status == 'SOLD' and acquisition_type == 'auction'").copy()
    d["price"] = d.final_price_lakh / 100
    d["id_collision"] = d.duplicated(["year", "player_id"], keep=False)
    names = aliases.groupby("auction_name").performance_name.agg(set)
    d["player"] = d.player_name.map(
        lambda x: next(iter(names[x])) if x in names and len(names[x]) == 1 else x
    )
    bad = d.player_name.isin(names[names.map(len) > 1].index)
    d.loc[bad, "player"] = None
    d["link"] = np.where(
        bad, "ambiguous", np.where(d.player_name == d.player, "literal", "alias")
    )
    d["collision"] = d.duplicated(["year", "player"], keep=False) & d.player.notna()
    d = d.merge(perf, how="left", on=["year", "player", "team"], validate="m:1")
    exists = pd.MultiIndex.from_frame(d[["year", "player"]]).isin(
        pd.MultiIndex.from_frame(perf[["year", "player"]])
    )
    d["status_check"] = np.select(
        [
            ~d.price.gt(0),
            d.player.isna(),
            d.collision,
            ~d.year.isin(perf.year),
            ~exists,
            d.score.isna(),
        ],
        [
            "unpriced",
            "ambiguous_alias",
            "competing_sales",
            "season_unavailable",
            "no_name_match",
            "team_mismatch",
        ],
        default="matched",
    )
    return d


def forecast(panel, perf, start=2012, stop=2023, include_missing=False):
    # Fit each season before using that season's outcomes for evaluation.
    # A name on two teams in one year can conflate two people.
    unique = perf[~perf.duplicated(["player", "year"], keep=False)]
    season = unique.set_index(["player", "year"]).score.sort_index()
    history = []
    for row in panel.itertuples():
        prior = (
            season.loc[row.player]
            if row.player in season.index
            else pd.Series(dtype=float)
        )
        prior = prior[prior.index < row.year]
        history.append(
            [
                prior.get(row.year - 1, 0),
                int(row.year - 1 in prior),
                prior.mean() if len(prior) else 0,
                len(prior),
            ]
        )
    d = panel.copy()
    d[HISTORY] = history
    d["log_price"] = np.log(d.price.where(d.price.gt(0)))
    blocks = []
    for year in range(start, stop + 1):
        train = d[(d.year < year) & d.status_check.eq("matched")]
        test = d[(d.year == year) & d.price.gt(0)].copy()
        check(len(train) > len(HISTORY) + 2 and len(test) > 0, "empty or tiny fold")
        test["training_n"] = len(train)
        test["training_end"] = train.year.max()
        test["baseline"] = train.score.mean()
        for name, features in [
            ("history_only", HISTORY),
            ("price_only", ["log_price"]),
            ("prediction", ["log_price"] + HISTORY),
        ]:
            model = LinearRegression().fit(train[features], train.score)
            test[name] = model.predict(test[features])
        test.loc[test.status_check.ne("matched"), "score"] = np.nan
        blocks.append(
            test if include_missing else test[test.status_check.eq("matched")]
        )
    out = pd.concat(blocks, ignore_index=True)
    check(set(out.year) == set(range(start, stop + 1)), "empty test season")
    return out


def surprises(frame, by_year=True):
    d = frame.copy()
    check(len(d) > 0 and (d.price > 0).all(), "positive prices required")
    check(
        np.isfinite(d[["price", "score", "prediction"]]).all().all(), "incomplete row"
    )
    positive = d.score.clip(lower=0)
    check(positive.sum() > 0, "no positive scores")
    if by_year:
        d["rate"] = d.price.groupby(d.year).transform("sum") / positive.groupby(
            d.year
        ).transform("sum")
    else:
        d["rate"] = d.price.sum() / positive.sum()
    check(np.isfinite(d.rate).all(), "no positive scores in season")
    d["surprise"] = d.score - d.prediction
    d["uncapped"] = d.rate * d.surprise
    d["net"] = d.uncapped.clip(lower=-d.price, upper=d.price)
    d["upside"] = d.net.clip(lower=0)
    d["downside"] = (-d.net).clip(lower=0)
    return d


def historical(saved, sales):
    """Recover the previous conversion using the available 2012–25 rows."""
    d = saved[saved.year.between(2012, 2025)].merge(
        sales[KEY + ["final_price_lakh", "status"]], on=KEY, how="left", validate="1:1"
    )
    check(d.status.notna().all(), "historical sale key missing")
    check(
        np.allclose(d.final_price_lakh / 100, d.final_price_cr, equal_nan=True),
        "inconsistent historical prices",
    )
    valid = d.dropna(subset=["actual_war", "predicted_war"]).query("final_price_cr>0")
    return surprises(
        valid.rename(
            columns={
                "predicted_war": "prediction",
                "actual_war": "score",
                "final_price_cr": "price",
            }
        ),
        by_year=False,
    )


def summarize(frame):
    result = {
        "n": len(frame),
        "paid": frame.price.sum(),
        "below": (frame.surprise < 0).sum(),
        "above": (frame.surprise > 0).sum(),
        "raw_down": (-frame.surprise).clip(lower=0).sum(),
        "raw_up": frame.surprise.clip(lower=0).sum(),
        "raw_net": frame.surprise.sum(),
        "uncapped_down": (-frame.uncapped).clip(lower=0).sum(),
        "uncapped_up": frame.uncapped.clip(lower=0).sum(),
        "uncapped_net": frame.uncapped.sum(),
        "downside": frame.downside.sum(),
        "upside": frame.upside.sum(),
        "net": frame.net.sum(),
    }
    for name in ["baseline", "history_only", "price_only", "prediction"]:
        if name in frame:
            diff = frame[name] - frame.score
            result[f"mae_{name}"] = diff.abs().mean()
            result[f"rmse_{name}"] = np.sqrt((diff**2).mean())
    return result


def loss_bounds(d):
    """Sharp absolute-error improvement bounds for fixed forecasts."""
    rows = []
    observed = d.score.notna()
    for benchmark in ["price_only", "history_only", "baseline"]:
        gap = (d.score - d[benchmark]).abs() - (d.score - d.prediction).abs()
        radius = (d[benchmark] - d.prediction).abs()[~observed].sum()
        rows.append(
            dict(
                benchmark=benchmark,
                n=len(d),
                scored=observed.sum(),
                observed_gain=gap.mean(),
                low=(gap.sum() - radius) / len(d),
                high=(gap.sum() + radius) / len(d),
            )
        )
    return pd.DataFrame(rows)


def tables(t):
    sales = t["sales"]
    old = historical(t["historical"], sales)
    perf = performance(t["balls"], t["constants"])
    panel = sales_panel(sales, t["aliases"], perf)
    predicted = forecast(panel, perf, include_missing=True)
    main = surprises(predicted.dropna(subset=["score"]))
    bounds = loss_bounds(predicted)

    alt = t["original"].rename(columns={"season": "year", "total_war": "score"})
    keys = ["year", "player"]
    unique = perf[~perf.duplicated(keys, keep=False)]
    simple = unique[keys + ["team"]].merge(
        alt[keys + ["score"]], on=keys, validate="1:1"
    )
    other = surprises(forecast(sales_panel(sales, t["aliases"], simple), simple))
    clean = surprises(forecast(panel[~panel.id_collision], perf))
    stress = panel[panel.price.gt(0) & panel.year.le(2023)].copy()
    stress.loc[stress.status_check.ne("matched"), "score"] = 0.0
    stress["status_check"] = "matched"
    variants = {
        "unlinked_zero_stress": surprises(forecast(stress, perf)),
        "main": main,
        "legacy_season_score": other,
        "exclude_repeated_ids": clean,
        "price_only": surprises(main.assign(prediction=main.price_only)),
        "pooled_rate": surprises(main, by_year=False),
    }
    variants.update(
        {f"omit_evaluation_{y}": main[main.year != y] for y in main.year.unique()}
    )
    sensitivity = pd.DataFrame(
        [dict(variant=k, **summarize(v)) for k, v in variants.items()]
    )
    by_year = pd.DataFrame(
        [
            dict(year=y, rate=v.rate.iloc[0], **summarize(v))
            for y, v in main.groupby("year")
        ]
    )
    coverage = pd.crosstab(panel.year, panel.status_check).reindex(
        range(2008, int(sales.year.max()) + 1), fill_value=0
    )
    coverage["sold"] = coverage.sum(axis=1)
    coverage["acquisition_rows"] = sales.groupby("year").size()
    coverage["saved_forecasts"] = t["historical"].groupby("year").size()
    coverage["saved_observed"] = t["historical"].groupby("year").actual_war.count()
    coverage["matches"] = (
        t["balls"]
        .groupby(pd.to_datetime(t["balls"].Date).dt.year)["Match ID"]
        .nunique()
    )
    coverage = coverage.fillna(0).astype(int)
    coverage["sale_price_cr"] = panel.price.groupby(panel.year).sum()
    coverage["matched_price_cr"] = (
        panel.price.where(panel.status_check.eq("matched"), 0).groupby(panel.year).sum()
    )
    return {
        "selection": bounds,
        "unscored": predicted[predicted.score.isna()][
            KEY
            + [
                "source",
                "price",
                "status_check",
                "baseline",
                "history_only",
                "price_only",
                "prediction",
            ]
        ],
        "forecasts": main[
            KEY
            + [
                "player",
                "source",
                "link",
                "id_collision",
                "price",
                "training_n",
                "training_end",
            ]
            + HISTORY
            + [
                "baseline",
                "history_only",
                "price_only",
                "prediction",
                "score",
                "surprise",
                "rate",
                "uncapped",
                "downside",
                "upside",
                "net",
            ]
        ],
        "linkage": panel[
            KEY
            + [
                "player",
                "source",
                "player_id",
                "link",
                "id_collision",
                "price",
                "status_check",
            ]
        ],
        "coverage": coverage.reset_index(),
        "annual": by_year,
        "sensitivity": sensitivity,
        "historical": old[
            KEY
            + [
                "status",
                "price",
                "prediction",
                "score",
                "rate",
                "surprise",
                "uncapped",
                "downside",
                "upside",
                "net",
            ]
        ],
    }
