"""Build all published results as one unit, or check for stale outputs."""

import argparse

from study import ROOT, check, load, manifest, summarize, tables


def render(outputs):
    main = outputs["forecasts"]
    old = outputs["historical"]
    a = outputs["annual"]
    s = outputs["sensitivity"].set_index("variant")
    m = s.loc["main"]
    omit = s.filter(like="omit_evaluation_", axis=0)
    gain = omit.mae_price_only - omit.mae_prediction
    valid = outputs["coverage"].query("2012 <= year <= 2023")
    total = int(valid.sold.sum())
    h = summarize(old)
    limits = outputs["selection"].set_index("benchmark").loc["price_only"]
    zero = s.loc["unlinked_zero_stress"]
    pooled = s.loc["pooled_rate"]
    wins = int((a.mae_prediction < a.mae_price_only).sum())
    rows = [
        f"| {r.year} | {r.sold} | {r.n} | {r.mae_price_only:.2f} | "
        f"{r.mae_prediction:.2f} | {r.downside:.2f} | {r.upside:.2f} | {r.net:+.2f} |"
        for r in valid.merge(a, on="year").itertuples()
    ]
    return f"""The 2012–23 backtest links **{len(main):,} of {total:,} recorded sales**
({len(main)/total:.1%}), representing
{m.paid/valid.sale_price_cr.sum():.1%} of their recorded price. Unmatched
players can differ systematically. See [every
exclusion](research/linkage.csv) and [coverage](research/coverage.csv).

Mean absolute error in score units is **{m.mae_baseline:.2f}** for the
historical mean, **{m.mae_price_only:.2f}** for log price alone,
**{m.mae_history_only:.2f}** for prior history alone and
**{m.mae_prediction:.2f}** with price and history together. Price plus
history beats price alone in {wins} of {len(a)} seasons. Omitting each
evaluation season in turn, the pooled error reduction ranges from
{gain.min():.2f} to {gain.max():.2f}.

Observed performance fell below forecast in {int(m.below)} sales and
exceeded it in {int(m.above)}. Across the matched sales, downside totaled
{m.raw_down:,.2f} score units and upside {m.raw_up:,.2f}, for a signed net
of {m.raw_net:+,.2f}. In the capped index the corresponding totals are
{m.downside:,.2f}, {m.upside:,.2f} and {m.net:+,.2f} nominal crore
equivalents. Annual scaling gives {m.uncapped_net:+.2f} before capping.
Pooling the conversion rate instead gives {pooled.uncapped_net:+.2f}
before capping and {pooled.net:+.2f} after. The sign depends on the
definition. See [raw and scaled results](research/sensitivity.csv).

**Selection matters.** Holding forecasts fixed and allowing every
[unscored sale](research/unscored.csv) any performance, the improvement
over price alone across all priced sales lies between {limits.low:+.2f}
and {limits.high:+.2f} score units of mean absolute error. The data cannot
establish that the combined model wins across all sales. See [selection
bounds](research/selection.csv).

If every unresolved positive-price sale were assigned zero contribution in
training and evaluation, the error comparison would be
{zero.mae_price_only:.2f} for price and {zero.mae_prediction:.2f} with
history. This deliberately extreme assumption mixes nonparticipation with
linkage failures. It is a sensitivity exercise.

Errors are mean absolute errors in score units. Downside, upside and net
are capped nominal crore equivalents.

| Year | Sales | Matched | Price MAE | Both MAE | Downside | Upside | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

### Why the old headline was withdrawn

Applying the former conversion to [saved
forecasts](tabs/retroactive_predictions.csv) in the advertised 2012–25
window gives {len(old):,} priced rows with outcomes, covering
{old.year.min()}–{old.year.max()}. They include
{int(old.status.eq("RETAINED").sum())} retentions and
{int(old.status.eq("UNSOLD").sum())} unsold listings. The pooled rate is
{old.rate.iloc[0]:.5f} crore per positive score unit. There are
{h["below"]} negative surprises totaling {h["downside"]:,.2f} capped crore
equivalents and {h["above"]} positive surprises totaling
{h["upside"]:,.2f}. Their signed net is {h["net"]:+,.2f}. The old ₹728
crore claim fails this check. The [arithmetic
reconstruction](research/historical.csv) uses different outcomes,
selection and timing from the sale-only study."""


def build(verify=False):
    hashes = manifest()
    outputs = tables(load())
    check(hashes == manifest(), "inputs changed during build")
    files = {
        ROOT
        / "research"
        / f"{name}.csv": frame.to_csv(
            index=False, float_format="%.8f", lineterminator="\n"
        )
        for name, frame in outputs.items()
    }
    files[ROOT / "research" / "inputs.sha256"] = hashes
    readme = ROOT / "readme.md"
    start = "<!-- STUDY:start -->"
    end = "<!-- STUDY:end -->"
    text = readme.read_text()
    check(
        text.count(start) == text.count(end) == 1
        and text.index(start) < text.index(end),
        "invalid study markers",
    )
    files[readme] = (
        text.split(start)[0]
        + start
        + "\n"
        + render(outputs)
        + "\n"
        + end
        + text.split(end)[1]
    )
    stale = [p for p, v in files.items() if not p.exists() or p.read_text() != v]
    if verify and stale:
        raise SystemExit("Stale files: " + ", ".join(str(p) for p in stale))
    for p in stale:
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(files[p])
        tmp.replace(p)
    print(f"{len(files)} outputs checked, {len(stale)} updated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    build(parser.parse_args().check)
