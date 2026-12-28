import { useState } from "react";
import { fmt, type Context } from "./api";
export default function Experience({ run }: Context) {
  const e = run.extra,
    x: number[] = e.cdf_grid.strikes,
    c = e.cdf_grid,
    interval = e.intervals;
  const [a, left] = useState(
      Math.max(
        0,
        x.reduce((n, v, i) => (v <= interval.low ? i : n), 0),
      ),
    ),
    [b, right] = useState(
      Math.min(
        x.length - 1,
        x.findIndex((v: number) => v >= interval.high) === -1
          ? x.length - 1
          : x.findIndex((v: number) => v >= interval.high),
      ),
    );
  const low = Math.min(a, b),
    high = Math.max(a, b);
  return (
    <section className="panel feature">
      <div className="sectionhead">
        <div>
          <div className="eyebrow">Risk-neutral interval</div>
          <h2>Between two strikes</h2>
        </div>
        <span className="sm">Expiry {e.expiry}</span>
      </div>
      <div className="bounds">
        {[a, b].map((idx, k) => (
          <label key={k}>
            {k ? "Upper strike" : "Lower strike"} · ${fmt(x[idx])}
            <input
              type="range"
              aria-label={k ? "Upper strike" : "Lower strike"}
              min={k ? a + 1 : 0}
              max={k ? x.length - 1 : b - 1}
              value={idx}
              onChange={(ev) => (k ? right : left)(+ev.target.value)}
            />
          </label>
        ))}
      </div>
      <div className="inspect" data-testid="bounds">
        <div>
          <small>Price span</small>
          <b>
            ${fmt(x[low])} – ${fmt(x[high])}
          </b>
        </div>
        {["constrained", "lognormal"].map((k) => (
          <div key={k}>
            <small>
              {k === "constrained" ? "Constrained curve" : "Lognormal"}
            </small>
            <b>{fmt(100 * (c[k + "_cdf"][high] - c[k + "_cdf"][low]), 2)}%</b>
          </div>
        ))}
      </div>
      <p className="hint">
        For the selected {interval.level}% central interval, the model estimates
        ${fmt(interval.low, 2)} to ${fmt(interval.high, 2)}.{" "}
        {interval.low_support_limited || interval.high_support_limited
          ? "The strike range limits this estimate."
          : ""}{" "}
        The sliders inspect the nearest listed grid points. Pricing
        probabilities do not predict realized returns.
      </p>
    </section>
  );
}
