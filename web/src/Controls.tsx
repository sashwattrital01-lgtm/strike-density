import { useEffect, useState } from "react";
import {
  CalendarDays,
  ChevronDown,
  RotateCcw,
  SlidersHorizontal,
} from "lucide-react";
import {
  type Catalog,
  type Values,
  type Val,
  field,
  dateIndex,
  dateValue,
  fmt,
} from "./api";

export function Controls({
  meta,
  values,
  set,
  reset,
  busy,
}: {
  meta: Catalog;
  values: Values;
  set: (key: string, v: Val) => void;
  reset: () => void;
  busy: boolean;
}) {
  const [open, show] = useState(true);
  useEffect(() => {
    const onResize = () => {
      if (innerWidth >= 840) show(true);
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);
  const changes = meta.controls.filter(
    (c) => values[c.key] !== c.default,
  ).length;
  return (
    <aside className="panel settings">
      <div className="sectionhead">
        <button
          type="button"
          className="settinghead"
          onClick={() => show(!open)}
          aria-expanded={open}
        >
          <SlidersHorizontal />
          Scenario {changes > 0 && <b>{changes}</b>}
          <ChevronDown className={open ? "up" : ""} />
        </button>
        <button
          className="subtle"
          onClick={() => {
            show(true);
            reset();
          }}
          data-testid="reset"
        >
          <RotateCcw />
          Reset
        </button>
      </div>
      {open && (
        <div className="fields">
          {meta.controls.map((c) => {
            const val = values[c.key] ?? c.default;
            const id = "param-" + c.key;
            const props = { id, "data-testid": "control-" + c.key };
            const label = field(c.label);
            if (c.type === "range") {
              const fill =
                ((Number(val) - Number(c.min)) /
                  (Number(c.max) - Number(c.min) || 1)) *
                100;
              return (
                <div className="field" key={c.key}>
                  <label htmlFor={id}>
                    {label}
                    <output>
                      {fmt(val)}
                      {c.unit && " " + c.unit}
                    </output>
                  </label>
                  <input
                    {...props}
                    type="range"
                    min={c.min}
                    max={c.max}
                    step={c.step}
                    value={val}
                    onChange={(e) => set(c.key, Number(e.target.value))}
                    style={{ backgroundSize: fill + "% 100%" }}
                  />
                  <div className="limits">
                    <span>{fmt(c.min)}</span>
                    <span>{fmt(c.max)}</span>
                  </div>
                </div>
              );
            }
            if (c.type === "date") {
              const count = dateIndex(c.min, c.max),
                i = dateIndex(c.min, val);
              return (
                <div key={c.key} className="field calendar">
                  <label htmlFor={id}>
                    <CalendarDays />
                    {label}
                  </label>
                  <input
                    {...props}
                    type="date"
                    value={val}
                    min={c.min}
                    max={c.max}
                    onChange={(e) => {
                      const v = e.target.value;
                      if (v >= String(c.min) && v <= String(c.max))
                        set(c.key, v);
                    }}
                  />
                  <input
                    aria-label={label + " slider"}
                    type="range"
                    min={0}
                    max={count}
                    value={i}
                    style={{
                      backgroundSize: (i * 100) / Math.max(1, count) + "% 100%",
                    }}
                    onChange={(e) =>
                      set(c.key, dateValue(c.min, Number(e.target.value)))
                    }
                  />
                </div>
              );
            }
            return (
              <div key={c.key} className="field">
                <label htmlFor={id}>{label}</label>
                <div className="selectwrap">
                  <select
                    {...props}
                    value={val}
                    title={c.options.find((o) => o.value === val)?.label}
                    onChange={(e) => set(c.key, e.target.value)}
                  >
                    {c.options.map((o) => (
                      <option value={o.value} key={o.value}>
                        {o.label}
                      </option>
                    ))}
                  </select>
                  <ChevronDown />
                </div>
              </div>
            );
          })}
          <div className="synced">
            <i className={busy ? "blink" : ""} />
            {busy ? "Updating results…" : "Results update automatically"}
          </div>
        </div>
      )}
    </aside>
  );
}
