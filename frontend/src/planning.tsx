import { useState, type FormEvent } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router-dom";
import {
  api,
  post,
  number,
  percent,
  modelName,
  defaults,
  type Inventory,
  type Decision,
  type Forecast,
  type Explanation,
  type Page,
  type Saved,
} from "./api";
import {
  Card,
  Header,
  MetricCard,
  Field,
  Status,
  ForecastPicker,
  Pagination,
} from "./components";
import { SignedChart } from "./charts";
const numericFields: {
  key: keyof Inventory;
  label: string;
  optional?: boolean;
}[] = [
  { key: "stock", label: "Usable starting stock" },
  { key: "incoming", label: "Confirmed incoming stock" },
  { key: "shortage_cost", label: "Shortage penalty" },
  { key: "surplus_cost", label: "Surplus penalty" },
  { key: "capacity", label: "Capacity", optional: true },
  { key: "minimum_order", label: "Minimum order" },
  { key: "maximum_order", label: "Maximum order", optional: true },
  { key: "increment", label: "Order increment", optional: true },
];
export function InventoryFields({
  value,
  onChange,
}: {
  value: Inventory;
  onChange: (value: Inventory) => void;
}) {
  return (
    <div className="form-grid">
      {numericFields.map((f) => (
        <Field key={f.key} label={f.label}>
          <input
            type="number"
            step="any"
            min={f.key === "increment" ? "0.000001" : "0"}
            max={f.key.endsWith("cost") ? 1000000 : 1000000000}
            required={!f.optional}
            placeholder={f.optional ? "No limit" : undefined}
            value={value[f.key] === null ? "" : String(value[f.key])}
            onChange={(e) =>
              onChange({
                ...value,
                [f.key]:
                  e.target.value === ""
                    ? f.optional
                      ? null
                      : 0
                    : Number(e.target.value),
              })
            }
          />
        </Field>
      ))}
      <Field label="Nominal coverage">
        <select
          value={value.coverage}
          onChange={(e) =>
            onChange({
              ...value,
              coverage: Number(e.target.value) as Inventory["coverage"],
            })
          }
        >
          <option value="0.8">80%</option>
          <option value="0.9">90%</option>
          <option value="0.95">95%</option>
        </select>
      </Field>
      <label className="check">
        <input
          type="checkbox"
          checked={value.incoming_eligible}
          onChange={(e) =>
            onChange({ ...value, incoming_eligible: e.target.checked })
          }
        />{" "}
        Incoming stock arrives in time
      </label>
    </div>
  );
}
export function DecisionView({ decision }: { decision: Decision }) {
  const v = decision.inventory;
  return (
    <div className="stack">
      <div className="decision-hero">
        <div>
          <span>Suggested order</span>
          <strong>{number(v.final_order, 4)}</strong>
          <small>Normalized demand units</small>
        </div>
        <div>
          <span>Feasibility</span>
          <strong className="status-label">{String(v.status)}</strong>
          <small>{modelName(decision.model)}</small>
        </div>
      </div>
      <div className="two-grid">
        <MetricCard
          label="Central demand forecast"
          value={number(decision.point_forecast)}
        />
        <MetricCard
          label={`${decision.coverage * 100}% forecast interval`}
          value={`${number(decision.lower)} – ${number(decision.upper)}`}
        />
        <MetricCard
          label="Estimated shortage risk"
          value={percent(v.shortage_probability)}
        />
        <MetricCard
          label="Expected scenario cost"
          value={number(v.expected_cost)}
        />
      </div>
      <h3>Order quantity breakdown</h3>
      <dl className="detail-list">
        {[
          ["Target inventory", "target_inventory"],
          ["Starting stock", "stock"],
          ["Eligible incoming", "eligible_incoming"],
          ["Inventory position", "inventory_position"],
          ["Unconstrained order", "unconstrained_order"],
          ["Nonnegative adjustment", "nonnegative_adjustment"],
          ["Constraint adjustment", "constraint_adjustment"],
          ["Available inventory", "available_inventory"],
          ["Expected shortage", "expected_shortage"],
          ["Expected surplus", "expected_surplus"],
          ["Critical fractile", "critical_fractile"],
        ].map(([label, key]) => (
          <div key={key}>
            <dt>{label}</dt>
            <dd>{number(v[key], 4)}</dd>
          </div>
        ))}
      </dl>
      <p>
        Binding constraints:{" "}
        {Array.isArray(v.binding_constraints) && v.binding_constraints.length
          ? v.binding_constraints.join(", ")
          : "None reported"}
      </p>
      <p className="notice">{decision.explanation}</p>
      <small className="version">
        Model: {decision.model_version}
        <br />
        Calibration: {decision.calibration_version}
        <br />
        Support: {number(decision.support, 0)} · {decision.limitations}
      </small>
    </div>
  );
}
export function Planner() {
  const [url, setUrl] = useSearchParams(),
    id = url.get("forecast") || "";
  const [input, setInput] = useState(defaults),
    [decision, setDecision] = useState<Decision | null>(null),
    [pair, setPair] = useState<Decision[]>([]),
    [sensitivity, setSensitivity] = useState<
      {
        status: string;
        updated_order: number | null;
        order_change: number | null;
        cost_change: number | null;
        modified_input: Inventory;
      }[]
    >([]),
    [name, setName] = useState(""),
    [error, setError] = useState(""),
    [success, setSuccess] = useState(""),
    [busy, setBusy] = useState(false);
  const cache = useQueryClient();
  const f = useQuery({
    queryKey: ["forecast", id],
    enabled: !!id,
    queryFn: ({ signal }) => api<Forecast>(`/forecasts/${id}`, { signal }),
  });
  function reset() {
    setDecision(null);
    setPair([]);
    setSensitivity([]);
    setSuccess("");
  }
  async function run(kind: "recommend" | "compare" | "sensitivity" | "save") {
    setError("");
    setSuccess("");
    setBusy(true);
    try {
      const body = { ...input, forecast_id: id };
      if (kind === "recommend")
        setDecision(await post<Decision>("/inventory/recommend", body));
      else if (kind === "compare")
        setPair(
          (await post<{ comparison: Decision[] }>("/inventory/compare", body))
            .comparison,
        );
      else if (kind === "sensitivity")
        setSensitivity(
          (
            await post<{ scenarios: typeof sensitivity }>(
              "/inventory/sensitivity",
              body,
            )
          ).scenarios,
        );
      else {
        await post<Saved>("/scenarios", { ...body, name });
        await cache.invalidateQueries({ queryKey: ["scenarios"] });
        setSuccess("Scenario saved.");
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Request failed");
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <Header
        title="Inventory planner"
        description="Calculate a replenishment recommendation using the verified forecast and your scenario assumptions."
      />
      <div className="planner-grid">
        <Card
          title="Scenario inputs"
          subtitle="All quantities are normalized demand units."
        >
          <ForecastPicker
            selected={id}
            onSelect={(v) => {
              setUrl(v ? { forecast: v } : {});
              reset();
            }}
          />
          <Status loading={f.isLoading} error={f.error}>
            {f.data && (
              <p className="notice">
                {modelName(f.data.model)} · Store {f.data.store_id} · Product{" "}
                {f.data.product_id} · Forecast {number(f.data.prediction)}
              </p>
            )}
          </Status>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void run("recommend");
            }}
          >
            <InventoryFields
              value={input}
              onChange={(v) => {
                setInput(v);
                reset();
              }}
            />
            <button className="button full" disabled={!id || busy}>
              {busy ? "Calculating…" : "Calculate recommendation"}
            </button>
          </form>
          {error && (
            <div className="error" role="alert">
              {error}
            </div>
          )}
        </Card>
        <Card title="Recommendation">
          <Status empty={!decision && !busy} loading={busy && !decision}>
            {decision && <DecisionView decision={decision} />}
          </Status>
          {decision && (
            <>
              <div className="row wrap">
                <button
                  className="secondary"
                  disabled={busy}
                  onClick={() => void run("compare")}
                >
                  Compare policies
                </button>
                <button
                  className="secondary"
                  disabled={busy}
                  onClick={() => void run("sensitivity")}
                >
                  Scenario sensitivity
                </button>
                <Link
                  to={`/app/explain?forecast=${id}`}
                  className="text-button"
                >
                  Explain forecast →
                </Link>
                <Link
                  className="text-button"
                  to={`/app/copilot?forecast=${id}`}
                  state={{ inventory: input }}
                >
                  Ask Copilot
                </Link>
              </div>
              <form
                className="save-form"
                onSubmit={(e) => {
                  e.preventDefault();
                  void run("save");
                }}
              >
                <Field label="Scenario name">
                  <input
                    required
                    maxLength={120}
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                  />
                </Field>
                <button className="button" disabled={busy}>
                  Save scenario
                </button>
              </form>
              {success && (
                <p role="status" className="success">
                  {success}
                </p>
              )}
            </>
          )}
        </Card>
      </div>
      {pair.length > 0 && (
        <Card title="Matched policy comparison">
          <div className="two-grid">
            {pair.map((d) => (
              <div key={d.model} className="comparison">
                <h3>{modelName(d.model)}</h3>
                <dl className="detail-list">
                  <div>
                    <dt>Forecast</dt>
                    <dd>{number(d.point_forecast, 4)}</dd>
                  </div>
                  <div>
                    <dt>Suggested order</dt>
                    <dd>{number(d.inventory.final_order, 4)}</dd>
                  </div>
                  <div>
                    <dt>Expected cost</dt>
                    <dd>{number(d.inventory.expected_cost, 4)}</dd>
                  </div>
                  <div>
                    <dt>Estimated shortage risk</dt>
                    <dd>{percent(d.inventory.shortage_probability)}</dd>
                  </div>
                  <div>
                    <dt>Expected surplus</dt>
                    <dd>{number(d.inventory.expected_surplus, 4)}</dd>
                  </div>
                  <div>
                    <dt>Feasibility</dt>
                    <dd>{String(d.inventory.status)}</dd>
                  </div>
                </dl>
              </div>
            ))}
          </div>
        </Card>
      )}
      {sensitivity.length > 0 && (
        <Card title="Scenario sensitivity">
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Changed assumption</th>
                  <th>Order</th>
                  <th>Order change</th>
                  <th>Cost change</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {sensitivity.map((s, i) => (
                  <tr key={i}>
                    <td>
                      {Object.entries(s.modified_input)
                        .filter(([k, v]) => input[k as keyof Inventory] !== v)
                        .map(([k, v]) => `${k}: ${v}`)
                        .join(", ") || "No change"}
                    </td>
                    <td>{number(s.updated_order)}</td>
                    <td>{number(s.order_change)}</td>
                    <td>{number(s.cost_change)}</td>
                    <td>{s.status}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </>
  );
}
export function Explain() {
  const [url, setUrl] = useSearchParams(),
    id = url.get("forecast") || "";
  const [detail, setDetail] = useState(false);
  const q = useQuery({
    queryKey: ["explanation", id, detail],
    enabled: !!id,
    queryFn: ({ signal }) =>
      api<Explanation>(`/explanations/${id}${detail ? "/details" : ""}`, {
        signal,
      }),
    retry: false,
  });
  const data = q.data;
  const rows =
    data?.local?.features?.map((f) => ({
      label: f.label,
      value: f.contribution,
    })) ||
    data?.local?.contributions?.map((f) => ({
      label: `${f.lag_days} days prior`,
      value: f.contribution,
    })) ||
    [];
  return (
    <>
      <Header
        title="Explainable AI"
        description="Understand verified model behavior and the numerical replenishment decision."
        action={
          id ? (
            <Link className="button" to={`/app/copilot?forecast=${id}`}>
              Ask Copilot
            </Link>
          ) : undefined
        }
      />
      <Card title="Select a forecast">
        <ForecastPicker
          selected={id}
          onSelect={(v) => {
            setUrl(v ? { forecast: v } : {});
            setDetail(false);
          }}
        />
        <button
          className="button"
          disabled={!id || q.isFetching || (detail && !!q.data)}
          onClick={() => {
            if (detail) void q.refetch();
            else setDetail(true);
          }}
        >
          Load detailed attribution
        </button>
      </Card>
      <Status loading={q.isFetching} error={q.error} empty={!id}>
        {data && (
          <>
            <div className="three-grid">
              <MetricCard
                label="Forecast"
                value={number(data.forecast.point)}
              />
              <MetricCard
                label="Reference prediction"
                value={number(data.local?.reference)}
              />
              <MetricCard
                label="Attribution residual"
                value={number(data.local?.residual, 6)}
              />
            </div>
            <Card title="Model attribution" subtitle={data.local?.method}>
              <p>{data.local?.baseline}</p>
              {rows.length > 0 ? (
                <SignedChart rows={rows} />
              ) : (
                <p>Load detailed attribution to inspect signed effects.</p>
              )}
              {data.local?.clipping !== undefined && (
                <p>Clipping adjustment: {number(data.local.clipping, 5)}</p>
              )}
              {data.local?.passed !== undefined && (
                <p>
                  Fidelity test:{" "}
                  {data.local.passed ? "Passed" : "Tolerance exceeded"} ·{" "}
                  {data.local.steps} integration steps
                </p>
              )}
            </Card>
            <Card title="Inventory decision explanation">
              <p className="notice">{data.text}</p>
              <dl className="detail-list">
                {Object.entries(data.inventory)
                  .filter(
                    ([, v]) => typeof v === "number" || typeof v === "string",
                  )
                  .map(([k, v]) => (
                    <div key={k}>
                      <dt>{k.replaceAll("_", " ")}</dt>
                      <dd>
                        {typeof v === "number" ? number(v, 4) : String(v)}
                      </dd>
                    </div>
                  ))}
              </dl>
            </Card>
            <Card title="Reliability and provenance">
              <p>
                {data.forecast.target} · trained through{" "}
                {data.forecast.training_cutoff} · historical cutoff{" "}
                {data.forecast.history_cutoff}
              </p>
              <ul>
                {data.limitations.map((l) => (
                  <li key={l}>{l}</li>
                ))}
              </ul>
              <details>
                <summary>Calibration and reconstruction evidence</summary>
                <pre className="data-pre">
                  {JSON.stringify(
                    {
                      uncertainty: data.uncertainty,
                      reconstruction: data.reconstruction,
                    },
                    null,
                    2,
                  )}
                </pre>
              </details>
            </Card>
          </>
        )}
      </Status>
    </>
  );
}
export function Scenarios() {
  const [offset, setOffset] = useState(0),
    [editing, setEditing] = useState<Saved | null>(null),
    [deleting, setDeleting] = useState<Saved | null>(null),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false);
  const cache = useQueryClient();
  const q = useQuery({
    queryKey: ["scenarios", offset],
    queryFn: ({ signal }) =>
      api<Page<Saved>>(`/scenarios?limit=20&offset=${offset}`, { signal }),
  });
  async function edit(id: number) {
    try {
      setEditing(await api<Saved>(`/scenarios/${id}`));
      setError("");
    } catch (e) {
      setError(String(e));
    }
  }
  async function mutate(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      if (deleting) {
        await api(`/scenarios/${deleting.id}`, { method: "DELETE" });
        setDeleting(null);
      } else if (editing) {
        await api(`/scenarios/${editing.id}`, {
          method: "PATCH",
          body: JSON.stringify({ name: editing.name, inputs: editing.inputs }),
        });
        setEditing(null);
      }
      await cache.invalidateQueries({ queryKey: ["scenarios"] });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Request failed");
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <Header
        title="Saved scenarios"
        description="Review and revise your own inventory planning decisions."
        action={
          <Link className="button" to="/app/inventory">
            New scenario
          </Link>
        }
      />
      {error && (
        <div className="error" role="alert">
          {error}
        </div>
      )}
      <Card title="Your saved decisions">
        <Status
          loading={q.isLoading}
          error={q.error}
          empty={q.data?.items.length === 0}
        >
          {q.data && (
            <>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Name</th>
                      <th>Model</th>
                      <th>Order</th>
                      <th>Expected cost</th>
                      <th>Updated</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {q.data.items.map((s) => (
                      <tr key={s.id}>
                        <td>{s.name}</td>
                        <td>{modelName(s.result.model)}</td>
                        <td>{number(s.result.inventory.final_order, 4)}</td>
                        <td>{number(s.result.inventory.expected_cost)}</td>
                        <td>{s.modified_at.slice(0, 10)}</td>
                        <td>
                          <div className="row">
                            <button
                              className="text-button"
                              onClick={() => void edit(s.id)}
                            >
                              Edit
                            </button>
                            <button
                              className="text-button danger"
                              onClick={() => setDeleting(s)}
                            >
                              Delete
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <Pagination page={q.data} offset={offset} setOffset={setOffset} />
            </>
          )}
        </Status>
      </Card>
      {(editing || deleting) && (
        <dialog
          ref={(node) => {
            if (node && !node.open) node.showModal();
          }}
          aria-modal="true"
          aria-label={deleting ? "Delete scenario" : "Edit scenario"}
          className="dialog"
          onCancel={(e) => {
            e.preventDefault();
            setEditing(null);
            setDeleting(null);
          }}
        >
          <form onSubmit={mutate}>
            <h2>{deleting ? "Delete saved scenario?" : "Edit scenario"}</h2>
            {deleting ? (
              <p>Delete {deleting.name} permanently?</p>
            ) : (
              editing && (
                <>
                  <Field label="Scenario name">
                    <input
                      autoFocus
                      required
                      maxLength={120}
                      value={editing.name}
                      onChange={(e) =>
                        setEditing({ ...editing, name: e.target.value })
                      }
                    />
                  </Field>
                  <InventoryFields
                    value={editing.inputs}
                    onChange={(v) => setEditing({ ...editing, inputs: v })}
                  />
                  <p className="notice">
                    The following result is the last saved recommendation.
                    Saving changes recalculates it on the server.
                  </p>
                  <DecisionView decision={editing.result} />
                </>
              )
            )}
            <div className="row">
              <button
                type="button"
                className="secondary"
                onClick={() => {
                  setEditing(null);
                  setDeleting(null);
                }}
              >
                Cancel
              </button>
              <button className="button" disabled={busy}>
                {deleting ? "Delete scenario" : "Save changes"}
              </button>
            </div>
          </form>
        </dialog>
      )}
    </>
  );
}
