import { useState, type FormEvent } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import {
  api,
  params,
  number,
  percent,
  modelName,
  type History,
  type Forecast,
  type Page,
  type Statistics,
  type Metric,
  type Policy,
  type Saved,
} from "./api";
import {
  Card,
  Header,
  MetricCard,
  Status,
  Field,
  ForecastTable,
  Pagination,
} from "./components";
import { HistoryChart, SignedChart, ForecastInterval } from "./charts";
type Overview = {
  models: {
    model: string;
    forecasts: number;
    total_prediction: number;
    total_reference_order: number;
    mean_estimated_shortage_probability: number;
  }[];
  forecast_date: string;
};
type Performance = { forecast_metrics: Metric[]; policy_metrics: Policy[] };
export function ModelPerformance({ compact = false }: { compact?: boolean }) {
  const q = useQuery({
    queryKey: ["performance"],
    queryFn: ({ signal }) =>
      api<Performance>("/dashboard/model-performance", { signal }),
  });
  return (
    <>
      {!compact && (
        <Header
          title="Model performance"
          description="Chronological development benchmarks and simulated inventory policies."
        />
      )}
      <Status loading={q.isLoading} error={q.error}>
        {q.data && (
          <div className="stack">
            {["all", "unflagged_proxy"].map((cohort) => (
              <Card
                key={cohort}
                title={
                  cohort === "all"
                    ? "Observed-sales development WAPE"
                    : "Fully unflagged demand-proxy WAPE"
                }
                subtitle={
                  cohort === "all"
                    ? "Development accuracy against fulfilled sales."
                    : "Proxy target only; latent demand is not directly observed."
                }
              >
                <SignedChart
                  rows={q.data.forecast_metrics
                    .filter((m) => m.cohort === cohort)
                    .map((m) => ({
                      label: modelName(m.experiment),
                      value: m.wape,
                    }))}
                />
                <div className="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>WAPE</th>
                        <th>MAE</th>
                        <th>Targets</th>
                      </tr>
                    </thead>
                    <tbody>
                      {q.data.forecast_metrics
                        .filter((m) => m.cohort === cohort)
                        .map((m) => (
                          <tr key={m.experiment}>
                            <td>{modelName(m.experiment)}</td>
                            <td>{number(m.wape)}%</td>
                            <td>{number(m.mae)}</td>
                            <td>{number(m.targets, 0)}</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </Card>
            ))}
            <Card
              title="Simulated inventory policies"
              subtitle="3:1 shortage-to-surplus cost ratio; normalized cost units."
            >
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Policy</th>
                      <th>World</th>
                      <th>Total cost</th>
                      <th>Fill rate</th>
                    </tr>
                  </thead>
                  <tbody>
                    {q.data.policy_metrics.map((p, i) => (
                      <tr key={i}>
                        <td>{p.policy}</td>
                        <td>{p.world}</td>
                        <td>{number(p.total_cost)}</td>
                        <td>{number(p.fill_rate)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
            <p className="notice">
              Ridge A is the observed-sales champion. DL-B is the provisional
              demand-aware candidate. These are development and simulation
              results, with final evaluation reserved.
            </p>
          </div>
        )}
      </Status>
    </>
  );
}
export function OverviewPage() {
  const [model, setModel] = useState("A");
  const overview = useQuery({
    queryKey: ["overview"],
    queryFn: ({ signal }) => api<Overview>("/dashboard/overview", { signal }),
  });
  const stats = useQuery({
    queryKey: ["public"],
    queryFn: ({ signal }) => api<Statistics>("/public/statistics", { signal }),
  });
  const trend = useQuery({
    queryKey: ["trend"],
    queryFn: ({ signal }) =>
      api<{ history: History[] }>(
        "/dashboard/trends?start=2024-05-23&end=2024-06-05",
        { signal },
      ),
  });
  const risk = useQuery({
    queryKey: ["risk", model],
    queryFn: ({ signal }) =>
      api<Page<Forecast>>(
        "/dashboard/stockout-risk" + params({ model, limit: 5 }),
        { signal },
      ),
  });
  const saved = useQuery({
    queryKey: ["scenarios", 0],
    queryFn: ({ signal }) => api<Page<Saved>>("/scenarios?limit=5", { signal }),
  });
  const chosen = overview.data?.models.find((m) => m.model === model);
  return (
    <>
      <Header
        title="Retail overview"
        description="Your planning workspace for the verified June 6, 2024 publication."
        action={
          <Field label="Forecast model">
            <select value={model} onChange={(e) => setModel(e.target.value)}>
              <option value="A">Ridge A</option>
              <option value="DL-B">LSTM DL-B</option>
            </select>
          </Field>
        }
      />
      <Status
        loading={overview.isLoading || stats.isLoading}
        error={overview.error || stats.error}
      >
        <div className="metrics-grid">
          <MetricCard
            label="Published forecasts"
            value={number(
              overview.data?.models.reduce((n, m) => n + m.forecasts, 0),
              0,
            )}
            detail="Two model populations"
          />
          <MetricCard
            label="Observed historical sales"
            value={number(stats.data?.reconstruction.observed_sales, 0)}
            detail="Reconstruction artifact scope"
          />
          <MetricCard
            label="Estimated demand"
            value={number(stats.data?.reconstruction.estimated_demand, 0)}
            detail="Reconstructed historical demand"
          />
          <MetricCard
            label="Mean estimated shortage risk"
            value={percent(chosen?.mean_estimated_shortage_probability)}
            detail={`${modelName(model)} · reference scenario`}
          />
        </div>
      </Status>
      <div className="dashboard-grid">
        <Card
          title="Demand activity"
          subtitle="Recent historical daily totals through June 5"
        >
          <Status
            loading={trend.isLoading}
            error={trend.error}
            empty={!trend.data?.history.length}
          >
            {trend.data && <HistoryChart rows={trend.data.history} />}
          </Status>
          <Link to="/app/demand" className="text-button">
            Explore demand analytics →
          </Link>
        </Card>
        <Card title="Forecasting evidence" subtitle="Development validation">
          <Status loading={stats.isLoading} error={stats.error}>
            {stats.data?.development_metrics
              .filter((m) => m.experiment === model || m.experiment === "MA7")
              .map((m) => (
                <div
                  className="evidence-row"
                  key={`${m.experiment}-${m.cohort}`}
                >
                  <span>
                    {modelName(m.experiment)}
                    <small>
                      {m.cohort === "all"
                        ? "Observed sales"
                        : "Unflagged proxy"}
                    </small>
                  </span>
                  <strong>{number(m.wape)}%</strong>
                </div>
              ))}
          </Status>
          <Link className="text-button" to="/app/performance">
            View benchmarks →
          </Link>
          <h3 className="mt-6">Simulated inventory</h3>
          {stats.data?.simulated_inventory.map((p, i) => (
            <div className="evidence-row" key={i}>
              <span>{p.policy}</span>
              <strong>{number(p.total_cost)}</strong>
            </div>
          ))}
        </Card>
      </div>
      <Card
        title="High-risk store-product series"
        subtitle="Estimated shortage probability under the published reference scenario"
      >
        <Status loading={risk.isLoading} error={risk.error}>
          {risk.data && <ForecastTable rows={risk.data.items} />}
        </Status>
        <Link to="/app/forecasts" className="text-button">
          Explore all forecasts →
        </Link>
      </Card>
      <Card title="Recent saved scenarios">
        <Status
          loading={saved.isLoading}
          error={saved.error}
          empty={saved.data?.items.length === 0}
        >
          {saved.data?.items.map((s) => (
            <div className="evidence-row" key={s.id}>
              <span>{s.name}</span>
              <strong>{number(s.result.inventory.final_order)} units</strong>
            </div>
          ))}
        </Status>
        <Link to="/app/scenarios" className="text-button">
          Manage scenarios →
        </Link>
      </Card>
    </>
  );
}
export function Demand() {
  const [draft, setDraft] = useState({
      store_id: "0",
      product_id: "4",
      category: "",
      start: "2024-05-23",
      end: "2024-06-05",
    }),
    [filter, setFilter] = useState(draft);
  const q = useQuery({
    queryKey: ["history", filter],
    queryFn: ({ signal }) =>
      api<{ history: History[] }>("/dashboard/trends" + params(filter), {
        signal,
      }),
  });
  const rows = q.data?.history || [];
  return (
    <>
      <Header
        title="Demand analytics"
        description="Explore recorded sales, estimated demand and historical stockout exposure."
      />
      <Card>
        <form
          className="filters"
          onSubmit={(e: FormEvent) => {
            e.preventDefault();
            setFilter({ ...draft });
          }}
        >
          {(
            ["store_id", "product_id", "category", "start", "end"] as const
          ).map((k, i) => (
            <Field
              key={k}
              label={
                [
                  "Store ID",
                  "Product ID",
                  "Category ID",
                  "Start date",
                  "End date",
                ][i]
              }
            >
              <input
                type={i < 3 ? "number" : "date"}
                min={i < 3 ? "0" : "2024-03-28"}
                max={i < 3 ? undefined : "2024-06-05"}
                value={draft[k]}
                onChange={(e) => setDraft({ ...draft, [k]: e.target.value })}
              />
            </Field>
          ))}
          <button className="button">Apply filters</button>
        </form>
      </Card>
      <Status loading={q.isLoading} error={q.error} empty={!rows.length}>
        <div className="metrics-grid">
          <MetricCard
            label="Observed sales"
            value={number(rows.reduce((a, r) => a + r.observed_sales, 0))}
          />
          <MetricCard
            label="Reconstructed demand"
            value={number(rows.reduce((a, r) => a + r.reconstructed_demand, 0))}
          />
          <MetricCard
            label="Estimated lost demand"
            value={number(
              rows.reduce((a, r) => a + r.estimated_lost_demand, 0),
            )}
          />
          <MetricCard
            label="Stockout exposure"
            value={percent(
              rows.reduce((a, r) => a + r.flagged_hours, 0) /
                rows.reduce((a, r) => a + r.selling_hours, 0),
            )}
          />
        </div>
        <Card title="Daily demand trend">
          <HistoryChart rows={rows} />
        </Card>
        <Card title="Daily historical observations">
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Date</th>
                  <th>Observed sales</th>
                  <th>Estimated demand</th>
                  <th>Estimated lost demand</th>
                  <th>Stockout exposure</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.date}>
                    <td>{r.date}</td>
                    <td>{number(r.observed_sales)}</td>
                    <td>{number(r.reconstructed_demand)}</td>
                    <td>{number(r.estimated_lost_demand)}</td>
                    <td>{percent(r.stockout_exposure)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </Status>
      <p className="notice">
        Reconstruction is estimated using historical availability evidence.
        Daily summaries do not establish hourly reliability; supported hourly
        evidence is available on detailed explanations.
      </p>
    </>
  );
}
export function Forecasts() {
  const [draft, setDraft] = useState({
      store_id: "",
      product_id: "",
      category: "",
      model: "",
      sort: "key",
      forecast_date: "2024-06-06",
    }),
    [filter, setFilter] = useState(draft),
    [offset, setOffset] = useState(0),
    [selected, setSelected] = useState<Forecast | null>(null);
  const q = useQuery({
    queryKey: ["forecasts", filter, offset],
    queryFn: ({ signal }) =>
      api<Page<Forecast>>(
        "/forecasts" + params({ ...filter, offset, limit: 20 }),
        { signal },
      ),
  });
  const compare = useQuery({
    queryKey: ["forecast-pair", selected?.store_id, selected?.product_id],
    enabled: !!selected,
    queryFn: ({ signal }) =>
      api<Page<Forecast>>(
        "/forecasts" +
          params({
            store_id: selected?.store_id,
            product_id: selected?.product_id,
            limit: 10,
          }),
        { signal },
      ),
  });
  return (
    <>
      <Header
        title="Forecast explorer"
        description="Compare calibrated next-day predictions for June 6, 2024."
      />
      <Card>
        <form
          className="filters"
          onSubmit={(e) => {
            e.preventDefault();
            setOffset(0);
            setFilter({ ...draft });
            setSelected(null);
          }}
        >
          {(["store_id", "product_id", "category"] as const).map((k, i) => (
            <Field key={k} label={["Store ID", "Product ID", "Category ID"][i]}>
              <input
                type="number"
                min="0"
                placeholder="All"
                value={draft[k]}
                onChange={(e) => setDraft({ ...draft, [k]: e.target.value })}
              />
            </Field>
          ))}
          <Field label="Model">
            <select
              value={draft.model}
              onChange={(e) => setDraft({ ...draft, model: e.target.value })}
            >
              <option value="">All models</option>
              <option value="A">Ridge A</option>
              <option value="DL-B">LSTM DL-B</option>
            </select>
          </Field>
          <Field label="Sort">
            <select
              value={draft.sort}
              onChange={(e) => setDraft({ ...draft, sort: e.target.value })}
            >
              <option value="key">Store ID</option>
              <option value="prediction_desc">Forecast high to low</option>
              <option value="risk_desc">Shortage risk high to low</option>
            </select>
          </Field>
          <Field label="Forecast date">
            <input type="date" readOnly value={draft.forecast_date} />
          </Field>
          <button className="button">Search forecasts</button>
        </form>
      </Card>
      <Card title="Published forecast records">
        <Status
          loading={q.isLoading}
          error={q.error}
          empty={q.data?.items.length === 0}
        >
          {q.data && (
            <>
              <ForecastTable rows={q.data.items} select={setSelected} />
              <Pagination page={q.data} offset={offset} setOffset={setOffset} />
            </>
          )}
        </Status>
      </Card>
      {selected && (
        <Card
          title={`Store ${selected.store_id} · Product ${selected.product_id}`}
          subtitle="Matched model comparison · normalized units"
        >
          <Status loading={compare.isLoading} error={compare.error}>
            {compare.data && (
              <div className="two-grid">
                {compare.data.items.map((f) => (
                  <div className="comparison" key={f.id}>
                    <h3>{modelName(f.model)}</h3>
                    <p>
                      {f.model === "A"
                        ? "Observed fulfilled sales"
                        : "Estimated latent demand"}
                    </p>
                    <strong className="big-number">
                      {number(f.prediction)}
                    </strong>
                    <p>
                      90% interval: {number(f.uncertainty.lower_90)} –{" "}
                      {number(f.uncertainty.upper_90)}
                    </p>
                    <ForecastInterval
                      forecast={f}
                      maximum={Math.max(
                        ...compare.data.items.map((item) =>
                          Number(item.uncertainty.upper_90),
                        ),
                        0.000001,
                      )}
                    />
                    <p>
                      Calibration support: {number(f.uncertainty.support, 0)}
                    </p>
                    <p>Training cutoff: May 29 · history: {f.history_cutoff}</p>
                    <Link
                      className="button"
                      to={`/app/inventory?forecast=${f.id}`}
                    >
                      Open planner
                    </Link>{" "}
                    <Link
                      className="text-button"
                      to={`/app/explain?forecast=${f.id}`}
                    >
                      Explain
                    </Link>
                    <Link
                      className="text-button"
                      to={`/app/copilot?forecast=${f.id}`}
                    >
                      Ask Copilot
                    </Link>
                  </div>
                ))}
              </div>
            )}
          </Status>
        </Card>
      )}
    </>
  );
}
