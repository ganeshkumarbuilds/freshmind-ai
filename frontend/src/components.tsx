import { useState, type ReactNode, type FormEvent } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link, useLocation } from "react-router-dom";
import {
  Leaf,
  ChevronLeft,
  ChevronRight,
  AlertCircle,
  ArrowUpRight,
} from "lucide-react";

import {
  api,
  params,
  number,
  modelName,
  type Page,
  type Forecast,
} from "./api";

export function Brand() {
  const { pathname } = useLocation();
  const destination = pathname.startsWith("/app") ? "/app" : "/";

  return (
    <Link className="brand" to={destination}>
      <span className="brand-mark">
        <Leaf size={22} />
      </span>
      FreshMind<span className="brand-ai">AI</span>
    </Link>
  );
}

export function Header({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <header className="page-heading">
      <div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      {action}
    </header>
  );
}
export function Card({
  title,
  children,
  subtitle,
}: {
  title?: string;
  children: ReactNode;
  subtitle?: string;
}) {
  return (
    <section className="panel">
      {title && <h2>{title}</h2>}
      {subtitle && <p className="muted">{subtitle}</p>}
      {children}
    </section>
  );
}
export function MetricCard({
  label,
  value,
  detail,
}: {
  label: string;
  value: ReactNode;
  detail?: string;
}) {
  return (
    <div className="panel metric">
      <div className="muted">{label}</div>
      <strong>{value}</strong>
      {detail && <small>{detail}</small>}
    </div>
  );
}
export function Status({
  loading,
  error,
  empty,
  children,
}: {
  loading?: boolean;
  error?: unknown;
  empty?: boolean;
  children?: ReactNode;
}) {
  if (loading)
    return (
      <div className="skeleton" role="status">
        Loading verified data…
      </div>
    );
  if (error)
    return (
      <div className="error" role="alert">
        <AlertCircle size={18} />
        {error instanceof Error ? error.message : "Data unavailable"}
      </div>
    );
  if (empty)
    return (
      <div className="empty" role="status">
        No matching records. Adjust your filters.
      </div>
    );
  return <>{children}</>;
}
export function Field({
  label,
  children,
}: {
  label: string;
  children: ReactNode;
}) {
  return (
    <label className="field">
      <span>{label}</span>
      {children}
    </label>
  );
}
export function Pagination({
  page,
  offset,
  setOffset,
}: {
  page?: Page<unknown>;
  offset: number;
  setOffset: (value: number) => void;
}) {
  return (
    <div className="pagination">
      <button
        className="secondary"
        disabled={!offset}
        onClick={() => setOffset(Math.max(0, offset - (page?.limit || 20)))}
      >
        <ChevronLeft size={16} /> Previous
      </button>
      <span>
        {offset + 1}–{offset + (page?.items.length || 0)}
      </span>
      <button
        className="secondary"
        disabled={!page?.has_more}
        onClick={() => setOffset(offset + (page?.limit || 20))}
      >
        Next <ChevronRight size={16} />
      </button>
    </div>
  );
}
export function ForecastTable({
  rows,
  select,
}: {
  rows: Forecast[];
  select?: (f: Forecast) => void;
}) {
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Store / product</th>
            <th>Model</th>
            <th>Forecast</th>
            <th>90% interval</th>
            <th>Shortage risk</th>
            <th>Action</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((f) => (
            <tr key={f.id}>
              <td>
                <strong>Store {f.store_id}</strong>
                <small>Product {f.product_id}</small>
              </td>
              <td>{modelName(f.model)}</td>
              <td>{number(f.prediction)}</td>
              <td>
                {number(f.uncertainty.lower_90)} –{" "}
                {number(f.uncertainty.upper_90)}
              </td>
              <td>
                {number(Number(f.recommendation.shortage_probability) * 100, 1)}
                %
              </td>
              <td>
                {select ? (
                  <button className="text-button" onClick={() => select(f)}>
                    Select
                  </button>
                ) : (
                  <Link
                    className="text-button"
                    to={`/app/inventory?forecast=${f.id}`}
                  >
                    Plan <ArrowUpRight size={15} />
                  </Link>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
export function ForecastPicker({
  selected,
  onSelect,
}: {
  selected: string;
  onSelect: (id: string) => void;
}) {
  const [store, setStore] = useState("0"),
    [product, setProduct] = useState("4"),
    [filter, setFilter] = useState({ store_id: "0", product_id: "4" });
  const q = useQuery({
    queryKey: ["picker", filter],
    queryFn: ({ signal }) =>
      api<Page<Forecast>>("/forecasts" + params({ ...filter, limit: 20 }), {
        signal,
      }),
  });
  return (
    <div>
      <form
        className="filters"
        onSubmit={(e: FormEvent) => {
          e.preventDefault();
          setFilter({ store_id: store, product_id: product });
        }}
      >
        <Field label="Store ID">
          <input
            type="number"
            min="0"
            value={store}
            onChange={(e) => setStore(e.target.value)}
          />
        </Field>
        <Field label="Product ID">
          <input
            type="number"
            min="0"
            value={product}
            onChange={(e) => setProduct(e.target.value)}
          />
        </Field>
        <button className="secondary">Find forecasts</button>
      </form>
      <Status
        loading={q.isLoading}
        error={q.error}
        empty={q.data?.items.length === 0}
      >
        {q.data && (
          <Field label="Published forecast">
            <select value={selected} onChange={(e) => onSelect(e.target.value)}>
              <option value="">Choose a forecast</option>
              {selected && !q.data.items.some((f) => f.id === selected) && (
                <option value={selected}>Selected forecast</option>
              )}
              {q.data.items.map((f) => (
                <option key={f.id} value={f.id}>
                  Store {f.store_id} · Product {f.product_id} ·{" "}
                  {modelName(f.model)} · {number(f.prediction)}
                </option>
              ))}
            </select>
          </Field>
        )}
      </Status>
    </div>
  );
}
