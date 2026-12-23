export type Model = "A" | "DL-B";
export type Page<T> = {
  items: T[];
  limit: number;
  offset: number;
  has_more: boolean;
};
export type User = { id: number; email: string; role: string };
export type Metric = {
  experiment: string;
  cohort: string;
  targets: number;
  wape: number;
  mae: number;
  rmse: number;
  bias: number;
  coverage_pct: number;
};
export type Policy = {
  policy: string;
  world: string;
  targets: number;
  total_cost: number;
  fill_rate: number;
};
export type Statistics = {
  series_count: number;
  stores: number;
  products: number;
  cities: number;
  forecast_date: string;
  history_cutoff: string;
  training_cutoff: string;
  development_metrics: Metric[];
  simulated_inventory: Policy[];
  explanations: { summary_rows: number };
  reconstruction: {
    observed_sales: number;
    estimated_demand: number;
    estimated_lost_demand: number;
    hourly_rows: number;
  };
};
export type History = {
  date: string;
  observations: number;
  observed_sales: number;
  reconstructed_demand: number;
  estimated_lost_demand: number;
  stockout_exposure: number;
  flagged_hours: number;
  selling_hours: number;
};
export type Forecast = {
  id: string;
  store_id: number;
  product_id: number;
  model: Model;
  model_version: string;
  forecast_date: string;
  history_cutoff: string;
  prediction: number;
  uncertainty: Record<string, number | string | boolean>;
  recommendation: Record<string, number | string | boolean>;
};
export type Inventory = {
  stock: number;
  incoming: number;
  incoming_eligible: boolean;
  shortage_cost: number;
  surplus_cost: number;
  minimum_order: number;
  maximum_order: number | null;
  capacity: number | null;
  increment: number | null;
  coverage: 0.8 | 0.9 | 0.95;
};
export type Decision = {
  forecast_id: string;
  model: Model;
  model_version: string;
  calibration_version: string;
  point_forecast: number;
  lower: number;
  upper: number;
  coverage: number;
  support: number;
  fallback: boolean;
  inventory: Record<string, number | string | boolean | null | string[]>;
  explanation: string;
  limitations: string;
};
export type Saved = {
  id: number;
  name: string;
  forecast_id: string;
  inputs: Inventory;
  result: Decision;
  created_at: string;
  modified_at: string;
};
export type Explanation = {
  forecast: {
    point: number;
    target: string;
    training_cutoff: string;
    history_cutoff: string;
    model_version: string;
    calibration_version: string;
  };
  local: {
    method: string;
    reference: number;
    prediction: number;
    residual: number;
    clipping?: number;
    passed?: boolean;
    steps?: number;
    baseline?: string;
    features?: { label: string; contribution: number }[];
    contributions?: {
      lag_days: number;
      contribution: number;
      availability: number;
    }[];
  };
  inventory: Decision["inventory"];
  uncertainty: Record<string, unknown>;
  text: string;
  limitations: string[];
  reconstruction: Record<string, unknown>;
};
export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}
let token: string | null = null;
let unauthorized: () => void = () => {};
export function setToken(value: string | null) {
  token = value;
}
export function onUnauthorized(fn: () => void) {
  unauthorized = fn;
}
export function params(values: Record<string, string | number | undefined>) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(values))
    if (v !== undefined && v !== "") p.set(k, String(v));
  return p.size ? `?${p}` : "";
}
export async function api<T>(
  path: string,
  init: RequestInit = {},
  timeoutMs = 30000,
): Promise<T> {
  const headers = new Headers(init.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (init.body) headers.set("Content-Type", "application/json");
  const timeout = AbortSignal.timeout(timeoutMs);
  const signal = init.signal
    ? AbortSignal.any([init.signal, timeout])
    : timeout;
  const response = await fetch(
    `${import.meta.env.VITE_API_BASE_URL || ""}/api/v1${path}`,
    { ...init, headers, signal },
  );
  if (!response.ok) {
    if (response.status === 401 && token) unauthorized();
    const data = await response.json().catch(() => ({}));
    throw new ApiError(
      response.status,
      typeof data.error === "string"
        ? data.error
        : `Request failed (${response.status})`,
    );
  }
  return response.status === 204
    ? (undefined as T)
    : ((await response.json()) as T);
}
export const post = <T>(path: string, body: unknown, timeoutMs = 30000) =>
  api<T>(path, { method: "POST", body: JSON.stringify(body) }, timeoutMs);
export const modelName = (model: string) =>
  ({
    A: "Ridge A",
    "DL-B": "LSTM DL-B",
    B: "Ridge B",
    C: "Ridge C",
    "DL-A": "LSTM DL-A",
  })[model] || model;
export const number = (value: unknown, digits = 2) =>
  typeof value === "number" && Number.isFinite(value)
    ? value.toLocaleString("en-US", { maximumFractionDigits: digits })
    : "Unavailable";
export const percent = (value: unknown) =>
  typeof value === "number" ? `${number(value * 100, 1)}%` : "Unavailable";
export const defaults: Inventory = {
  stock: 0.5,
  incoming: 0,
  incoming_eligible: true,
  shortage_cost: 3,
  surplus_cost: 1,
  minimum_order: 0,
  maximum_order: null,
  capacity: null,
  increment: null,
  coverage: 0.9,
};
