import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  Legend,
  BarChart,
  Bar,
  Cell,
  ReferenceLine,
} from "recharts";
import { number, type History, type Forecast } from "./api";

export function ForecastInterval({
  forecast,
  maximum,
}: {
  forecast: Forecast;
  maximum: number;
}) {
  const lower = Number(forecast.uncertainty.lower_90),
    upper = Number(forecast.uncertainty.upper_90);
  if (!Number.isFinite(lower) || !Number.isFinite(upper) || maximum <= 0)
    return null;
  return (
    <div
      className="interval-figure"
      role="img"
      aria-label={`90 percent forecast interval ${number(lower)} to ${number(upper)}, point ${number(forecast.prediction)}`}
    >
      <div className="interval-track">
        <div
          className="interval-band"
          style={{
            left: `${(lower / maximum) * 100}%`,
            width: `${((upper - lower) / maximum) * 100}%`,
          }}
        />
        <span
          className="interval-point"
          style={{ left: `${(forecast.prediction / maximum) * 100}%` }}
        />
      </div>
      <div className="interval-label">
        <span>0</span>
        <span>{number(maximum)}</span>
      </div>
    </div>
  );
}
export function HistoryChart({ rows }: { rows: History[] }) {
  return (
    <>
      <div
        className="chart"
        aria-label="Historical sales and reconstructed demand chart"
      >
        <ResponsiveContainer width="100%" height="100%">
          <LineChart
            data={rows}
            margin={{ top: 10, right: 15, left: 0, bottom: 0 }}
          >
            <CartesianGrid
              strokeDasharray="3 4"
              vertical={false}
              stroke="#e2e8e2"
            />
            <XAxis
              dataKey="date"
              tickFormatter={(v) => String(v).slice(5)}
              minTickGap={25}
            />
            <YAxis width={55} />
            <Tooltip />
            <Legend />
            <Line
              dataKey="observed_sales"
              name="Observed sales"
              stroke="#176745"
              strokeWidth={2.5}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              dataKey="reconstructed_demand"
              name="Reconstructed demand"
              stroke="#c68b47"
              strokeWidth={2.5}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <small className="muted">
        Normalized demand units · Daily historical observations
      </small>
    </>
  );
}
export function SignedChart({
  rows,
}: {
  rows: { label: string; value: number }[];
}) {
  return (
    <div className="chart" style={{ height: Math.max(240, rows.length * 22) }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ left: 5, right: 15 }}>
          <CartesianGrid strokeDasharray="3 4" horizontal={false} />
          <XAxis type="number" />
          <YAxis
            type="category"
            dataKey="label"
            width={125}
            tick={{ fontSize: 11 }}
          />
          <Tooltip />
          <ReferenceLine x={0} stroke="#64746b" />
          <Bar isAnimationActive={false} dataKey="value" name="Contribution">
            {rows.map((r, i) => (
              <Cell key={i} fill={r.value >= 0 ? "#176745" : "#b96a52"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
