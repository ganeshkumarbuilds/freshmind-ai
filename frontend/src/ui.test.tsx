import { afterEach, expect, it, vi } from "vitest";
import { cleanup, render, screen, fireEvent } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { AuthProvider } from "./auth";
import { Home, AuthPage } from "./public";
import { Status, Pagination } from "./components";
import { DecisionView, InventoryFields, Planner } from "./planning";
import { defaults, type Decision } from "./api";
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
const renderApp = (child: React.ReactNode, path = "/") =>
  render(
    <QueryClientProvider
      client={
        new QueryClient({ defaultOptions: { queries: { retry: false } } })
      }
    >
      <MemoryRouter initialEntries={[path]}>
        <AuthProvider>{child}</AuthProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
it("renders verified statistics from the public API", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          series_count: 50000,
          stores: 898,
          products: 865,
          explanations: { summary_rows: 100000 },
          development_metrics: [],
        }),
      ),
    ),
  );
  renderApp(<Home />);
  expect(await screen.findByText("50,000")).toBeTruthy();
  expect(screen.getByText("100,000")).toBeTruthy();
});
it("renders API errors, loading and empty states", () => {
  const { rerender } = render(<Status loading />);
  expect(screen.getByRole("status").textContent).toContain("Loading");
  rerender(<Status error={new Error("Unavailable")} />);
  expect(screen.getByRole("alert").textContent).toContain("Unavailable");
  rerender(<Status empty />);
  expect(screen.getByRole("status").textContent).toContain("No matching");
});
it("offers password visibility and native registration validation", () => {
  renderApp(<AuthPage register />);
  const input = screen.getByLabelText("Password") as HTMLInputElement;
  expect(input.minLength).toBe(12);
  fireEvent.click(screen.getByRole("button", { name: "Show password" }));
  expect(input.type).toBe("text");
  fireEvent.click(screen.getByRole("button", { name: "Hide password" }));
  expect(input.type).toBe("password");
});
it("paginates with backend limits", () => {
  const update = vi.fn();
  render(
    <Pagination
      page={{ items: [{}], limit: 20, offset: 20, has_more: true }}
      offset={20}
      setOffset={update}
    />,
  );
  fireEvent.click(screen.getByRole("button", { name: "Next" }));
  expect(update).toHaveBeenCalledWith(40);
  fireEvent.click(screen.getByRole("button", { name: "Previous" }));
  expect(update).toHaveBeenCalledWith(0);
});
it("preserves decimal inventory input and nullable constraints", () => {
  const change = vi.fn();
  render(<InventoryFields value={defaults} onChange={change} />);
  fireEvent.change(screen.getByLabelText("Usable starting stock"), {
    target: { value: "0.125" },
  });
  expect(change).toHaveBeenCalledWith({ ...defaults, stock: 0.125 });
  fireEvent.change(screen.getByLabelText("Capacity"), {
    target: { value: "1.5" },
  });
  expect(change).toHaveBeenCalledWith({ ...defaults, capacity: 1.5 });
  fireEvent.change(screen.getByLabelText("Nominal coverage"), {
    target: { value: "0.95" },
  });
  expect(change).toHaveBeenCalledWith({ ...defaults, coverage: 0.95 });
});
it("renders genuine zero-order and infeasible decision values", () => {
  const d: Decision = {
    forecast_id: "id",
    model: "A",
    model_version: "v",
    calibration_version: "c",
    point_forecast: 0,
    lower: 0,
    upper: 1,
    coverage: 0.9,
    support: 5,
    fallback: false,
    inventory: {
      final_order: 0,
      status: "feasible",
      expected_cost: 0,
      shortage_probability: 0,
    },
    explanation: "Verified explanation",
    limitations: "Normalized units",
  };
  const { rerender } = render(<DecisionView decision={d} />);
  expect(screen.getByText("Suggested order")).toBeTruthy();
  expect(screen.getByText("Verified explanation")).toBeTruthy();
  expect(screen.getByText("feasible")).toBeTruthy();
  rerender(
    <DecisionView
      decision={{
        ...d,
        inventory: { final_order: null, status: "infeasible" },
      }}
    />,
  );
  expect(screen.getByText("infeasible")).toBeTruthy();
});

it("submits planner assumptions and displays server-confirmed outcomes", async () => {
  const id = "00000000-0000-0000-0000-000000000001";
  const forecast = {
    id,
    store_id: 0,
    product_id: 4,
    model: "A",
    prediction: 2,
    uncertainty: {},
    recommendation: {},
  };
  const decision = {
    forecast_id: id,
    model: "A",
    model_version: "v",
    calibration_version: "c",
    point_forecast: 2,
    lower: 1,
    upper: 3,
    coverage: 0.9,
    support: 100,
    fallback: false,
    inventory: {
      final_order: 1.25,
      status: "feasible",
      expected_cost: 0.4,
      shortage_probability: 0.2,
    },
    explanation: "Server recommendation",
    limitations: "Normalized units",
  };
  const fetcher = vi.fn(async (url: string) => {
    let body: unknown = forecast;
    if (url.includes("/forecasts?"))
      body = { items: [forecast], limit: 20, offset: 0, has_more: false };
    else if (url.endsWith("/inventory/recommend")) body = decision;
    else if (url.endsWith("/inventory/compare"))
      body = { comparison: [decision, { ...decision, model: "DL-B" }] };
    else if (url.endsWith("/inventory/sensitivity"))
      body = {
        scenarios: [
          {
            modified_input: { ...defaults, stock: 1 },
            updated_order: 0.75,
            order_change: -0.5,
            cost_change: 0,
            status: "feasible",
          },
        ],
      };
    else if (url.endsWith("/scenarios")) body = { id: 1 };
    return new Response(JSON.stringify(body));
  });
  vi.stubGlobal("fetch", fetcher);
  renderApp(<Planner />, `/app/inventory?forecast=${id}`);
  await screen.findByText("Choose a forecast");
  fireEvent.change(screen.getByLabelText("Usable starting stock"), {
    target: { value: "0.75" },
  });
  fireEvent.click(
    screen.getByRole("button", { name: "Calculate recommendation" }),
  );
  await screen.findByText("Server recommendation");
  fireEvent.click(screen.getByRole("button", { name: "Compare policies" }));
  await screen.findByText("Matched policy comparison");
  fireEvent.click(screen.getByRole("button", { name: "Scenario sensitivity" }));
  await screen.findByRole("heading", { name: "Scenario sensitivity" });
  fireEvent.change(screen.getByLabelText("Scenario name"), {
    target: { value: "Test scenario" },
  });
  fireEvent.click(screen.getByRole("button", { name: "Save scenario" }));
  await screen.findByText("Scenario saved.");
  expect(
    fetcher.mock.calls.some(([url]) => url.endsWith("/inventory/recommend")),
  ).toBe(true);
});
