import { afterEach, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import CopilotPage, { Reply } from "./copilot";
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
const answer = {
  operation: "forecast",
  answer: "Verified forecast [T1]",
  citations: [
    {
      id: "T1",
      title: "Published forecast",
      section: "Forecast",
      excerpt: "Verified record",
      scope: "June 6 unlabeled",
    },
  ],
  blocks: [
    {
      kind: "forecast",
      title: "Forecast result",
      data: {
        prediction: 2.375,
        model: "A",
        uncertainty: { lower: 1, upper: 3 },
      },
    },
  ],
  clarification: false,
  provider: "local",
  retrieval: "none",
  limitations: ["Normalized units"],
};
it("renders exact structured values and source evidence as text", () => {
  render(<Reply answer={answer} />);
  expect(screen.getAllByText("2.375").length).toBeGreaterThan(0);
  expect(screen.getByText("Verified forecast [T1]")).toBeTruthy();
  expect(screen.getByText("[T1] Published forecast")).toBeTruthy();
  expect(screen.getByText("Verified record")).toBeTruthy();
});
it("creates a conversation, retries the same request identifier and renders a server-confirmed answer", async () => {
  let conversation = false,
    asked = false;
  const requestIds: string[] = [];
  const fetcher = vi.fn(async (url: string, init?: RequestInit) => {
    let data: unknown;
    if (url.endsWith("/copilot/status"))
      data = {
        enabled: true,
        provider_available: false,
        model: null,
        knowledge: { chunks: 188, documents: 17 },
        pgvector: false,
      };
    else if (url.includes("/forecasts?"))
      data = { items: [], limit: 20, offset: 0, has_more: false };
    else if (url.endsWith("/conversations") && init?.method === "POST") {
      conversation = true;
      data = { id: "c1", title: "Retail planning", created_at: "2024-06-06" };
    } else if (url.endsWith("/conversations"))
      data = conversation
        ? [{ id: "c1", title: "Retail planning", created_at: "2024-06-06" }]
        : [];
    else if (url.endsWith("/questions")) {
      requestIds.push(JSON.parse(String(init?.body)).request_id);
      if (requestIds.length === 1)
        return new Response(JSON.stringify({ error: "Worker unavailable" }), {
          status: 503,
        });
      asked = true;
      data = {
        id: "t1",
        question: "Forecast question",
        response: answer,
        elapsed_ms: 10,
        created_at: "2024-06-06",
      };
    } else
      data = {
        id: "c1",
        title: "Retail planning",
        created_at: "2024-06-06",
        turns: asked
          ? [
              {
                id: "t1",
                question: "Forecast question",
                response: answer,
                elapsed_ms: 10,
                created_at: "2024-06-06",
              },
            ]
          : [],
      };
    return new Response(JSON.stringify(data));
  });
  vi.stubGlobal("fetch", fetcher);
  render(
    <QueryClientProvider
      client={
        new QueryClient({ defaultOptions: { queries: { retry: false } } })
      }
    >
      <MemoryRouter>
        <CopilotPage />
      </MemoryRouter>
    </QueryClientProvider>,
  );
  await screen.findByText(/External generation is unavailable/);
  fireEvent.click(screen.getByRole("button", { name: "New conversation" }));
  await screen.findByText("Retail planning");
  fireEvent.change(screen.getByLabelText("Ask a question"), {
    target: { value: "Forecast question" },
  });
  fireEvent.click(screen.getByRole("button", { name: "Send" }));
  await screen.findByText("Worker unavailable");
  fireEvent.click(screen.getByRole("button", { name: "Send" }));
  await screen.findByText("Verified forecast [T1]");
  expect(requestIds).toHaveLength(2);
  expect(requestIds[0]).toBe(requestIds[1]);
  expect(screen.getAllByText("2.375").length).toBeGreaterThan(0);
});
