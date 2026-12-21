import { afterEach, expect, it, vi } from "vitest";
import {
  cleanup,
  render,
  screen,
  fireEvent,
  waitFor,
} from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { AuthProvider, useAuth } from "./auth";
import { api, setToken } from "./api";
function Harness() {
  const a = useAuth();
  return (
    <>
      <span>{a.user?.email || "Signed out"}</span>
      <button
        onClick={() =>
          void a.login("user@example.com", "test-password").catch(() => {})
        }
      >
        Login
      </button>
      <button onClick={() => void a.logout().catch(() => {})}>Logout</button>
      <button onClick={() => void api("/private").catch(() => {})}>
        Private
      </button>
    </>
  );
}
function start() {
  return render(
    <QueryClientProvider client={new QueryClient()}>
      <AuthProvider>
        <Harness />
      </AuthProvider>
    </QueryClientProvider>,
  );
}
const response = (body: unknown, status = 200) =>
  new Response(body === null ? null : JSON.stringify(body), { status });
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  setToken(null);
});
it("authenticates using the backend user and clears session on logout", async () => {
  const fetcher = vi
    .fn()
    .mockResolvedValueOnce(response({ access_token: "test", expires_in: 60 }))
    .mockResolvedValueOnce(
      response({ id: 1, email: "user@example.com", role: "planner" }),
    )
    .mockResolvedValueOnce(response(null, 204));
  vi.stubGlobal("fetch", fetcher);
  start();
  fireEvent.click(screen.getByRole("button", { name: "Login" }));
  await screen.findByText("user@example.com");
  fireEvent.click(screen.getByRole("button", { name: "Logout" }));
  await screen.findByText("Signed out");
  expect(fetcher.mock.calls[2][0]).toContain("/auth/logout");
});
it("clears credentials after an unauthorized response", async () => {
  const fetcher = vi
    .fn()
    .mockResolvedValueOnce(response({ access_token: "test", expires_in: 60 }))
    .mockResolvedValueOnce(
      response({ id: 1, email: "user@example.com", role: "planner" }),
    )
    .mockResolvedValueOnce(response({ error: "Invalid session" }, 401));
  vi.stubGlobal("fetch", fetcher);
  start();
  fireEvent.click(screen.getByRole("button", { name: "Login" }));
  await screen.findByText("user@example.com");
  fireEvent.click(screen.getByRole("button", { name: "Private" }));
  await screen.findByText("Signed out");
});
it("rejects login if the identity request fails", async () => {
  const fetcher = vi
    .fn()
    .mockResolvedValueOnce(response({ access_token: "test", expires_in: 60 }))
    .mockResolvedValueOnce(response({ error: "Unavailable" }, 503));
  vi.stubGlobal("fetch", fetcher);
  start();
  fireEvent.click(screen.getByRole("button", { name: "Login" }));
  await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(2));
  expect(screen.getByText("Signed out")).toBeTruthy();
});
it("clears state even if server logout fails", async () => {
  const fetcher = vi
    .fn()
    .mockResolvedValueOnce(response({ access_token: "test", expires_in: 60 }))
    .mockResolvedValueOnce(
      response({ id: 1, email: "user@example.com", role: "planner" }),
    )
    .mockRejectedValueOnce(new Error("network"));
  vi.stubGlobal("fetch", fetcher);
  start();
  fireEvent.click(screen.getByRole("button", { name: "Login" }));
  await screen.findByText("user@example.com");
  fireEvent.click(screen.getByRole("button", { name: "Logout" }));
  await screen.findByText("Signed out");
});

it("expires a session without persisting a credential", async () => {
  const fetcher = vi
    .fn()
    .mockResolvedValueOnce(response({ access_token: "test", expires_in: 0 }))
    .mockResolvedValueOnce(
      response({ id: 1, email: "user@example.com", role: "planner" }),
    );
  vi.stubGlobal("fetch", fetcher);
  start();
  fireEvent.click(screen.getByRole("button", { name: "Login" }));
  await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(2));
  await screen.findByText("Signed out");
  expect(localStorage.getItem("access_token")).toBeNull();
});
