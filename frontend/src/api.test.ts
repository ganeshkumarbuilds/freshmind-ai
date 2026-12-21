import { afterEach, describe, expect, it, vi } from "vitest";
import {
  api,
  ApiError,
  defaults,
  modelName,
  number,
  onUnauthorized,
  params,
  percent,
  post,
  setToken,
} from "./api";
afterEach(() => {
  vi.unstubAllGlobals();
  setToken(null);
  onUnauthorized(() => {});
});
describe("API boundary", () => {
  it("encodes filters without empty values", () => {
    expect(
      params({
        store_id: 0,
        product_id: "a b",
        model: "",
        category: undefined,
      }),
    ).toBe("?store_id=0&product_id=a+b");
    expect(params({})).toBe("");
  });
  it("uses an in-memory bearer credential and JSON body", async () => {
    const fetcher = vi
      .fn()
      .mockResolvedValue(
        new Response(JSON.stringify({ id: 1 }), { status: 201 }),
      );
    vi.stubGlobal("fetch", fetcher);
    setToken("test-token");
    expect(await post("/scenarios", { stock: 0.5 })).toEqual({ id: 1 });
    const [url, init] = fetcher.mock.calls[0];
    expect(url).toContain("/api/v1/scenarios");
    expect(init.headers.get("Authorization")).toBe("Bearer test-token");
    expect(init.headers.get("Content-Type")).toBe("application/json");
    expect(init.body).toBe('{"stock":0.5}');
  });
  it("clears sessions on authenticated 401 and preserves safe error", async () => {
    const expired = vi.fn();
    onUnauthorized(expired);
    setToken("test-token");
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue(
          new Response('{"error":"Expired"}', { status: 401 }),
        ),
    );
    await expect(api("/auth/me")).rejects.toMatchObject({
      status: 401,
      message: "Expired",
    });
    expect(expired).toHaveBeenCalledOnce();
  });
  it("does not clear sessions for unauthenticated failure", async () => {
    const expired = vi.fn();
    onUnauthorized(expired);
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response("invalid", { status: 401 })),
    );
    await expect(api("/auth/login")).rejects.toBeInstanceOf(ApiError);
    expect(expired).not.toHaveBeenCalled();
  });
  it("handles empty responses and cancellation", async () => {
    const fetcher = vi
      .fn()
      .mockResolvedValue(new Response(null, { status: 204 }));
    vi.stubGlobal("fetch", fetcher);
    const controller = new AbortController();
    expect(
      await api("/auth/logout", { signal: controller.signal }),
    ).toBeUndefined();
    controller.abort();
    expect(fetcher.mock.calls[0][1].signal.aborted).toBe(true);
  });
  it("propagates network errors", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("network")));
    await expect(api("/public/statistics")).rejects.toThrow("network");
  });
  it("formats only finite numeric values and preserves zeros", () => {
    expect(number(0)).toBe("0");
    expect(number(null)).toBe("Unavailable");
    expect(number(Infinity)).toBe("Unavailable");
    expect(percent(0.125)).toBe("12.5%");
    expect(percent(null)).toBe("Unavailable");
    expect(modelName("DL-B")).toBe("LSTM DL-B");
    expect(modelName("MA7")).toBe("MA7");
    expect(defaults.coverage).toBe(0.9);
  });
});
