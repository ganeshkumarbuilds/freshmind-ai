import { test, expect, type Page } from "@playwright/test";
import { randomUUID } from "node:crypto";
import { mkdirSync } from "node:fs";
import { resolve } from "node:path";
const shotDir = process.env.FRESHMIND_E2E_SCREENSHOT_DIR
  ? resolve(process.env.FRESHMIND_E2E_SCREENSHOT_DIR, "phase14")
  : "../reports/phase14-screenshots";
const apiUrl = (path: string) =>
  new URL(
    path,
    process.env.FRESHMIND_E2E_API_URL ?? "http://127.0.0.1:8000",
  ).toString();
test("verified planner journey and responsive pages", async ({
  page,
  request,
}) => {
  mkdirSync(shotDir, { recursive: true });
  const issues: string[] = [];
  page.on("pageerror", (e) => issues.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error") issues.push(m.text());
  });
  page.on("response", (r) => {
    if (r.status() >= 400)
      issues.push("HTTP " + r.status() + " " + new URL(r.url()).pathname);
  });
  page.on("requestfailed", (r) => {
    if (r.failure()?.errorText !== "net::ERR_ABORTED")
      issues.push(r.failure()?.errorText || "request failed");
  });
  const email = `phase14-${randomUUID()}@example.com`,
    password = `Test-${randomUUID()}`;
  async function shot(name: string) {
    for (const width of [768, 1024]) {
      await page.setViewportSize({ width, height: 900 });
      await expect
        .poll(() =>
          page.evaluate(
            () => document.documentElement.scrollWidth <= window.innerWidth,
          ),
        )
        .toBe(true);
    }
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.screenshot({
      path: `${shotDir}/${name}-desktop.png`,
      fullPage: true,
      animations: "disabled",
    });
    await page.setViewportSize({ width: 390, height: 844 });
    await expect
      .poll(() =>
        page.evaluate(
          () => document.documentElement.scrollWidth <= window.innerWidth,
        ),
      )
      .toBe(true);
    await page.screenshot({
      path: `${shotDir}/${name}-mobile.png`,
      fullPage: true,
      animations: "disabled",
    });
    await page.setViewportSize({ width: 1440, height: 900 });
  }
  async function nav(label: string) {
    await page
      .getByRole("navigation", { name: "Planner navigation" })
      .getByRole("link", { name: label, exact: true })
      .click();
  }
  async function heading(name: string) {
    await expect(
      page.getByRole("heading", { name, exact: true }),
    ).toBeVisible();
  }
  await page.goto("/");
  await expect(page.getByText("50,000", { exact: true })).toBeVisible();
  await shot("homepage");
  await page.getByRole("link", { name: "Log in", exact: true }).click();
  await heading("Welcome back");
  await shot("login");
  await page.getByRole("link", { name: "Create account", exact: true }).click();
  await heading("Create your account");
  await shot("registration");
  await page.getByLabel("Email address").fill(email);
  await page.getByLabel("Password", { exact: true }).fill(password);
  await page.getByRole("button", { name: "Create account" }).click();
  await heading("Retail overview");
  await expect(page.getByText("100,000", { exact: true })).toBeVisible();
  await expect(
    page.getByText("Recent historical daily totals through June 5"),
  ).toBeVisible();
  await page.locator(".recharts-surface").first().waitFor();
  await shot("dashboard");
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("button", { name: "Open navigation" }).click();
  await expect(
    page
      .getByRole("navigation", { name: "Planner navigation" })
      .getByRole("link", { name: "Demand analytics", exact: true }),
  ).toBeInViewport();
  await page.getByRole("button", { name: "Close menu" }).click();
  await page.setViewportSize({ width: 1440, height: 900 });
  await nav("Demand analytics");
  await heading("Demand analytics");
  await expect(page.getByRole("table")).toBeVisible();
  await shot("demand");
  await nav("Forecasts");
  await heading("Forecast explorer");
  await page
    .getByRole("spinbutton", { name: "Store ID", exact: true })
    .fill("0");
  await page
    .getByRole("spinbutton", { name: "Product ID", exact: true })
    .fill("4");
  await page.getByRole("button", { name: "Search forecasts" }).click();
  await expect(
    page.getByRole("row").filter({ hasText: "Product 4" }),
  ).toHaveCount(2);
  await page
    .getByRole("button", { name: "Select", exact: true })
    .first()
    .click();
  await expect(page.getByRole("link", { name: "Open planner" })).toHaveCount(2);
  await shot("forecasts");
  await page.getByRole("link", { name: "Open planner" }).first().click();
  await heading("Inventory planner");
  await page.getByLabel("Usable starting stock").fill("0.75");
  const recommendation = page.waitForResponse(
    (r) =>
      r.url().endsWith("/api/v1/inventory/recommend") && r.status() === 200,
  );
  await page.getByRole("button", { name: "Calculate recommendation" }).click();
  const actual = (await (await recommendation).json()).inventory
    .final_order as number;
  await expect(
    page.getByText("Suggested order", { exact: true }),
  ).toBeVisible();
  await expect(page.locator(".decision-hero").first()).toContainText(
    actual.toLocaleString("en-US", { maximumFractionDigits: 4 }),
  );
  await page.getByRole("button", { name: "Compare policies" }).click();
  await heading("Matched policy comparison");
  await shot("inventory");
  await page.getByLabel("Scenario name").fill("Browser verification");
  await page.getByRole("button", { name: "Save scenario" }).click();
  await expect(page.getByText("Scenario saved.")).toBeVisible();
  await page.getByRole("link", { name: "Explain forecast →" }).click();
  await heading("Explainable AI");
  await page.getByRole("button", { name: "Load detailed attribution" }).click();
  await expect(page.locator(".recharts-surface")).toBeVisible();
  await shot("explainability");
  const neural = page
    .getByLabel("Published forecast")
    .locator("option")
    .filter({ hasText: "LSTM DL-B" });
  await page
    .getByLabel("Published forecast")
    .selectOption((await neural.getAttribute("value")) || "");
  await page.getByRole("button", { name: "Load detailed attribution" }).click();
  await expect(page.getByText(/Fidelity test:/)).toBeVisible();
  await shot("neural-explainability");
  await nav("Saved scenarios");
  await heading("Saved scenarios");
  await expect(
    page.getByText("Browser verification", { exact: true }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Edit", exact: true }).click();
  await page
    .getByRole("dialog")
    .getByLabel("Scenario name")
    .fill("Browser verification revised");
  await page.getByRole("button", { name: "Save changes" }).click();
  await expect(
    page.getByText("Browser verification revised", { exact: true }),
  ).toBeVisible();
  await shot("scenarios");
  const other = `phase14-${randomUUID()}@example.com`;
  const second = await request.post(apiUrl("/api/v1/auth/register"), {
    data: { email: other, password },
  });
  expect(second.status()).toBe(201);
  const login = await request.post(apiUrl("/api/v1/auth/login"), {
    data: { email: other, password },
  });
  expect(login.status()).toBe(200);
  const credential = (await login.json()).access_token;
  const ownLogin = await request.post(apiUrl("/api/v1/auth/login"), {
    data: { email, password },
  });
  const ownToken = (await ownLogin.json()).access_token;
  const own = await request.get(apiUrl("/api/v1/scenarios"), {
    headers: { Authorization: `Bearer ${ownToken}` },
  });
  const scenario = (await own.json()).items[0];
  const ownScenario = await request.get(
    apiUrl(`/api/v1/scenarios/${scenario.id}`),
    { headers: { Authorization: `Bearer ${ownToken}` } },
  );
  expect(ownScenario.status()).toBe(200);
  expect((await ownScenario.json()).name).toBe("Browser verification revised");
  const foreign = await request.get(apiUrl(`/api/v1/scenarios/${scenario.id}`), {
    headers: { Authorization: `Bearer ${credential}` },
  });
  expect(foreign.status()).toBe(404);
  const foreignList = await request.get(apiUrl("/api/v1/scenarios"), {
    headers: { Authorization: `Bearer ${credential}` },
  });
  expect((await foreignList.json()).items).toHaveLength(0);
  await request.post(apiUrl("/api/v1/auth/logout"), {
    headers: { Authorization: `Bearer ${credential}` },
  });
  await request.post(apiUrl("/api/v1/auth/logout"), {
    headers: { Authorization: `Bearer ${ownToken}` },
  });
  await page.getByRole("button", { name: "Delete", exact: true }).click();
  await page.getByRole("button", { name: "Delete scenario" }).click();
  await expect(
    page.getByText("Browser verification revised", { exact: true }),
  ).toHaveCount(0);
  await nav("Model performance");
  await heading("Model performance");
  await expect(page.getByText("Observed-sales development WAPE")).toBeVisible();
  await shot("performance");
  await nav("Settings");
  await heading("Settings");
  await page
    .getByRole("button", { name: "Log out", exact: true })
    .last()
    .click();
  await heading("Welcome back");
  await page.goto("/app");
  await heading("Welcome back");
  expect(issues).toEqual([]);
});
