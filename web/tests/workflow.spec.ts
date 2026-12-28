import { test, expect } from "@playwright/test";
test("Check CDF interval from the actual strike grid", async ({ page }) => {
  await page.goto("/");
  const data = await (await page.request.get("/api/v1/analyze")).json();
  await page.getByLabel("Lower strike", { exact: true }).press("Home");
  await page.getByLabel("Upper strike", { exact: true }).press("End");
  const g = data.extra.cdf_grid;
  await expect(page.getByTestId("bounds")).toContainText(
    "$" + g.strikes[0].toLocaleString("en-US"),
  );
});
