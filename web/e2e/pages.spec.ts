import { expect, test } from "@playwright/test";

import { footerLinks, nav } from "../src/content/site";

const pages = ["/", ...nav.map((l) => l.href), ...footerLinks.map((l) => l.href)];

for (const path of pages) {
  test(`${path} loads with a title and no errors`, async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => m.type() === "error" && errors.push(m.text()));

    const res = await page.goto(path);
    expect(res?.status()).toBe(200);
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    await expect(page.getByRole("contentinfo")).toBeVisible(); // footer
    expect(errors).toEqual([]);
  });
}

test("menu links reach their pages", async ({ page, isMobile }) => {
  await page.goto("/");
  for (const { href, label } of nav) {
    if (isMobile) await page.getByRole("button", { name: "Open menu" }).click();
    await page.getByRole("navigation").getByRole("link", { name: label, exact: true }).first().click();
    await expect(page).toHaveURL(href);
  }
});

test("FAQ answers open when clicked", async ({ page }) => {
  await page.goto("/faq");
  const q = page.getByRole("button", { name: "Does it work for doubles?" });
  await q.click();
  await expect(page.getByText("Yes, singles and doubles are both supported.")).toBeVisible();
});

test("filming guide shows docs/FILMING.md", async ({ page }) => {
  await page.goto("/filming-guide");
  await expect(page.getByRole("heading", { name: "Where to put the camera" })).toBeVisible();
});

test("demo replay loads the example match", async ({ page }) => {
  await page.goto("/replay");
  await expect(page.getByText(/\d+ rallies/)).toBeVisible({ timeout: 15_000 });
  await expect(page.locator("canvas")).toBeVisible();
});
