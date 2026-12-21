import { expect, test } from "@playwright/test";

test("full workflow: import, cast, review, emotion, phase6 notice, theme, screenshots", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto("/");

  // Import view
  await expect(page.getByRole("heading", { name: "Import a book" })).toBeVisible();
  await page.screenshot({ path: "e2e/screenshots/desktop-import-light.png", fullPage: true });

  await page.getByRole("button", { name: "Import book" }).click();
  await expect(page.getByRole("heading", { name: /Cast —/ })).toBeVisible();
  await page.screenshot({ path: "e2e/screenshots/desktop-cast-light.png", fullPage: true });

  // Who said this? keyboard review
  await page.getByRole("button", { name: "3. Who said this?" }).click();
  await expect(page.getByRole("heading", { name: "Who said this?" })).toBeVisible();
  await page.screenshot({ path: "e2e/screenshots/desktop-review-light.png", fullPage: true });
  await page.locator(".choice-btn").first().click();
  await expect(page.getByRole("status")).toContainText("Assigned");

  // Emotions & Strong emotion Fast-mode-only notice
  await page.getByRole("button", { name: "4. Emotions" }).click();
  await expect(page.getByText(/Strong emotion \(Chatterbox q4\):/)).toBeVisible();

  // Generate view disables Strong emotion in Low Memory mode
  await page.getByRole("button", { name: "5. Generate" }).click();
  await page.getByLabel("Memory mode").selectOption("low");
  await expect(page.locator("#strong-select")).toBeDisabled();

  // Dark theme toggle & screenshot
  await page.getByRole("button", { name: "Toggle theme" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page.screenshot({ path: "e2e/screenshots/desktop-generate-dark.png", fullPage: true });

  // Listen & Export view
  await page.getByRole("button", { name: "6. Listen & Export" }).click();
  await expect(page.getByRole("heading", { name: /Listen & export/ })).toBeVisible();

  // Phone layout screenshot
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("button", { name: "Toggle theme" }).click();
  await page.getByRole("button", { name: "3. Who said this?" }).click();
  await page.screenshot({ path: "e2e/screenshots/phone-review-light.png", fullPage: true });
});
