import { expect, test } from "@playwright/test";

test("demo scenes, single/fullcast switch, character filter, and blind listening test", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto("./");

  await expect(page.getByRole("heading", { name: "Fullcast Demo" })).toBeVisible();
  await expect(page.getByText(/Phase 6.*not been implemented/i)).toBeVisible();
  await page.screenshot({ path: "e2e/screenshots/demo-desktop.png", fullPage: true });

  // Filter to one character
  await page.getByRole("button", { name: /Mrs\. Bennet/ }).click();
  await expect(page.locator(".line-row")).toHaveCount(4);
  await page.getByRole("button", { name: "All characters" }).click();
  await expect(page.locator(".line-row")).toHaveCount(8);

  // Switch between Full cast and Single narrator
  await page.getByRole("button", { name: "Single narrator" }).click();
  await expect(page.locator("audio")).toHaveAttribute("src", /single\.mp3$/);
  await page.getByRole("button", { name: "Full cast" }).click();
  await expect(page.locator("audio")).toHaveAttribute("src", /fullcast\.mp3$/);

  // Blind listening test hides intended emotions until export
  await page.getByRole("button", { name: "Listening Test (20 clips)" }).click();
  await expect(page.getByText("Blind Emotion Listening Test")).toBeVisible();
  await expect(page.locator(".clip-card")).toHaveCount(20);
  await expect(page.getByText(/intended:/)).toHaveCount(0);

  await page.getByLabel("Guessed emotion for clip_01").selectOption("neutral");
  await page.getByLabel("Naturalness for clip_01").selectOption("4");
  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export emotion-ratings.json" }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toBe("emotion-ratings.json");

  // Phone layout screenshot
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("button", { name: "5 Public-Domain Scenes" }).click();
  await page.screenshot({ path: "e2e/screenshots/demo-phone.png", fullPage: true });
});
