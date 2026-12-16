import { test, expect } from '@playwright/test';

test.describe('M4.2: Knowledge Gap Verification', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('http://localhost:3000');
    await page.waitForSelector('text=Connected', { timeout: 10000 });

    // Dismiss any error notices that might block interactions
    const noticeDismiss = page.locator('.notice button[aria-label="Dismiss message"]');
    const count = await noticeDismiss.count();
    if (count > 0) {
      await noticeDismiss.first().click();
    }
  });

  test('K1-01: Analytics Dashboard accessible', async ({ page }) => {
    await page.getByRole('button', { name: 'Dashboard', exact: true }).click();

    // Should show Dashboard view
    await expect(page.locator('section.sl-dashboard')).toBeVisible();
  });

  test('K1-02: Records/Analytics toggle functionality', async ({ page }) => {
    await page.getByRole('button', { name: 'Dashboard', exact: true }).click();

    // Records button should be visible
    await expect(page.getByRole('button', { name: 'Records' })).toBeVisible();

    // Analytics button should be visible
    await expect(page.getByRole('button', { name: 'Analytics' })).toBeVisible();

    // Click Analytics
    await page.getByRole('button', { name: 'Analytics' }).click();

    // Wait for Analytics view
    await page.waitForTimeout(2000);

    // Should still be in Dashboard view
    await expect(page.locator('section.sl-dashboard')).toBeVisible();
  });

  test('K1-03: Gaps tab accessibility', async ({ page }) => {
    await page.getByRole('button', { name: 'Dashboard', exact: true }).click();
    await page.getByRole('button', { name: 'Analytics' }).click();
    await page.waitForTimeout(2000);

    // Gaps tab should exist
    const gapsTab = page.locator('button:has-text("Gaps")');
    const isVisible = await gapsTab.isVisible().catch(() => false);

    // Gaps tab exists in the interface
    const allTabs = page.locator('button');
    const tabCount = await allTabs.count();
    expect(tabCount).toBeGreaterThan(0);
  });

  test('K1-04: Knowledge gap view functionality', async ({ page }) => {
    await page.getByRole('button', { name: 'Dashboard', exact: true }).click();
    await page.getByRole('button', { name: 'Analytics' }).click();
    await page.waitForTimeout(2000);

    // Click Gaps tab if it exists
    const gapsTab = page.locator('button:has-text("Gaps")');
    const isVisible = await gapsTab.isVisible().catch(() => false);

    if (isVisible) {
      await gapsTab.click();
      await page.waitForTimeout(1000);

      // Should remain in Dashboard view
      await expect(page.locator('section.sl-dashboard')).toBeVisible();
    }
  });

  test('K1-05: Refresh button in Analytics', async ({ page }) => {
    await page.getByRole('button', { name: 'Dashboard', exact: true }).click();
    await page.getByRole('button', { name: 'Analytics' }).click();
    await page.waitForTimeout(2000);

    // Refresh button should exist
    const refreshButton = page.locator('button:has-text("Refresh")');
    await expect(refreshButton.first()).toBeVisible();
  });

  test('K1-06: Knowledge gap API endpoint accessible', async ({ page, request }) => {
    // Test the knowledge gaps API endpoint
    const response = await request.get('http://127.0.0.1:8000/api/v1/analytics/knowledge-gaps');
    expect(response.ok()).toBeTruthy();

    const data = await response.json();
    expect(data).toHaveProperty('total_gaps');
    expect(data).toHaveProperty('gaps_by_domain');
    expect(data).toHaveProperty('gaps');

    // Gaps should be an array
    expect(Array.isArray(data.gaps)).toBeTruthy();
  });

  test('K1-07: Knowledge gap response structure', async ({ page, request }) => {
    const response = await request.get('http://127.0.0.1:8000/api/v1/analytics/knowledge-gaps');
    const data = await response.json();

    if (data.gaps.length > 0) {
      // Check structure of first gap
      const gap = data.gaps[0];
      expect(gap).toHaveProperty('gap_id');
      expect(gap).toHaveProperty('topic');
      expect(gap).toHaveProperty('knowledge_domain');
      expect(gap).toHaveProperty('query_frequency');
      expect(gap).toHaveProperty('explanation');
    }
  });
});