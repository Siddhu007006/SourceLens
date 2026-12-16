import { test, expect } from '@playwright/test';

test('Playwright smoke test - browser launches and navigates', async ({ page }) => {
  console.log('Starting Playwright smoke test');

  // Navigate to SourceLens
  await page.goto('http://localhost:3000');

  // Capture page title
  const title = await page.title();
  console.log('Page title:', title);

  // Capture page content
  const bodyText = await page.locator('body').textContent();
  console.log('Page body length:', bodyText?.length);

  // Check for navigation element
  const navButton = page.getByRole('button', { name: 'Chat' });
  const isVisible = await navButton.isVisible().catch(() => false);
  console.log('Chat button visible:', isVisible);

  // Capture console messages
  const consoleMessages: string[] = [];
  page.on('console', msg => {
    consoleMessages.push(`[${msg.type()}] ${msg.text()}`);
  });

  // Wait a moment for any console messages
  await page.waitForTimeout(2000);

  // Take screenshot
  await page.screenshot({ path: 'test-results/smoke-test-screenshot.png' });

  console.log('Console messages:', consoleMessages);

  // Basic assertion
  expect(title).toBeTruthy();
  expect(title).toBe('SourceLens');

  console.log('Smoke test completed');
});