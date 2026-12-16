import { test, expect } from '@playwright/test';

test.describe('M4.2: Document Domain Management Verification', () => {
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

  test('D1-01: Documents view navigation', async ({ page }) => {
    await page.getByRole('button', { name: 'Documents', exact: true }).click();

    // Should show Documents view
    await expect(page.locator('section.sl-library-view')).toBeVisible();
  });

  test('D1-02: Document cards display with metadata', async ({ page }) => {
    await page.getByRole('button', { name: 'Documents', exact: true }).click();
    await page.waitForTimeout(2000);

    // Document cards should exist
    const docCards = page.locator('.sl-doc');
    const count = await docCards.count();

    if (count > 0) {
      // First card should have metadata
      await expect(docCards.first()).toBeVisible();

      // Should have filename
      const filename = docCards.first().locator('strong');
      await expect(filename).toBeVisible();
    } else {
      // Should show empty state
      await expect(page.locator('text=No documents yet')).toBeVisible();
    }
  });

  test('D1-03: Domain edit button exists on documents', async ({ page }) => {
    await page.getByRole('button', { name: 'Documents', exact: true }).click();
    await page.waitForTimeout(2000);

    const docCards = page.locator('.sl-doc');
    const count = await docCards.count();

    if (count > 0) {
      // Edit buttons should exist
      const editButtons = page.locator('button:has-text("Edit")');
      const editCount = await editButtons.count();
      expect(editCount).toBeGreaterThan(0);
    }
  });

  test('D1-04: Unclassified document display', async ({ page }) => {
    await page.getByRole('button', { name: 'Documents', exact: true }).click();
    await page.waitForTimeout(2000);

    // Check for unclassified documents
    const unclassified = page.locator('text=Unclassified');
    const count = await unclassified.count();

    // Either unclassified documents exist or all documents are classified
    if (count > 0) {
      await expect(unclassified.first()).toBeVisible();
    }
  });

  test('D1-05: Document refresh functionality', async ({ page }) => {
    await page.getByRole('button', { name: 'Documents', exact: true }).click();

    // Refresh button should exist
    const refreshButton = page.getByRole('button', { name: 'Refresh' });
    await expect(refreshButton).toBeVisible();

    // Click refresh
    await refreshButton.click();

    // Should remain in Documents view
    await expect(page.locator('section.sl-library-view')).toBeVisible();
  });

  test('D1-06: Domain API endpoint accessible', async ({ page }) => {
    // Test that the domain API endpoints are accessible
    // First get documents to find a document ID
    const response = await page.request.get('http://127.0.0.1:8000/api/v1/documents');
    expect(response.ok()).toBeTruthy();

    const data = await response.json();
    if (data.documents && data.documents.length > 0) {
      const docId = data.documents[0].document_id;

      // Get domain for this document
      const domainResponse = await page.request.get(`http://127.0.0.1:8000/api/v1/documents/${docId}/domain`);
      expect(domainResponse.ok()).toBeTruthy();

      const domainData = await domainResponse.json();
      expect(domainData).toHaveProperty('document_id', docId);
      expect(domainData).toHaveProperty('domain');
    }
  });

  test('D1-07: Domain assignment, modification and removal', async ({ page, request }) => {
    // Get documents to find a document ID
    const response = await request.get('http://127.0.0.1:8000/api/v1/documents');
    expect(response.ok()).toBeTruthy();

    const data = await response.json();
    if (data.documents && data.documents.length > 0) {
      const docId = data.documents[0].document_id;

      // Get initial domain
      const getResponse = await request.get(`http://127.0.0.1:8000/api/v1/documents/${docId}/domain`);
      expect(getResponse.ok()).toBeTruthy();
      const getData = await getResponse.json();
      expect(getData).toHaveProperty('document_id', docId);
      expect(getData).toHaveProperty('domain');

      // Set domain to HR (using JSON body)
      const setResponse = await request.put(`http://127.0.0.1:8000/api/v1/documents/${docId}/domain`, {
        data: { domain: 'HR' },
        headers: { 'Content-Type': 'application/json' }
      });
      expect(setResponse.ok()).toBeTruthy();
      const setData = await setResponse.json();
      expect(setData).toHaveProperty('success', true);
      expect(setData).toHaveProperty('domain', 'HR');

      // Verify domain was set
      const verifyResponse = await request.get(`http://127.0.0.1:8000/api/v1/documents/${docId}/domain`);
      const verifyData = await verifyResponse.json();
      expect(verifyData.domain).toBe('HR');

      // Change domain to IT
      const changeResponse = await request.put(`http://127.0.0.1:8000/api/v1/documents/${docId}/domain`, {
        data: { domain: 'IT' },
        headers: { 'Content-Type': 'application/json' }
      });
      expect(changeResponse.ok()).toBeTruthy();
      const changeData = await changeResponse.json();
      expect(changeData.domain).toBe('IT');

      // Verify domain was changed
      const verifyChangeResponse = await request.get(`http://127.0.0.1:8000/api/v1/documents/${docId}/domain`);
      const verifyChangeData = await verifyChangeResponse.json();
      expect(verifyChangeData.domain).toBe('IT');

      // Remove domain (set to null)
      const removeResponse = await request.put(`http://127.0.0.1:8000/api/v1/documents/${docId}/domain`, {
        data: { domain: null },
        headers: { 'Content-Type': 'application/json' }
      });
      expect(removeResponse.ok()).toBeTruthy();
      const removeData = await removeResponse.json();
      expect(removeData.domain).toBeNull();

      // Verify domain was removed
      const verifyRemoveResponse = await request.get(`http://127.0.0.1:8000/api/v1/documents/${docId}/domain`);
      const verifyRemoveData = await verifyRemoveResponse.json();
      expect(verifyRemoveData.domain).toBeNull();
    }
  });
});