import { test, expect, Page } from '@playwright/test';
import path from 'path';
import fs from 'fs';

const FIXTURES_DIR = path.join(__dirname, 'fixtures');
// Fixture-based tests are deterministic and do not require live Gemini/SQLite.
test.beforeEach(async ({ page }) => {
  await page.route('**/api/v1/conversations?*', route => route.fulfill({ json: { conversations: [], total: 0 } }));
  await page.setViewportSize({width:1440,height:900});
});

// Helper to load fixture
function loadFixture(filename: string) {
  return JSON.parse(fs.readFileSync(path.join(FIXTURES_DIR, filename), 'utf-8'));
}

// Helper to intercept API and return fixture
async function mockAPI(page: Page, endpoint: string, fixture: any, status = 200) {
  await page.route(`**/api/v1/${endpoint}`, route => {
    route.fulfill({
      status,
      contentType: 'application/json',
      body: JSON.stringify(fixture)
    });
  });
}

test.describe('FE-01: React 19 Compatibility & Page Load', () => {
  test('FE01-01: Homepage renders without white screen', async ({ page }) => {
    const documents = loadFixture('documents.json');
    await mockAPI(page, 'documents', documents);

    await page.goto('/');

    // Page should have header
    await expect(page.locator('header.app-header')).toBeVisible();

    // Check for main content
    await expect(page.locator('main.app-shell')).toBeVisible();

    // Check header text - Updated for SourceLens
    await expect(page.locator('h1:has-text("SourceLens")')).toBeVisible();

    // Screenshot
    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE01-01-homepage-rendered.png', fullPage: true });
  });

  test('FE01-02: Markdown renders correctly', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse = loadFixture('query-response.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', queryResponse);

    await page.goto('/');

    // Submit a query
    await page.locator('textarea#question').fill('What is the capital of France?');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    // Wait for answer
    await page.waitForSelector('text=The capital of France');

    // Check markdown bold rendering
    const boldText = page.locator('strong:has-text("Paris")');
    await expect(boldText).toBeVisible();

    // Check citation markers are clickable buttons now
    await expect(page.locator('.citation-badge').first()).toBeVisible();
  });
});

test.describe('FE-02: Application Shell', () => {
  test('FE02-01: Header displays correctly', async ({ page }) => {
    const documents = loadFixture('documents.json');
    await mockAPI(page, 'documents', documents);

    await page.goto('/');

    const header = page.locator('header.app-header');
    await expect(header).toBeVisible();
    await expect(page.locator('h1:has-text("SourceLens")')).toBeVisible();
    await expect(page.locator('text=Ask. Explore. Understand.')).toBeVisible();

    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE02-01-header.png' });
  });

  test('FE02-02: Backend connectivity indicator shows connected', async ({ page }) => {
    const documents = loadFixture('documents.json');
    await mockAPI(page, 'documents', documents);

    await page.goto('/');

    // Wait for connectivity check
    await page.waitForTimeout(1000);

    // Should show connected - Updated text
    const indicator = page.locator('text=Connected');
    await expect(indicator).toBeVisible();
  });

  test('FE02-03: Two-panel layout renders', async ({ page }) => {
    const documents = loadFixture('documents.json');
    await mockAPI(page, 'documents', documents);

    await page.goto('/');

    // Check for SOURCE LIBRARY panel - Updated terminology
    await expect(page.getByRole('complementary', {name:'Workspace navigation'})).toBeVisible();
    await expect(page.getByRole('button',{name:'Documents',exact:true})).toBeVisible();

    // Check for CONVERSATION panel - Updated terminology
    await expect(page.getByRole('region',{name:'Conversation'})).toBeVisible();
    await expect(page.locator('.sl-conversation-heading')).toBeVisible();

    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE02-03-two-panel-layout.png', fullPage: true });
  });

  test('FE02-04: Backend disconnected shows red indicator', async ({ page }) => {
    // Mock failed API call
    await page.route('**/api/v1/documents', route => route.abort());

    await page.goto('/');

    // Wait for connectivity check
    await page.waitForTimeout(1000);

    // Should show Disconnected - Updated text
    const indicator = page.locator('text=Disconnected');
    await expect(indicator).toBeVisible();
  });
});

test.describe('FE-03: Knowledge Base Management', () => {
  test('FE03-01: Knowledge Base panel header shows document count', async ({ page }) => {
    const documents = loadFixture('documents.json');
    await mockAPI(page, 'documents', documents);

    await page.goto('/');
    await page.getByRole('button',{name:'Documents',exact:true}).click();

    await expect(page.getByText('2 indexed sources',{exact:true})).toBeVisible();
  });

  test('FE03-02: Document cards display metadata', async ({ page }) => {
    const documents = loadFixture('documents.json');
    await mockAPI(page, 'documents', documents);

    await page.goto('/');
    await page.getByRole('button',{name:'Documents',exact:true}).click();

    // Check first document card
    await expect(page.locator('text=test-document.pdf')).toBeVisible();
    await expect(page.locator('text=15 chunks')).toBeVisible();

    // Check document type badge
    await expect(page.locator('.sl-doc').first().getByText(/PDF ·/)).toBeVisible();

    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE03-02-document-cards.png' });
  });

  test('FE03-03: Select documents updates counter', async ({ page }) => {
    const documents = loadFixture('documents.json');
    await mockAPI(page, 'documents', documents);

    await page.goto('/');
    await page.getByRole('button',{name:'Documents',exact:true}).click();

    // Click first document checkbox
    await page.locator('.sl-doc').first().locator('input[type="checkbox"]').check();

    // Should show "1 selected"
    await expect(page.locator('.selection-note')).toContainText('1 selected');

    // Click second document checkbox
    await page.locator('.sl-doc').nth(1).locator('input[type="checkbox"]').check();

    // Should show "2 selected"
    await expect(page.locator('.selection-note')).toContainText('2 selected');
  });

  test('FE03-13: Empty state shows message', async ({ page }) => {
    await mockAPI(page, 'documents', { documents: [], total: 0 });

    await page.goto('/');
    await page.getByRole('button',{name:'Documents',exact:true}).click();

    await expect(page.locator('text=No documents yet')).toBeVisible();
  });

  test('FE03-14: Single continuous document view scrolling', async ({ page }) => {
    // Create many documents to test scrolling
    const manyDocs = {
      documents: Array.from({ length: 20 }, (_, i) => ({
        document_id: `doc-${i}`,
        filename: `document-${i}.pdf`,
        file_type: 'pdf',
        chunk_count: 10,
        size_bytes: 50000,
        created_at: new Date().toISOString()
      })),
      total: 20
    };

    await mockAPI(page, 'documents', manyDocs);
    await page.goto('/');
    await page.getByRole('button',{name:'Documents',exact:true}).click();

    // Sidebar should be scrollable
    const sidebar = page.getByRole('region',{name:'Documents library'});
    await expect(sidebar).toBeVisible();

    // Check that sidebar has overflow-y: auto
    const overflowY = await sidebar.evaluate(el => window.getComputedStyle(el).overflowY);
    expect(overflowY).toBe('auto');
  });
});

test.describe('FE-04: Query Resolution', () => {
  test('FE04-01: Query panel header visible', async ({ page }) => {
    const documents = loadFixture('documents.json');
    await mockAPI(page, 'documents', documents);

    await page.goto('/');

    // Updated terminology
    await expect(page.getByRole('region',{name:'Conversation'})).toBeVisible();
    await expect(page.locator('.sl-conversation-heading')).toBeVisible();
  });

  test('FE04-02: Selection note updates when documents selected', async ({ page }) => {
    const documents = loadFixture('documents.json');
    await mockAPI(page, 'documents', documents);

    await page.goto('/');

    await page.getByRole('button',{name:'Documents',exact:true}).click();
    // Initially shows no selection
    await expect(page.locator('.selection-note')).toContainText('No selection');

    // Select a document
    await page.locator('.sl-doc').first().locator('input[type="checkbox"]').check();

    // Should show scoped message
    await expect(page.locator('.selection-note')).toContainText('1 selected');
  });

  test('FE04-03: Query input field has placeholder', async ({ page }) => {
    const documents = loadFixture('documents.json');
    await mockAPI(page, 'documents', documents);

    await page.goto('/');

    const textarea = page.locator('textarea#question');
    await expect(textarea).toHaveAttribute('placeholder', /Ask about your sources/i);
  });

  test('FE04-04: Submit query shows loading state', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse = loadFixture('query-response.json');

    await mockAPI(page, 'documents', documents);

    // Delay the response to see loading state
    await page.route('**/api/v1/query', async route => {
      await new Promise(resolve => setTimeout(resolve, 1000));
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(queryResponse)
      });
    });

    await page.goto('/');

    await page.locator('textarea#question').fill('Test question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    // Should show loading message - Updated text
    await expect(page.locator('text=Working…')).toBeVisible();

    // Check that only spinner rotates, not text
    const loader = page.locator('.loader');
    await expect(loader).toBeVisible();
  });

  test('FE04-05: Automatic composer height adjustment', async ({ page }) => {
    const documents = loadFixture('documents.json');
    await mockAPI(page, 'documents', documents);

    await page.goto('/');

    const textarea = page.locator('textarea#question');

    // Initial height should be minimal
    const initialHeight = await textarea.evaluate(el => el.scrollHeight);

    // Type multiple lines
    await textarea.fill('Line 1\nLine 2\nLine 3\nLine 4\nLine 5');

    // Height should increase
    await page.waitForTimeout(100);
    const expandedHeight = await textarea.evaluate(el => el.scrollHeight);

    expect(expandedHeight).toBeGreaterThan(initialHeight);
  });

  test('FE04-07: Conversation history stacks Q&A pairs', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse = loadFixture('query-response.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', queryResponse);

    await page.goto('/');

    // First question
    await page.locator('textarea#question').fill('First question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();
    await page.waitForSelector('text=The capital of France');

    // Second question
    await page.locator('textarea#question').fill('Second question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();
    await expect(page.locator('.turn')).toHaveCount(2);

    // Should have multiple turns
    const turns = page.locator('.turn');
    const count = await turns.count();
    expect(count).toBeGreaterThanOrEqual(2);

    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE04-07-conversation-history.png', fullPage: true });
  });

  test('FE04-08: New conversation clears history', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse = loadFixture('query-response.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', queryResponse);

    await page.goto('/');

    // Submit a question
    await page.locator('textarea#question').fill('Test question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();
    await page.waitForSelector('text=The capital of France');

    // Start new conversation
    await page.locator('button:has-text("New conversation")').click();

    // History should be cleared
    await expect(page.locator('.turn')).not.toBeVisible();
    await expect(page.locator('text=What would you like to know?')).toBeVisible();
  });
});

test.describe('FE-05/06: Answer Presentation & Citations', () => {
  test('FE0506-01: Answer text renders with markdown', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse = loadFixture('query-response.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', queryResponse);

    await page.goto('/');

    await page.locator('textarea#question').fill('What is the capital of France?');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    await page.waitForSelector('text=The capital of France');

    // Check bold text renders
    const boldText = page.locator('strong:has-text("Paris")');
    await expect(boldText).toBeVisible();

    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE0506-01-markdown-answer.png' });
  });

  test('FE0506-02: Citation markers are clickable', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse = loadFixture('query-response.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', queryResponse);

    await page.goto('/');

    await page.locator('textarea#question').fill('Test question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    await page.waitForSelector('.citation-badge', { timeout: 10000 });

    // Citation badges should be clickable buttons
    const citationBadge = page.locator('.citation-badge').first();
    await expect(citationBadge).toBeVisible();

    // Check it's a button element
    await expect(citationBadge).toHaveAttribute('type', 'button');
  });

  test('FE0506-03: View evidence button opens drawer', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse = loadFixture('query-response-with-transparency.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', queryResponse);

    await page.goto('/');

    await page.locator('textarea#question').fill('Test question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    await page.waitForSelector('button:has-text("View evidence")');

    // Click View evidence button
    await page.locator('button:has-text("View evidence")').click();

    // Evidence drawer should open
    await expect(page.locator('.sl-evidence')).toBeVisible();
    await expect(page.locator('text=Evidence & transparency')).toBeVisible();

    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE0506-03-evidence-drawer.png', fullPage: true });
  });

  test('FE0506-04: Citation click opens drawer and scrolls to chunk', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse = loadFixture('query-response-with-transparency.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', queryResponse);

    await page.goto('/');

    await page.locator('textarea#question').fill('Test question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    await page.waitForSelector('.citation-badge');

    // Click first citation
    await page.locator('.citation-badge').first().click();

    // Drawer should open
    await expect(page.locator('.sl-evidence')).toBeVisible();

    // A chunk should be selected
    await page.waitForSelector('.chunk-selected', { timeout: 2000 });
    await expect(page.locator('.chunk-selected')).toBeVisible();

    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE0506-04-citation-navigation.png', fullPage: true });
  });
});

test.describe('FE-07: Evidence Drawer & Transparency', () => {
  test('FE07-01: Evidence drawer shows stage filters', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse = loadFixture('query-response-with-transparency.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', queryResponse);

    await page.goto('/');

    await page.locator('textarea#question').fill('Test question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    // Open drawer
    await page.waitForSelector('button:has-text("View evidence")');
    await page.locator('button:has-text("View evidence")').click();

    await page.waitForSelector('.sl-evidence');

    // Check all stage filters are present
    await expect(page.locator('.sl-stages button:has-text("Cited")')).toBeVisible();
    await expect(page.locator('.sl-stages button:has-text("Context")')).toBeVisible();
    await expect(page.locator('.sl-stages button:has-text("Reranked")')).toBeVisible();
    await expect(page.locator('.sl-stages button:has-text("Retrieved")')).toBeVisible();

    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE07-01-stage-filters.png' });
  });

  test('FE07-02: Grounding status badge shown', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse = loadFixture('query-response.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', queryResponse);

    await page.goto('/');

    await page.locator('textarea#question').fill('Test question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    await page.waitForSelector('.grounding-tag');

    await expect(page.locator('.grounding-tag')).toBeVisible();
  });

  test('FE07-03: Confidence indicator shown', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse = loadFixture('query-response.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', queryResponse);

    await page.goto('/');

    await page.locator('textarea#question').fill('Test question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    await page.waitForSelector('.confidence-tag');

    await expect(page.locator('.confidence-tag')).toBeVisible();
  });

  test('FE07-04: Stage filtering changes displayed chunks', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse = loadFixture('query-response-with-transparency.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', queryResponse);

    await page.goto('/');

    await page.locator('textarea#question').fill('Test question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    // Open drawer
    await page.waitForSelector('button:has-text("View evidence")');
    await page.locator('button:has-text("View evidence")').click();
    await page.waitForSelector('.sl-evidence');

    // Click Retrieved filter
    await page.locator('.sl-stages button:has-text("Retrieved")').click();

    // Chunks should be visible
    const chunks = page.locator('.chunk-card');
    const count = await chunks.count();
    expect(count).toBeGreaterThan(0);

    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE07-04-stage-filtering.png' });
  });

  test('FE07-05: Chunk expansion shows full text', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse = loadFixture('query-response-with-transparency.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', queryResponse);

    await page.goto('/');

    await page.locator('textarea#question').fill('Test question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    // Open drawer
    await page.locator('button:has-text("View evidence")').click();
    await page.waitForSelector('.sl-evidence');

    // Click expand button on first chunk
    const expandButton = page.locator('.chunk-expand-btn').first();
    await expandButton.click();

    // Should show "Show less" button
    await expect(page.locator('text=Show less')).toBeVisible();

    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE07-05-chunk-expansion.png' });
  });

  test('FE07-06: Transparency scores displayed correctly', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse = loadFixture('query-response-with-transparency.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', queryResponse);

    await page.goto('/');

    await page.locator('textarea#question').fill('Test question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    // Open drawer
    await page.locator('button:has-text("View evidence")').click();
    await page.waitForSelector('.sl-evidence');

    // Check similarity scores are shown
    await expect(page.locator('.sl-score').first()).toHaveText(`Cosine: ${queryResponse.transparency.cited_chunks[0].retrieval_score.toFixed(4)}`);

    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE07-06-transparency-scores.png' });
  });

  test('FE07-07: Drawer closes via overlay and X button', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse = loadFixture('query-response-with-transparency.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', queryResponse);

    await page.goto('/');

    await page.locator('textarea#question').fill('Test question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    // Open drawer
    await page.locator('button:has-text("View evidence")').click();
    await page.waitForSelector('.sl-evidence');

    // Click X button to close
    await page.locator('.drawer-header button[aria-label="Close evidence panel"]').click();

    // Drawer should close
    await expect(page.locator('.sl-evidence')).not.toBeVisible();

    // Open again
    await page.locator('button:has-text("View evidence")').click();
    await page.waitForSelector('.sl-evidence');

    // Desktop panel is docked, not an overlay. Escape must close it.
    await page.keyboard.press('Escape');

    // Drawer should close
    await expect(page.locator('.sl-evidence')).not.toBeVisible();
  });
});

test.describe('FE-08: Clarification', () => {
  test('FE08-02: Clarification form displays', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const clarification = loadFixture('clarification-response.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', clarification);

    await page.goto('/');

    await page.locator('textarea#question').fill('What is the capital?');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    await page.waitForSelector('.clarification-form', { timeout: 10000 });

    // Check clarification form exists
    await expect(page.locator('.clarification-form')).toBeVisible();
    await expect(page.locator('textarea[placeholder="Provide clarification…"]')).toBeVisible();

    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE08-02-clarification-form.png' });
  });

  test('FE08-03: Clarification input enables submit', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const clarification = loadFixture('clarification-response.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', clarification);

    await page.goto('/');

    await page.locator('textarea#question').fill('What is the capital?');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    await page.waitForSelector('.clarification-form');

    // Fill clarification
    await page.locator('textarea[placeholder="Provide clarification…"]').fill('Paris, France');

    // Submit button should be enabled
    const submitButton = page.locator('button:has-text("Refine query")');
    await expect(submitButton).toBeEnabled();
  });
});

test.describe('FE-09: Voice Controls', () => {
  test('FE09-01: Voice settings button opens panel', async ({ page }) => {
    const documents = loadFixture('documents.json');
    await mockAPI(page, 'documents', documents);

    await page.goto('/');

    // Click voice settings button
    await page.locator('.voice-settings-container button[aria-label="Voice settings"]').click();

    // Settings panel should open
    await expect(page.locator('.settings-panel')).toBeVisible();
    await expect(page.locator('text=Voice Settings')).toBeVisible();

    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE09-01-voice-settings.png' });
  });

  test('FE09-02: Voice input button exists', async ({ page }) => {
    const documents = loadFixture('documents.json');
    await mockAPI(page, 'documents', documents);

    await page.goto('/');

    // Check voice input button is present
    await expect(page.locator('button:has-text("Voice input")')).toBeVisible();
  });

  test('FE09-03: Speak button appears on answers', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse = loadFixture('query-response.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', queryResponse);

    await page.goto('/');

    await page.locator('textarea#question').fill('Test question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    await page.waitForSelector('text=The capital of France');

    // Speak button should be visible
    await expect(page.locator('button:has-text("Speak")')).toBeVisible();
  });
});

test.describe('FE-10: Error Handling', () => {
  test('FE10-01: Backend down shows error message', async ({ page }) => {
    const documents = loadFixture('documents.json');
    await mockAPI(page, 'documents', documents);

    // Mock failed query
    await page.route('**/api/v1/query', route => route.abort());

    await page.goto('/');

    await page.locator('textarea#question').fill('Test question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    // Should show error notice
    await page.waitForSelector('.notice-error', { timeout: 5000 });
    await expect(page.locator('.notice-error')).toBeVisible();

    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE10-01-error-message.png' });
  });

  test('FE10-02: Insufficient evidence shows gracefully', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const insufficientResponse = loadFixture('insufficient-evidence-response.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', insufficientResponse);

    await page.goto('/');

    await page.locator('textarea#question').fill('Test question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    await page.waitForSelector('.grounding-tag');

    // Should show insufficient evidence grounding status
    await expect(page.locator('.grounding-tag')).toContainText('Insufficient evidence');

    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE10-02-insufficient-evidence.png' });
  });
});

test.describe('FE-11: Responsive Layout', () => {
  test('FE11-01: Mobile viewport layout', async ({ page }) => {
    const documents = loadFixture('documents.json');
    await mockAPI(page, 'documents', documents);

    // Set mobile viewport
    await page.setViewportSize({ width: 375, height: 667 });

    await page.goto('/');

    // Check main layout exists
    await expect(page.locator('main.app-shell')).toBeVisible();

    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE11-01-mobile-layout.png', fullPage: true });
  });

  test('FE11-02: Evidence drawer full-width on mobile', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse = loadFixture('query-response-with-transparency.json');

    await mockAPI(page, 'documents', documents);
    await mockAPI(page, 'query', queryResponse);

    // Set mobile viewport
    await page.setViewportSize({ width: 375, height: 667 });

    await page.goto('/');

    await page.locator('textarea#question').fill('Test question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();

    // Open drawer
    await page.waitForSelector('.sl-evidence');

    // Drawer auto-opens and should be full width on mobile
    const drawer = page.locator('.sl-evidence');
    const width = await drawer.evaluate(el => (el as HTMLElement).offsetWidth);
    const viewportWidth = 375;

    expect(width).toBe(viewportWidth);

    await page.screenshot({ path: 'frontend/acceptance-testing/evidence/FE11-02-mobile-drawer.png', fullPage: true });
  });
});

test.describe('FE-12: Multi-turn Evidence Association', () => {
  test('FE12-01: Evidence drawer shows correct turn data', async ({ page }) => {
    const documents = loadFixture('documents.json');
    const queryResponse1 = loadFixture('query-response-with-transparency.json');
    const queryResponse2 = loadFixture('query-response-2-with-transparency.json');

    await mockAPI(page, 'documents', documents);

    await page.goto('/');

    // First question
    await page.route('**/api/v1/query', async (route, request) => {
      const body = request.postDataJSON();
      if (body.question.includes('First')) {
        await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(queryResponse1) });
      } else {
        await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(queryResponse2) });
      }
    });

    await page.locator('textarea#question').fill('First question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();
    await page.waitForSelector('.turn');

    // Second question
    await page.locator('textarea#question').fill('Second question');
    await page.locator('button[type="submit"]:has-text("Ask")').click();
    await page.waitForSelector('.turn >> nth=1');

    // Open evidence for second turn
    const turns = page.locator('.turn');
    await turns.nth(1).locator('button:has-text("View evidence")').click();

    // Drawer should show evidence from second turn
    await expect(page.locator('.sl-evidence')).toContainText('azure-services.pdf');

    // Click first turn's View evidence
    await turns.nth(0).locator('button:has-text("View evidence")').click();

    // Drawer should update to show first turn's evidence
    await expect(page.locator('.sl-evidence')).toContainText('test-document.pdf');
  });
});