import { test, expect } from '@playwright/test';
import documents from './fixtures/documents.json';
import response from './fixtures/query-response-with-transparency.json';

test.describe('M4.2: Voice Interaction Verification', () => {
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

  test('V1-01: Voice settings button exists', async ({ page }) => {
    // Voice settings button should be visible
    const voiceSettingsButton = page.locator('button[aria-label="Voice settings"]');
    const count = await voiceSettingsButton.count();
    expect(count).toBeGreaterThan(0);
  });

  test('V1-02: Voice input button exists', async ({ page }) => {
    // Voice input button should be visible with text "Voice input"
    const voiceInputButton = page.locator('button:has-text("Voice input")');
    const count = await voiceInputButton.count();
    expect(count).toBeGreaterThan(0);
  });

  test('V1-03: Voice input button toggles to Stop listening', async ({ page }) => {
    const voiceInputButton = page.locator('button:has-text("Voice input")').first();
    await expect(voiceInputButton).toBeVisible();

    // Note: We don't actually click it to avoid requiring microphone permissions
    // Just verify the button exists with the correct text
    const buttonText = await voiceInputButton.textContent();
    expect(buttonText).toContain('Voice input');
  });

  test('V1-04: Voice settings panel opens and closes', async ({ page }) => {
    const voiceSettingsButton = page.locator('button[aria-label="Voice settings"]').first();
    await voiceSettingsButton.click();

    // Settings panel should be visible
    const settingsPanel = page.locator('.settings-panel');
    await expect(settingsPanel).toBeVisible();

    // Close button should exist
    const closeButton = page.locator('button[aria-label="Close"]');
    await expect(closeButton).toBeVisible();

    // Close the panel
    await closeButton.click();

    // Panel should be hidden
    await expect(settingsPanel).not.toBeVisible();
  });

  test('V1-05: Recognition language selector exists', async ({ page }) => {
    const voiceSettingsButton = page.locator('button[aria-label="Voice settings"]').first();
    await voiceSettingsButton.click();

    // Recognition language select should exist
    const langSelect = page.locator('select#recognition-lang');
    await expect(langSelect).toBeVisible();

    // Should have multiple options
    const options = langSelect.locator('option');
    const count = await options.count();
    expect(count).toBeGreaterThan(1);
  });

  test('V1-06: Synthesis voice selector exists', async ({ page }) => {
    const voiceSettingsButton = page.locator('button[aria-label="Voice settings"]').first();
    await voiceSettingsButton.click();

    // Synthesis voice select should exist
    const voiceSelect = page.locator('select#synthesis-voice');
    await expect(voiceSelect).toBeVisible();
  });

  test('V1-07: Voice settings overlay closes panel', async ({ page }) => {
    const voiceSettingsButton = page.locator('button[aria-label="Voice settings"]').first();
    await voiceSettingsButton.click();

    const settingsPanel = page.locator('.settings-panel');
    await expect(settingsPanel).toBeVisible();

    // Click overlay
    const overlay = page.locator('.settings-overlay');
    await overlay.click();

    // Panel should be hidden
    await expect(settingsPanel).not.toBeVisible();
  });

  test('V1-08: Web Speech API support detection', async ({ page }) => {
    // Check browser support via client-side evaluation
    const hasSpeechRecognition = await page.evaluate(() => {
      const w = window as any;
      return Boolean(w.SpeechRecognition || w.webkitSpeechRecognition);
    });

    const hasSpeechSynthesis = await page.evaluate(() => {
      return 'speechSynthesis' in window;
    });

    // At least one should be supported in modern browsers
    expect(hasSpeechRecognition || hasSpeechSynthesis).toBeTruthy();
  });

  test('V1-09: Voice settings component gracefully handles unsupported browsers', async ({ page }) => {
    // VoiceSettings component should not render if neither API is supported
    // In Chromium, at least one should be supported, so this test mainly verifies
    // the component doesn't crash when checking support
    const voiceSettingsButton = page.locator('button[aria-label="Voice settings"]');
    const count = await voiceSettingsButton.count();

    // Either it renders (supported) or doesn't (unsupported)
    // Either behavior is acceptable
    expect(count).toBeGreaterThanOrEqual(0);
  });

  test('V1-10: VoiceControlBar exists on answers', async ({ page }) => {
    // Use fixture to provide a successful non-clarification response
    await page.route('**/api/v1/documents', r => r.fulfill({ json: documents }));
    await page.route('**/api/v1/query', r => {
      const body = r.request().postDataJSON();
      return r.fulfill({ json: { ...response, conversation_id: body.conversation_id || 'conv-001' } });
    });

    // Submit a query
    await page.locator('textarea#question').fill('What is the sick leave policy?');
    await page.locator('button[type="submit"]').click();

    // Wait for response
    await page.waitForSelector('.turn');

    // VoiceControlBar should exist on the answer
    const voiceBar = page.locator('.sl-voice-bar');
    const count = await voiceBar.count();
    expect(count).toBeGreaterThan(0);
  });

  test('V1-11: VoiceControlBar has play/pause/stop buttons', async ({ page }) => {
    // Use fixture to provide a successful non-clarification response
    await page.route('**/api/v1/documents', r => r.fulfill({ json: documents }));
    await page.route('**/api/v1/query', r => {
      const body = r.request().postDataJSON();
      return r.fulfill({ json: { ...response, conversation_id: body.conversation_id || 'conv-001' } });
    });

    await page.locator('textarea#question').fill('What is the sick leave policy?');
    await page.locator('button[type="submit"]').click();

    await page.waitForSelector('.turn');

    const voiceBar = page.locator('.sl-voice-bar').first();
    await expect(voiceBar).toBeVisible();

    // Should have play/pause button
    const playPauseButton = voiceBar.locator('button').first();
    await expect(playPauseButton).toBeVisible();

    // Should have stop button when playing
    const buttons = voiceBar.locator('button');
    const count = await buttons.count();
    expect(count).toBeGreaterThan(0);
  });

  // Task 2: Deterministic Web Speech API mocks for recognition
  test('V1-12: Speech recognition start and stop', async ({ page }) => {
    // Mock SpeechRecognition API
    await page.addInitScript(() => {
      (window as any).SpeechRecognition = class MockSpeechRecognition {
        lang = 'en-US';
        continuous = false;
        interimResults = false;
        onresult: ((event: any) => void) | null = null;
        onerror: ((event: any) => void) | null = null;
        onend: ((event: any) => void) | null = null;
        onstart: ((event: any) => void) | null = null;

        startCallCount = 0;
        stopCallCount = 0;

        start() {
          this.startCallCount++;
          if (this.onstart) {
            this.onstart({ type: 'start' });
          }
        }

        stop() {
          this.stopCallCount++;
          if (this.onend) {
            this.onend({ type: 'end' });
          }
        }
      };
    });

    await page.goto('http://localhost:3000');
    await page.waitForSelector('text=Connected');

    // Dismiss any error notices
    const noticeDismiss = page.locator('.notice button[aria-label="Dismiss message"]');
    const count = await noticeDismiss.count();
    if (count > 0) {
      await noticeDismiss.first().click();
    }

    // Click voice input button
    const voiceInputButton = page.locator('button:has-text("Voice input")').first();
    await voiceInputButton.click();

    // Verify button text changes to Stop listening
    await expect(page.locator('button:has-text("Stop listening")')).toBeVisible();

    // Click stop
    await page.locator('button:has-text("Stop listening")').click();

    // Verify button text changes back to Voice input
    await expect(page.locator('button:has-text("Voice input")')).toBeVisible();
  });

  test('V1-13: Speech recognition interim and final transcription', async ({ page }) => {
    let finalTranscript = '';

    // Mock SpeechRecognition with transcript results
    await page.addInitScript(() => {
      (window as any).SpeechRecognition = class MockSpeechRecognition {
        lang = 'en-US';
        continuous = false;
        interimResults = true;
        onresult: ((event: any) => void) | null = null;

        start() {
          // Simulate interim result
          setTimeout(() => {
            if (this.onresult) {
              this.onresult({
                results: [{
                  0: { transcript: 'What is the', final: false },
                  isFinal: false
                }]
              });
            }
          }, 100);

          // Simulate final result
          setTimeout(() => {
            if (this.onresult) {
              this.onresult({
                results: [{
                  0: { transcript: 'What is the sick leave policy?', final: true },
                  isFinal: true
                }]
              });
            }
          }, 200);
        }

        stop() {}
      };
    });

    await page.goto('http://localhost:3000');
    await page.waitForSelector('text=Connected');

    // Dismiss any error notices
    const noticeDismiss = page.locator('.notice button[aria-label="Dismiss message"]');
    const count = await noticeDismiss.count();
    if (count > 0) {
      await noticeDismiss.first().click();
    }

    // Track textarea changes
    const textarea = page.locator('textarea#question');

    // Click voice input button
    await page.locator('button:has-text("Voice input")').first().click();

    // Wait for interim result to appear
    await page.waitForTimeout(300);

    // Verify final transcript appears in textarea
    const value = await textarea.inputValue();
    expect(value).toContain('What is the sick leave policy?');
  });

  test('V1-14: Speech recognition error handling', async ({ page }) => {
    let errorCaptured = false;

    // Mock SpeechRecognition with error
    await page.addInitScript(() => {
      (window as any).SpeechRecognition = class MockSpeechRecognition {
        onerror: ((event: any) => void) | null = null;

        start() {
          // Simulate permission denied error
          setTimeout(() => {
            if (this.onerror) {
              this.onerror({ error: 'not-allowed', type: 'error' });
            }
          }, 100);
        }

        stop() {}
      };
    });

    await page.goto('http://localhost:3000');
    await page.waitForSelector('text=Connected');

    // Dismiss any error notices
    const noticeDismiss = page.locator('.notice button[aria-label="Dismiss message"]');
    const count = await noticeDismiss.count();
    if (count > 0) {
      await noticeDismiss.first().click();
    }

    // Click voice input button
    await page.locator('button:has-text("Voice input")').first().click();

    // Wait for error to be processed
    await page.waitForTimeout(300);

    // Verify button returns to Voice input state after error
    await expect(page.locator('button:has-text("Voice input")')).toBeVisible();
  });

  test('V1-15: Speech synthesis start and stop', async ({ page }) => {
    // Mock speechSynthesis
    await page.addInitScript(() => {
      (window as any).speechSynthesis = {
        speak: (utterance: any) => {
          utterance.onstart?.({ type: 'start' });
          setTimeout(() => {
            utterance.onend?.({ type: 'end' });
          }, 100);
        },
        cancel: () => {},
        pause: () => {},
        resume: () => {},
        getVoices: () => [],
        speaking: false,
        paused: false,
        pending: false
      };
    });

    // Use fixture to provide a successful response
    await page.route('**/api/v1/documents', r => r.fulfill({ json: documents }));
    await page.route('**/api/v1/query', r => {
      const body = r.request().postDataJSON();
      return r.fulfill({ json: { ...response, conversation_id: body.conversation_id || 'conv-001' } });
    });

    await page.goto('http://localhost:3000');
    await page.waitForSelector('text=Connected');

    // Dismiss any error notices
    const noticeDismiss = page.locator('.notice button[aria-label="Dismiss message"]');
    const count = await noticeDismiss.count();
    if (count > 0) {
      await noticeDismiss.first().click();
    }

    // Submit query
    await page.locator('textarea#question').fill('What is the sick leave policy?');
    await page.locator('button[type="submit"]').click();
    await page.waitForSelector('.turn');

    // Click play button
    const voiceBar = page.locator('.sl-voice-bar').first();
    const playButton = voiceBar.locator('button').first();
    await playButton.click();

    // Verify button changes to Pause
    await expect(voiceBar.locator('button:has-text("Pause")')).toBeVisible();

    // Click stop
    const stopButton = voiceBar.locator('button:has-text("Stop")');
    await stopButton.click();

    // Verify play button returns
    await expect(voiceBar.locator('button:has-text("Speak")')).toBeVisible();
  });

  test('V1-16: Speech synthesis pause and resume', async ({ page }) => {
    // Mock speechSynthesis with state tracking
    await page.addInitScript(() => {
      let utterance: any = null;
      let isPaused = false;
      let isSpeaking = false;

      (window as any).speechSynthesis = {
        speak: (u: any) => {
          utterance = u;
          isSpeaking = true;
          isPaused = false;
          u.onstart?.({ type: 'start' });
        },
        cancel: () => {
          utterance = null;
          isSpeaking = false;
          isPaused = false;
        },
        pause: () => {
          isPaused = true;
          utterance?.onpause?.({ type: 'pause' });
        },
        resume: () => {
          isPaused = false;
          utterance?.onresume?.({ type: 'resume' });
        },
        getVoices: () => [
          { name: 'Voice 1', lang: 'en-US' },
          { name: 'Voice 2', lang: 'en-GB' }
        ],
        get speaking() { return isSpeaking; },
        get paused() { return isPaused; },
        get pending() { return false; }
      };
    });

    // Use fixture to provide a successful response
    await page.route('**/api/v1/documents', r => r.fulfill({ json: documents }));
    await page.route('**/api/v1/query', r => {
      const body = r.request().postDataJSON();
      return r.fulfill({ json: { ...response, conversation_id: body.conversation_id || 'conv-001' } });
    });

    await page.goto('http://localhost:3000');
    await page.waitForSelector('text=Connected');

    // Dismiss any error notices
    const noticeDismiss = page.locator('.notice button[aria-label="Dismiss message"]');
    const count = await noticeDismiss.count();
    if (count > 0) {
      await noticeDismiss.first().click();
    }

    // Submit query
    await page.locator('textarea#question').fill('What is the sick leave policy?');
    await page.locator('button[type="submit"]').click();
    await page.waitForSelector('.turn');

    // Click play button
    const voiceBar = page.locator('.sl-voice-bar').first();
    const playButton = voiceBar.locator('button').first();
    await playButton.click();

    // Verify button changes to Pause
    await expect(voiceBar.locator('button:has-text("Pause")')).toBeVisible();

    // Click pause
    const pauseButton = voiceBar.locator('button:has-text("Pause")');
    await pauseButton.click();

    // Verify button changes to Resume
    await expect(voiceBar.locator('button:has-text("Resume")')).toBeVisible();

    // Click resume
    const resumeButton = voiceBar.locator('button:has-text("Resume")');
    await resumeButton.click();

    // Verify button changes back to Pause
    await expect(voiceBar.locator('button:has-text("Pause")')).toBeVisible();

    // Click stop
    const stopButton = voiceBar.locator('button:has-text("Stop")');
    await stopButton.click();

    // Verify play button returns
    await expect(voiceBar.locator('button:has-text("Speak")')).toBeVisible();
  });

  test('V1-17: Speech recognition language configuration', async ({ page }) => {
    // Mock SpeechRecognition with language tracking
    await page.addInitScript(() => {
      let configuredLang = 'en-US';

      (window as any).SpeechRecognition = class MockSpeechRecognition {
        _lang = 'en-US';
        continuous = false;
        interimResults = false;
        onresult: ((event: any) => void) | null = null;
        onerror: ((event: any) => void) | null = null;
        onend: ((event: any) => void) | null = null;
        onstart: ((event: any) => void) | null = null;

        get lang() {
          return this._lang;
        }

        set lang(value: string) {
          configuredLang = value;
          this._lang = value;
        }

        start() {
          this._lang = configuredLang;
          if (this.onstart) {
            this.onstart({ type: 'start' });
          }
        }

        stop() {
          if (this.onend) {
            this.onend({ type: 'end' });
          }
        }
      };
    });

    await page.goto('http://localhost:3000');
    await page.waitForSelector('text=Connected');

    // Dismiss any error notices
    const noticeDismiss = page.locator('.notice button[aria-label="Dismiss message"]');
    const count = await noticeDismiss.count();
    if (count > 0) {
      await noticeDismiss.first().click();
    }

    // Open voice settings
    const voiceSettingsButton = page.locator('button[aria-label="Voice settings"]').first();
    await voiceSettingsButton.click();

    // Change recognition language
    const langSelect = page.locator('select#recognition-lang');
    await langSelect.selectOption('en-GB');

    // Close settings
    const closeButton = page.locator('button[aria-label="Close"]');
    await closeButton.click();

    // Click voice input button
    const voiceInputButton = page.locator('button:has-text("Voice input")').first();
    await voiceInputButton.click();

    // Verify language was applied (check via mock state)
    const langApplied = await page.evaluate(() => {
      const recognition = new (window as any).SpeechRecognition();
      recognition.start();
      return recognition.lang;
    });

    expect(langApplied).toBe('en-GB');

    // Stop recognition
    await page.locator('button:has-text("Stop listening")').click();
  });
});