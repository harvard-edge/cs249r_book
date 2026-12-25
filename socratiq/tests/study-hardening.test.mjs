import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { chromium, expect } from '@playwright/test';

const assets = new URL('../../books/shared/assets/scripts/socratiq/', import.meta.url);

async function withStudyFixture(run) {
  const server = createServer(async (request, response) => {
    const pathname = new URL(request.url, 'http://localhost').pathname;
    if (pathname.endsWith('/reader.js') || pathname.endsWith('/study.js')) {
      response.setHeader('Content-Type', 'text/javascript; charset=utf-8');
      response.end(await readFile(new URL(pathname.endsWith('/study.js') ? 'study.js' : 'reader.js', assets)));
      return;
    }
    response.setHeader('Content-Type', 'text/html; charset=utf-8');
    response.end(`<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Hardening verification chapter</title>
  <script src="/vol1/assets/scripts/socratiq/reader.js" data-volume="vol1" defer></script>
</head>
<body>
  <main id="quarto-document-content">
    <header id="title-block-header"><div class="quarto-title"><h1 class="title">Hardware Acceleration</h1></div></header>
    <section class="level2" id="sec-bandwidth">
      <h2>Memory Bandwidth</h2>
      <p id="p1">Memory bandwidth measures how many bytes move per second across an interface.</p>
      <p id="p2">Systolic arrays reuse each loaded operand across neighboring processing elements.</p>
      <h3>Data Movement</h3>
      <p>Operand reuse reduces external DRAM traffic per arithmetic operation.</p>
      <details class="quiz-reveal">
        <summary>Answer</summary>
        <p>SECRET_SELF_CHECK_PARAGRAPH</p>
        <p><strong>SECRET_BOLD_KEYWORD</strong> inside hidden solution</p>
      </details>
      <p hidden>SECRET_HIDDEN_ATTRIBUTE_TEXT with <strong>SECRET_HIDDEN_STRONG</strong></p>
    </section>
    <section class="level2" id="sec-roofline">
      <h2>Roofline Ridge Point</h2>
      <p>${'Arithmetic intensity divides floating-point operations by bytes transferred across the memory hierarchy. '.repeat(220)}</p>
    </section>
    <section class="level2" id="sec-tail-latency">
      <h2>Tail Latency Bounds</h2>
      <p>LATE_SECTION_MARKER_P99: Queueing knees amplify p99 tail latency as utilization approaches saturation.</p>
    </section>
  </main>
</body>
</html>`);
  });

  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const origin = `http://127.0.0.1:${server.address().port}`;
  let browser;
  try {
    browser = await chromium.launch({ headless: true });
    const page = await browser.newPage();
    await page.addInitScript(expectedOrigin => {
      if (location.origin !== expectedOrigin) return;
      localStorage.setItem('socratiq_reader_tour_v1', 'true');
    }, origin);
    const errors = [];
    const externalRequests = [];
    const gatewayBodies = [];
    page.on('pageerror', err => errors.push(err.message));
    await page.route('**/*', route => {
      const url = new URL(route.request().url());
      if (url.origin === origin) return route.continue();
      if (url.origin + url.pathname === 'https://mlsysbook.ai/api/socratiq/ai') {
        const body = route.request().postDataJSON();
        gatewayBodies.push(body);
        return route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify({
            choices: [{
              message: {
                content: JSON.stringify({
                  questions: [{
                    question: 'How does saturation affect tail latency?',
                    sourceReference: 'Queueing knees amplify p99 tail latency as utilization approaches saturation.',
                    answers: [
                      { text: 'Queueing knees amplify p99 tail latency.', correct: true, explanation: 'Matches section 3.' },
                      { text: 'Tail latency drops to zero.', correct: false, explanation: 'Contradicts section 3.' },
                    ],
                  }],
                }),
              },
              finish_reason: 'stop',
            }],
          }),
        });
      }
      if (url.origin + url.pathname === 'https://mlsysbook.ai/api/socratiq/ai/stream') {
        const body = route.request().postDataJSON();
        gatewayBodies.push(body);
        const reply = gatewayBodies.length === 1
          ? [
              'First answer on bandwidth with optimal policy $A^*$ on interval $[0, 1)$ and ``double`tick`` code.',
              '',
              '> * Blockquoted bullet stays clean',
              '',
              '- Nested list item with shell variables:',
              '  ```bash',
              '  echo "$HOME and $PATH"',
              '  ```',
              '',
              '```mermaid',
              '%%{init: {"themeCSS": "svg { background-image: url(https://evil.invalid/beacon.png); }"}}%%',
              'flowchart TD',
              '  DRAM --> PE',
              '```',
              '',
            ].join('\n')
          : 'Second answer building on prior turn.';
        const sse = `data: ${JSON.stringify({ choices: [{ delta: { content: reply }, finish_reason: null }] })}\n\ndata: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: 'stop' }] })}\n\ndata: [DONE]\n\n`;
        return route.fulfill({ status: 200, contentType: 'text/event-stream', body: sse });
      }
      externalRequests.push(url.href);
      return route.abort();
    });

    await run({ page, origin, errors, externalRequests, gatewayBodies });
    assert.deepEqual(errors, []);
  } finally {
    await browser?.close();
    await new Promise(resolve => server.close(resolve));
  }
}

test('Focused Reader hides floating selection clip on deselect so it never points at a stale passage', { timeout: 60000 }, async () => {
  await withStudyFixture(async ({ page, origin }) => {
    await page.goto(`${origin}/vol1/11_hw_acceleration/11_hw_acceleration.html`);
    await page.getByRole('button', { name: 'Ask SocratiQ', exact: true }).click();
    await expect(page.locator('#socratiq-reader .reader-panel')).toBeVisible();

    await page.locator('#p1').evaluate(node => {
      const range = document.createRange();
      range.selectNodeContents(node);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      document.dispatchEvent(new Event('selectionchange'));
    });
    const clip = page.locator('#socratiq-reader .selection-action');
    await expect(clip).toBeVisible();

    await page.evaluate(() => {
      window.getSelection().removeAllRanges();
      document.dispatchEvent(new Event('selectionchange'));
    });
    await expect(clip).toBeHidden();
  });
});

test('Study Tools blocks Mermaid themeCSS beacons, preserves nested code blocks and $VAR, hides .quiz-reveal from @ context, remembers chat turns, and survives modal Escape cycles', { timeout: 90000 }, async () => {
  await withStudyFixture(async ({ page, origin, externalRequests, gatewayBodies }) => {
    await page.goto(`${origin}/vol1/11_hw_acceleration/11_hw_acceleration.html`);
    await page.getByRole('button', { name: 'Ask SocratiQ', exact: true }).click();
    await page.getByRole('button', { name: 'Study tools', exact: true }).click();
    const study = page.locator('#widget-chat-container');
    await expect(study.getByRole('button', { name: 'Close study tools', exact: true })).toBeVisible();

    // 1. Verify hidden quiz answers and [hidden] text never leak into window.subsections, window.keywords, or window.sectionData
    const contextDump = await page.evaluate(() => JSON.stringify({
      subsections: window.subsections,
      keywords: window.keywords,
      sectionData: window.sectionData,
    }));
    assert.doesNotMatch(contextDump, /SECRET_/);

    // 2. Verify Escape closes modals cleanly across repeated open -> Escape -> reopen cycles without trapping or closing Study Tools
    for (let round = 0; round < 2; round += 1) {
      await study.locator('#help-btn').click();
      await expect(study.locator('#helpModalContainer')).toBeVisible();
      await page.keyboard.press('Escape');
      await expect(study.locator('#helpModal')).toHaveClass(/hidden/);
      await expect(study).toHaveJSProperty('hidden', false);

      await study.locator('#chat-quiz-btn').click();
      await expect(study.locator('.stats-modal')).toBeVisible();
      await page.keyboard.press('Escape');
      await expect(study.locator('.stats-modal')).toBeHidden();
      await expect(study).toHaveJSProperty('hidden', false);

      await study.locator('#new-chat-btn').click();
      await expect(study.locator('#popover-container')).toBeVisible();
      await page.keyboard.press('Escape');
      await expect(study.locator('#popover-container')).toBeHidden();
      await expect(study).toHaveJSProperty('hidden', false);

      await study.locator('#settings-btn').click();
      await expect(study.locator('#modal1')).toBeVisible();
      await page.keyboard.press('Escape');
      await expect(study.locator('#modal1')).toBeHidden();
      await expect(study).toHaveJSProperty('hidden', false);
    }

    // 3. Send Turn 1 with nested code block ($HOME/$PATH), Mermaid themeCSS beacon attempt, and "transformer" ("er" substring)
    await study.locator('#user-input').fill('How does a transformer layer use memory bandwidth?');
    await study.locator('#enter-btn').click();

    const firstMsg = study.locator('#message-container .ai-message-chat').last();
    await expect(firstMsg).toContainText('First answer on bandwidth with optimal policy');
    await expect(firstMsg.locator('.st-send-btn')).toBeVisible();

    // Only 1 request sent (no duplicate Mermaid request triggered by "er" in "transformer"/"layer")
    assert.equal(gatewayBodies.length, 1);

    // Nested list item prose survived, Copy button rendered and fires after sanitization, and $HOME/$PATH stayed literal code (not KaTeX)
    await expect(firstMsg).toContainText('Nested list item with shell variables:');
    await expect(firstMsg.locator('.code-block-container .copy-button')).toBeVisible();
    await firstMsg.locator('.code-block-container .copy-button').click();
    await expect(firstMsg.locator('.code-block-container .copy-button')).toHaveText('✅');
    await expect(firstMsg.locator('.code-block-container code')).toContainText('echo "$HOME and $PATH"');
    assert.equal(await firstMsg.locator('.code-block-container .katex').count(), 0);

    // KaTeX rendered $A^*$ and $[0, 1)$ cleanly without parseIncompleteMarkdown corrupting * or [
    assert.equal(await firstMsg.locator('.katex').count(), 2);
    assert.equal(await firstMsg.locator('a[href*="incomplete-link"]').count(), 0);

    // Mermaid diagram rendered without firing external themeCSS url() beacon
    await expect(firstMsg.locator('.mermaid-diagram svg')).toBeVisible();
    assert.deepEqual(externalRequests.filter(href => href.includes('evil.invalid')), []);
    const styleLeak = await firstMsg.evaluate(el => el.innerHTML.includes('evil.invalid'));
    assert.equal(styleLeak, false);

    // 4. Send Turn 2 and verify multi-turn conversation history is included
    await study.locator('#user-input').fill('Why does that reduce DRAM traffic?');
    await study.locator('#enter-btn').click();
    const secondMsg = study.locator('#message-container .ai-message-chat').last();
    await expect(secondMsg).toContainText('Second answer building on prior turn.');
    await expect(secondMsg.locator('.st-send-btn')).toBeVisible();

    assert.equal(gatewayBodies.length, 2);
    const secondMessages = gatewayBodies[1].messages;
    assert.ok(
      secondMessages.some(m => m.role === 'user' && m.content.includes('How does a transformer layer use memory bandwidth?')),
      'second turn carries prior user question',
    );
    assert.ok(
      secondMessages.some(m => m.role === 'assistant' && m.content.includes('First answer on bandwidth')),
      'second turn carries prior assistant answer',
    );

    // 5. Trigger Cumulative Chapter Quiz across >22,000 chars and verify all 3 sections (including LATE_SECTION_MARKER_P99) are sampled in reading order with 1x system prompt
    await study.locator('#quiz-button').click();
    await study.locator('#cumulative-quiz-btn').click();
    await expect.poll(() => gatewayBodies.length, { timeout: 10000 }).toBe(3);
    const quizBody = gatewayBodies[2];
    const quizSystem = quizBody.messages.filter(m => m.role === 'system');
    const quizUser = quizBody.messages.filter(m => m.role === 'user');
    assert.equal(quizSystem.length, 1);
    assert.equal(quizSystem[0].content.split('Learner calibration:').length - 1, 1);
    assert.match(quizUser[0].content, /Memory bandwidth measures[\s\S]*Arithmetic intensity divides[\s\S]*LATE_SECTION_MARKER_P99/);

    // Wait >2s for saveOpenChat debounce, reload page, and verify restored Mermaid diagram keeps its SVG <style> (not solid black rgb(0, 0, 0))
    await page.waitForTimeout(2300);
    await page.reload();
    await page.getByRole('button', { name: 'Ask SocratiQ', exact: true }).click();
    await page.getByRole('button', { name: 'Study tools', exact: true }).click();
    await expect(study.locator('.mermaid-diagram svg')).toBeVisible({ timeout: 15000 });
    const restoredFill = await study.locator('.mermaid-diagram svg .node rect, .mermaid-diagram svg .node path').first().evaluate(
      el => getComputedStyle(el).fill,
    );
    assert.notEqual(restoredFill, 'rgb(0, 0, 0)', `restored Mermaid node fill must not turn solid black: got ${restoredFill}`);
  });
});
