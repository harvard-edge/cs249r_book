import {test, expect} from '@playwright/test';

// Author-constructed renderer regressions. Network responses below are local mocks.
test('literal math-marker text and code survive alongside rendered math', async ({page}, info) => {
  const answer = 'Literal marker: `SQRMTOKEN0END`\n\nLiteral sentence: SQRMTOKEN0END and SQRMTOKEN1END.\n\n```text\nSQRMTOKEN0END\n```\n\nMath: $t=D/B$\n\n$$B=D/t$$';
  await page.route('https://mlsysbook.ai/api/socratiq/ai/stream**', route => route.fulfill({
    contentType: 'text/event-stream',
    body: `data: ${JSON.stringify({choices:[{delta:{content:answer},finish_reason:'stop'}]})}\n\ndata: [DONE]\n\n`,
  }));
  await page.goto('/vol1/chapter/');
  await page.locator('#passage').evaluate(element => {
    const range = document.createRange(); range.selectNodeContents(element);
    const selection = getSelection(); selection.removeAllRanges(); selection.addRange(range);
    document.dispatchEvent(new Event('selectionchange'));
  });
  await page.getByRole('button', {name:'Explain this', exact:true}).click();
  await expect(page.getByText('Explanation ready.', {exact:true})).toBeVisible();
  const result = page.locator('#socratiq-reader .reader-answer');
  await expect(result.locator('p > code')).toHaveText('SQRMTOKEN0END');
  await expect(result.locator('pre > code')).toHaveText('SQRMTOKEN0END\n');
  await expect(result.locator('code .katex')).toHaveCount(0);
  await expect(result).toContainText('Literal sentence: SQRMTOKEN0END and SQRMTOKEN1END.');
  await expect(result.locator('.katex')).toHaveCount(2);
  await page.screenshot({path:info.outputPath('literal-markers-and-math.png')});
});


test('Markdown entity decoding cannot manufacture an internal math marker', async ({page}) => {
  const answer = 'Literal sentence: SQR&#77;TOKEN0END.\n\nMath: $t=D/B$';
  await page.route('https://mlsysbook.ai/api/socratiq/ai/stream**', route => route.fulfill({contentType:'text/event-stream',body:`data: ${JSON.stringify({choices:[{delta:{content:answer},finish_reason:'stop'}]})}\n\ndata: [DONE]\n\n`}));
  await page.goto('/vol1/chapter/');
  await page.locator('#passage').evaluate(element => {const range=document.createRange();range.selectNodeContents(element);const selection=getSelection();selection.removeAllRanges();selection.addRange(range);document.dispatchEvent(new Event('selectionchange'));});
  await page.getByRole('button',{name:'Explain this',exact:true}).click();
  await expect(page.getByText('Explanation ready.',{exact:true})).toBeVisible();
  const result=page.locator('#socratiq-reader .reader-answer');
  await expect(result).toContainText('Literal sentence: SQRMTOKEN0END.');
  await expect(result.locator('.katex')).toHaveCount(1);
});

test('literal placeholder HTML and marker link attributes do not become math', async ({page}) => {
  const answer = 'Literal HTML: <span data-reader-math="0">literal</span>\n\n[Literal reference](https://constructed.invalid/SQRMTOKEN0END "SQRMTOKEN0END")\n\nMath: $t=D/B$';
  await page.route('https://mlsysbook.ai/api/socratiq/ai/stream**', route => route.fulfill({contentType:'text/event-stream',body:`data: ${JSON.stringify({choices:[{delta:{content:answer},finish_reason:'stop'}]})}\n\ndata: [DONE]\n\n`}));
  await page.goto('/vol1/chapter/');
  await page.locator('#passage').evaluate(element => {const range=document.createRange();range.selectNodeContents(element);const selection=getSelection();selection.removeAllRanges();selection.addRange(range);document.dispatchEvent(new Event('selectionchange'));});
  await page.getByRole('button',{name:'Explain this',exact:true}).click();
  await expect(page.getByText('Explanation ready.',{exact:true})).toBeVisible();
  const result=page.locator('#socratiq-reader .reader-answer');
  await expect(result).toContainText('Literal HTML: <span data-reader-math="0">literal</span>');
  await expect(result.getByRole('link',{name:'Literal reference'})).toHaveAttribute('href','https://constructed.invalid/SQRMTOKEN0END');
  await expect(result.getByRole('link',{name:'Literal reference'})).toHaveAttribute('title','SQRMTOKEN0END');
  await expect(result.locator('.katex')).toHaveCount(1);
});

test('a reply streaming unclosed math openers renders without freezing', async ({page}) => {
  // Each chunk re-renders the whole reply, and each unclosed opener used to rescan the
  // rest of it: about 9 s for this stream, against about 0.3 s for prose.
  const event = text => `data: ${JSON.stringify({choices:[{delta:{content:text},finish_reason:null}]})}\n\n`;
  const body = Array.from({length: 2048}, (_, i) => event(i % 512 === 511 ? '\\[\n' : '\\(')).join('') + event('\n\nDone.') + `data: ${JSON.stringify({choices:[{delta:{},finish_reason:'stop'}]})}\n\ndata: [DONE]\n\n`;
  await page.route('https://mlsysbook.ai/api/socratiq/ai/stream**', route => route.fulfill({contentType:'text/event-stream', body}));
  await page.goto('/vol1/chapter/');
  await page.locator('#passage').evaluate(element => {const range=document.createRange();range.selectNodeContents(element);const selection=getSelection();selection.removeAllRanges();selection.addRange(range);document.dispatchEvent(new Event('selectionchange'));});
  const started = Date.now();
  await page.getByRole('button',{name:'Explain this',exact:true}).click();
  await expect(page.getByText('Explanation ready.',{exact:true})).toBeVisible({timeout: 20000});
  expect(Date.now() - started).toBeLessThan(3000);
  await expect(page.locator('#socratiq-reader .reader-answer')).toContainText('Done.');
});

test('a reply of many unclosed display-math lines renders without freezing', async ({page}) => {
  // Each unclosed display opener starting a paragraph used to rescan every line after
  // it: about 2 s per render here.
  const answer = `${'\\[\n\n'.repeat(15500)}Done.`; // under the reader's 64,000-character cap
  await page.route('https://mlsysbook.ai/api/socratiq/ai/stream**', route => route.fulfill({contentType:'text/event-stream',body:`data: ${JSON.stringify({choices:[{delta:{content:answer},finish_reason:'stop'}]})}\n\ndata: [DONE]\n\n`}));
  await page.goto('/vol1/chapter/');
  await page.locator('#passage').evaluate(element => {const range=document.createRange();range.selectNodeContents(element);const selection=getSelection();selection.removeAllRanges();selection.addRange(range);document.dispatchEvent(new Event('selectionchange'));});
  const started = Date.now();
  await page.getByRole('button',{name:'Explain this',exact:true}).click();
  await expect(page.getByText('Explanation ready.',{exact:true})).toBeVisible({timeout: 20000});
  expect(Date.now() - started).toBeLessThan(1500);
});

test('math inside a bracket or a link label renders instead of stalling the reply', async ({page}) => {
  // A rule that matched without moving past its match made markdown-it throw on these.
  const answer = 'The index runs over the interval [0, $n$). See [the formula $x$ here, and [$y$](https://mlsysbook.ai/) too.';
  await page.route('https://mlsysbook.ai/api/socratiq/ai/stream**', route => route.fulfill({contentType:'text/event-stream',body:`data: ${JSON.stringify({choices:[{delta:{content:answer},finish_reason:'stop'}]})}\n\ndata: [DONE]\n\n`}));
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.goto('/vol1/chapter/');
  await page.locator('#passage').evaluate(element => {const range=document.createRange();range.selectNodeContents(element);const selection=getSelection();selection.removeAllRanges();selection.addRange(range);document.dispatchEvent(new Event('selectionchange'));});
  await page.getByRole('button',{name:'Explain this',exact:true}).click();
  await expect(page.getByText('Explanation ready.',{exact:true})).toBeVisible();
  const result = page.locator('#socratiq-reader .reader-answer');
  await expect(result.locator('.katex')).toHaveCount(3);
  await expect(result).toContainText('the interval [0,');
  expect(errors).toEqual([]);
});
