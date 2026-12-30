import { strict as assert } from 'node:assert';
import { createElement } from 'react';
import { renderToString } from 'react-dom/server';
import { initUi } from '@loyc/hydral/react';
import { htmlHead } from '@loyc/hydral-html';

const { AgentChat, darkTheme, themeToCssVars, makeMemoryStore, makeOpenAIProvider } = await import('agentic-react-chat');
const { mobxReactivityAdapter } = await import('agentic-react-chat/mobx');
const { legendReactivityAdapter } = await import('agentic-react-chat/legend');
const { makeBrowserWorkspacePlugin } = await import('agentic-react-chat/web-sandbox');
const { makeBackend, makeClaudeCodeHarness, makeCodexHarness } = await import('agentic-react-chat/backend');

assert.equal(typeof AgentChat, 'function', 'AgentChat should be exported as a component');
assert.equal(typeof mobxReactivityAdapter, 'object', 'agentic-react-chat/mobx should export an adapter');
assert.equal(typeof legendReactivityAdapter, 'object', 'agentic-react-chat/legend should export an adapter');
assert.equal(typeof makeBrowserWorkspacePlugin, 'function', 'web-sandbox should export makeBrowserWorkspacePlugin');
assert.ok(themeToCssVars(darkTheme)['--arc-bg'], 'themes should produce --arc-* variables');
assert.equal(typeof makeBackend, 'function', 'backend should export makeBackend');
assert.deepEqual([makeClaudeCodeHarness().id, makeCodexHarness().id], ['claude-code', 'codex'],
    'backend should make harnesses without starting Claude Code or Codex');

initUi({ heads: htmlHead });
const html = renderToString(createElement(AgentChat, {
    provider: makeOpenAIProvider({ baseUrl: 'http://127.0.0.1:8080/v1', model: 'test' }),
    store: makeMemoryStore(),
}));
assert.match(html, /arc-shell/, 'server-rendered markup should contain the shell container');

console.log(`check-node-loadable: node imported agentic-react-chat and rendered ${html.length} bytes without a bundler`);
