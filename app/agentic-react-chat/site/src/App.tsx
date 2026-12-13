import { useState } from 'react';

import { LiveDemo } from './demo/LiveDemo.js';

const REPO_URL = 'https://github.com/qwertie/agentic-react-chat';

const FEATURES = [
    {
        title: 'Composable widgets',
        body: 'Use the AgentChat shell, or pick parts: ThreadList, MessageList, Composer, RightPanel, '
            + 'SplitPane and more.',
    },
    {
        title: 'Bring any model',
        body: 'OpenAI and Anthropic providers are built in, with append-only history for KV-cache reuse. '
            + 'Write a provider for anything else, like the in-browser one below.',
    },
    {
        title: 'Tools and workspaces',
        body: 'A QuickJS + IndexedDB sandbox in the browser, or real folders on a desktop/server, plus '
            + 'ask_user questions, HTML previews and MCP.',
    },
    {
        title: 'Fast streaming Markdown',
        body: 'Finished blocks render once; only the trailing block updates. Callouts, tables, '
            + 'clickable file links and pluggable renderers.',
    },
    {
        title: 'Reading tools',
        body: 'Margin notes, highlights, collapsible blocks, text sizes and repeated-phrase detection '
            + 'for long agent transcripts.',
    },
    {
        title: 'Your state library, your theme',
        body: 'Plain React, MobX or Legend-State. CSS-variable themes, className and typed parts '
            + 'overrides, and pluggable translation.',
    },
];

/** Draft homepage: hero, feature grid and an in-browser live demo. */
export function App() {
    const [copied, setCopied] = useState(false);

    return (
        <div className="site">
            <header className="site-nav">
                <span className="site-logo">agentic-react-chat</span>
                <nav>
                    <a href="#demo">Demo</a>
                    <a href="#features">Features</a>
                    <a href={REPO_URL}>GitHub</a>
                </nav>
            </header>

            <section className="hero">
                <p className="hero-kicker">React library · MIT · draft homepage</p>
                <h1>Agent chat interfaces, built from parts.</h1>
                <p className="hero-lede">
                    Modular, stylable, reactive components and a plugin stack for agentic chat: streaming
                    Markdown, tool calls, workspaces and pluggable model providers.
                </p>
                <div className="hero-actions">
                    <a className="btn btn-primary" href="#demo">Try it in your browser</a>
                    <button type="button" className="btn btn-code" onClick={copyInstall}>
                        <code>npm i agentic-react-chat</code>
                        <span className="btn-code-hint">{copied ? 'Copied' : 'Copy'}</span>
                    </button>
                </div>
            </section>

            <section id="demo" className="section">
                <h2>Live demo</h2>
                <p className="section-lede">
                    This is the real <code>AgentChat</code> component. The model, Falcon-H1-Tiny-90M-Instruct,
                    runs entirely on your device with Transformers.js (WebGPU, or WASM as a fallback). Nothing
                    you type leaves your browser. It is a 90-million-parameter model, so expect charming
                    nonsense rather than wisdom.
                </p>
                <LiveDemo />
            </section>

            <section id="features" className="section">
                <h2>What's inside</h2>
                <div className="feature-grid">
                    {FEATURES.map(feature => (
                        <article key={feature.title} className="feature">
                            <h3>{feature.title}</h3>
                            <p>{feature.body}</p>
                        </article>
                    ))}
                </div>
            </section>

            <footer className="site-footer">
                <a href={REPO_URL}>GitHub</a>
                <a href="https://www.npmjs.com/package/agentic-react-chat">npm</a>
                <span>MIT License</span>
            </footer>
        </div>
    );

    function copyInstall() {
        void navigator.clipboard.writeText('npm i agentic-react-chat').then(() => {
            setCopied(true);
            setTimeout(() => setCopied(false), 1500);
        });
    }
}
