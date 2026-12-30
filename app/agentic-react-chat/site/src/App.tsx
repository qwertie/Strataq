import { useState, type ReactNode } from 'react';

import chatScreenshot from '../../docs/images/chat-screenshot.png';
import collapsibleShot from './assets/collapsible-details.png';
import marginNotesShot from './assets/margin-notes.png';
import { LiveDemo } from './demo/LiveDemo.js';
import { HYDRAL_URL } from './links.js';

const REPO_URL = 'https://github.com/qwertie/agentic-react-chat';
const HYDRAL_REPO_URL = 'https://github.com/loycnet/hydral';
const NPM_URL = 'https://www.npmjs.com/package/agentic-react-chat';
const INSTALL_COMMAND = 'npm i agentic-react-chat';

const QUICK_START = `import 'agentic-react-chat/chat.css';
import { AgentChat, autoTheme, makeOpenAIProvider } from 'agentic-react-chat';
import { makeBrowserWorkspacePlugin } from 'agentic-react-chat/web-sandbox';

const provider = makeOpenAIProvider({
    baseUrl: 'http://127.0.0.1:8080/v1',
    model: 'my-model',
});

export function App() {
    return (
        <AgentChat
            provider={provider}
            theme={autoTheme}
            plugins={[makeBrowserWorkspacePlugin()]}
        />
    );
}`;

interface Feature {
    title: string;
    body: ReactNode;
    image?: { src: string; alt: string };
    wide?: boolean;
}

const FEATURES: Feature[] = [
    {
        title: 'Made for long transcripts',
        body: 'Margin notes, highlights, text sizes and one-click collapsing turn a long agent session '
            + 'into something you can study, annotate and come back to. Notes stay out of the model’s context.',
        image: { src: marginNotesShot, alt: 'Numbered steps with notes in the right margin' },
        wide: true,
    },
    {
        title: 'Any model, any harness',
        body: 'OpenAI and Anthropic providers are built in, with append-only history for KV-cache reuse. '
            + 'Claude Code and Codex run as harnesses, and the user can switch mid-conversation.',
    },
    {
        title: 'Tools and workspaces',
        body: 'A QuickJS + IndexedDB sandbox in the browser, or real folders and Node.js on a desktop or '
            + 'server. Plus ask_user questions, live HTML previews, subagents and MCP.',
    },
    {
        title: 'Streaming Markdown that stays fast',
        body: 'Finished blocks render once; only the trailing block updates. Callouts, tables, '
            + 'collapsible details and clickable file links are built in, and every renderer is pluggable.',
        image: { src: collapsibleShot, alt: 'Two collapsed details sections' },
        wide: true,
    },
    {
        title: 'Built from parts',
        body: 'AgentChat is assembled from LeftSidebar, ConversationArea, PromptArea, RightSidebar, SplitPane and '
            + 'more. Use the whole shell, or only the pieces you need: the demo above builds a wizard, a support '
            + 'chat and a project dashboard from them.',
    },
    {
        title: 'Your widgets, state library and theme',
        body: <>
            Components render through <a href={HYDRAL_URL}>Hydral</a> (<a href={HYDRAL_REPO_URL}>GitHub</a>), so the
            same chat runs as plain HTML, Material UI, React Native, a text terminal or a 3D stage, and replacing
            one widget restyles every component that uses it. Plain React, MobX or Legend-State; CSS-variable
            themes, className and typed parts overrides, and pluggable storage and translation.
        </>,
        wide: true,
    },
];

/** The homepage: hero, live in-browser demo, features and quick start. */
export function App() {
    return (
        <div className="site">
            <header className="site-nav">
                <div className="site-nav-inner">
                    <a className="site-logo" href="#top">
                        <span className="site-logo-mark" aria-hidden="true" />
                        agentic-react-chat
                    </a>
                    <nav>
                        <a href="#demo">Demo</a>
                        <a href="#features">Features</a>
                        <a href="#start">Get started</a>
                        <a className="site-nav-github" href={REPO_URL}>GitHub</a>
                    </nav>
                </div>
            </header>

            <main id="top">
                <section className="hero">
                    <p className="hero-kicker">Open-source React components · MIT</p>
                    <h1>
                        Chat interfaces for agents that <span className="hero-accent">do real work</span>.
                    </h1>
                    <p className="hero-lede">
                        Streaming Markdown, tool calls, live previews, sandboxed workspaces and Claude Code or
                        Codex harnesses, as React components you can theme, rearrange or take apart.
                    </p>
                    <div className="hero-actions">
                        <a className="btn btn-primary" href="#demo">Try it in your browser</a>
                        <CopyCommand command={INSTALL_COMMAND} />
                    </div>
                    <div className="hero-shot">
                        <img
                            src={chatScreenshot}
                            width={1370}
                            height={775}
                            alt="agentic-react-chat with a conversation list, a chat and an HTML preview of a 3D scene"
                        />
                    </div>
                </section>

                <section id="demo" className="section">
                    <div className="section-head">
                        <p className="section-kicker">Live demo</p>
                        <h2>A real model, running in this tab</h2>
                        <p>
                            This is the actual <code>AgentChat</code> component. Falcon-H1-Tiny-90M runs on your
                            device with Transformers.js (WebGPU, or WASM as a fallback), so nothing you type leaves
                            your browser, and your conversations stay in its storage. It has only 90 million
                            parameters, so expect charm rather than wisdom.
                        </p>
                        <p>
                            The controls under the window assemble the same library, and the same conversations,
                            four ways, swap its theme, and move it from the browser to a phone (React Native) or even
                            a text terminal, all through <a href={HYDRAL_URL}>Hydral</a>. Turn on Easter eggs to see
                            the places where an app can insert its own elements.
                        </p>
                    </div>
                    <LiveDemo />
                </section>

                <section id="features" className="section">
                    <div className="section-head">
                        <p className="section-kicker">What’s inside</p>
                        <h2>Everything an agent chat needs, nothing it doesn’t</h2>
                    </div>
                    <div className="feature-grid">
                        {FEATURES.map(feature => (
                            <article key={feature.title} className={feature.wide ? 'feature feature-wide' : 'feature'}>
                                <div>
                                    <h3>{feature.title}</h3>
                                    <p>{feature.body}</p>
                                </div>
                                {feature.image && (
                                    <img className="feature-shot" src={feature.image.src} alt={feature.image.alt} />
                                )}
                            </article>
                        ))}
                    </div>
                </section>

                <section id="start" className="section start">
                    <div className="section-head">
                        <p className="section-kicker">Get started</p>
                        <h2>A working chat in a dozen lines</h2>
                        <p>
                            Point it at any OpenAI-compatible server, such as llama.cpp, vLLM or a hosted API.
                            See the <a href={`${REPO_URL}#readme`}>README</a> for Anthropic, Claude Code, Codex and
                            the rest.
                        </p>
                        <CopyCommand command={INSTALL_COMMAND} />
                    </div>
                    <pre className="code-block"><code>{QUICK_START}</code></pre>
                </section>
            </main>

            <footer className="site-footer">
                <span>agentic-react-chat · MIT License</span>
                <nav>
                    <a href={REPO_URL}>GitHub</a>
                    <a href={NPM_URL}>npm</a>
                </nav>
            </footer>
        </div>
    );
}

function CopyCommand(p: { command: string }) {
    const [copied, setCopied] = useState(false);
    return (
        <button type="button" className="btn btn-code" onClick={copy} title="Copy to clipboard">
            <span className="btn-code-prompt" aria-hidden="true">$</span>
            <code>{p.command}</code>
            <span className="btn-code-hint">{copied ? 'Copied' : 'Copy'}</span>
        </button>
    );

    function copy() {
        void navigator.clipboard.writeText(p.command).then(() => {
            setCopied(true);
            setTimeout(() => setCopied(false), 1500);
        });
    }
}
