import '@xterm/xterm/css/xterm.css';
import 'agentic-react-chat/chat.css';
import './demo.css';

import { initUi } from '@loyc/hydral/react';
import { htmlHead } from '@loyc/hydral-html';
import { connectEngine, pairDevice } from 'agentic-react-chat';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';

import { ENGINE_PATH } from '../shared/api.js';
import { DemoApp } from './DemoApp.js';
import { PairingForm } from './PairingForm.js';

// ARC renders through the Hydral widget registries, which the HTML head fills
initUi({ heads: htmlHead, language: 'en' });

const TOKEN_KEY = 'arc-demo-token';
const url = `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}${ENGINE_PATH}`;
const root = createRoot(document.getElementById('root')!);
await start();

/** Shows the chat, or asks to pair this device first if the server doesn't know it. */
async function start(): Promise<void> {
    try {
        const engine = await connectEngine({ url, token: localStorage.getItem(TOKEN_KEY) ?? undefined });
        root.render(<StrictMode><DemoApp engine={engine} /></StrictMode>);
    } catch (error) {
        console.warn(error);
        root.render(<PairingForm pair={pair} />);
    }
}

async function pair(code: string, name: string): Promise<void> {
    localStorage.setItem(TOKEN_KEY, await pairDevice({ url }, code, name));
    await start();
}
