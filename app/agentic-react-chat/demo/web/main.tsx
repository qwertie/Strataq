import '@xterm/xterm/css/xterm.css';
import 'agentic-react-chat/chat.css';
import './demo.css';

import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';

import { DemoApp, loadSettings } from './DemoApp.js';

createRoot(document.getElementById('root')!).render(
    <StrictMode>
        <DemoApp initialSettings={await loadSettings()} />
    </StrictMode>,
);
