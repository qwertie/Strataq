import '@xterm/xterm/css/xterm.css';
import 'agentic-react-chat/chat.css';
import './site.css';

import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';

import { App } from './App.js';

createRoot(document.getElementById('root')!).render(
    <StrictMode>
        <App />
    </StrictMode>,
);
