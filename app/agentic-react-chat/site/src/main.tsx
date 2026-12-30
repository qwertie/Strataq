import '@xterm/xterm/css/xterm.css';
import 'agentic-react-chat/chat.css';
import './site.css';
import './demo/demo.css';

import { initUi } from '@loyc/hydral/react';
import { htmlHead } from '@loyc/hydral-html';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';

import { App } from './App.js';

// ARC renders through the Hydral widget registries, which the HTML head fills
initUi({ heads: htmlHead, language: 'en' });

createRoot(document.getElementById('root')!).render(
    <StrictMode>
        <App />
    </StrictMode>,
);
