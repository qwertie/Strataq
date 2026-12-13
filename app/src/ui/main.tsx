// (first: the other modules' texts are translated as they load)
import './i18n.ts';

import { createRoot } from 'react-dom/client';

import './app.css';
import { App } from './App.tsx';

// A file dropped outside a drop target would otherwise replace the page with that file
for (const type of ['dragover', 'drop'] as const) {
    window.addEventListener(type, e => e.preventDefault());
}

createRoot(document.getElementById('root')!).render(<App/>);
