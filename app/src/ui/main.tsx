// (first: the other modules' texts are translated as they load)
import './i18n.ts';

import { createRoot } from 'react-dom/client';

import './app.css';
import { App } from './App.tsx';

createRoot(document.getElementById('root')!).render(<App/>);
