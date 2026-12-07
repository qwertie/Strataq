import { createRoot } from 'react-dom/client';

import '../app.css';
import './benchmarks.css';
import { BenchmarksPage } from './BenchmarksPage.tsx';

createRoot(document.getElementById('root')!).render(<BenchmarksPage/>);
