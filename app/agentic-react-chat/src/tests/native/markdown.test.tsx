import { render } from '@testing-library/react';
import { expect, it } from 'vitest';

import { MarkdownView } from '../../output/MarkdownView.js';

it('Regression_2026_12_SoftBreaks collapses white space in Markdown text as CSS does, but not hard breaks', () => {
    const { container } = render(<MarkdownView turnId="t" turnIndex={0} text={'One\ntwo  **three**   four  \nfive'} />);
    expect(container.textContent).toBe('One two three four\nfive');
});
