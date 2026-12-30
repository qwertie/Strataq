import { render } from '@testing-library/react';
import { expect, it } from 'vitest';

import { MarkdownView } from '../output/MarkdownView.js';

it('Bug_2026_12_ListNumbers numbers each ordered list from its own start', () => {
    const { container } = render(<MarkdownView turnId="t" turnIndex={0}
        text={'1. One\n2. Two\n\nText\n\n1. Again\n\nText\n\n7. Seven'} />);
    const markers = [...container.querySelectorAll<HTMLElement>('.arc-md-li')].map(li => li.style.listStyleType);
    expect(markers).toEqual(['"1. "', '"2. "', '"1. "', '"7. "']);
});
