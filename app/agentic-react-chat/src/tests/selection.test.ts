import { afterEach, describe, expect, it } from 'vitest';

import { findTextRanges, readSelectedText } from '../selection.js';

afterEach(() => {
    document.body.innerHTML = '';
    document.getSelection()?.removeAllRanges();
});

describe('readSelectedText', () => {
    it('reads the selection of the focused text field', () => {
        document.body.innerHTML = '<p>page text</p><textarea>Hello world</textarea>';
        selectContents(document.querySelector('p')!);
        const field = document.querySelector('textarea')!;
        field.focus();
        field.setSelectionRange(6, 11);
        expect(readSelectedText(document)).toBe('world');
    });

    it('leaves out the elements that match skip, and puts blocks on lines of their own', () => {
        document.body.innerHTML = '<div><p>foo<span class="note"><sup>1</sup></span> bar</p><p>baz</p></div>';
        selectContents(document.querySelector('div')!);
        expect(readSelectedText(document, '.note')).toBe('\nfoo bar\n\nbaz\n');
    });

    it('reads nothing when nothing is selected', () => {
        document.body.innerHTML = '<p>text</p>';
        expect(readSelectedText(document, '.note')).toBe('');
    });
});

describe('findTextRanges', () => {
    it('finds the text exactly or loosely in the scope, across elements, without the skipped ones', () => {
        document.body.innerHTML = '<div class="b"><p>First <b>foo</b><span class="note">1</span> bar.</p></div>'
            + '<div class="b"><textarea>foo bar</textarea>Then FOO  bar</div><footer>foo bar</footer>';
        const find = (matching: 'exact' | 'loose') => findTextRanges(document.body, 'foo bar', {
            matching,
            scope: '.b',
            skip: '.note',
        }).map(range => range.toString());
        expect(find('exact')).toEqual(['foo1 bar']);
        expect(find('loose')).toEqual(['foo1 bar', 'FOO  bar']);
    });
});

function selectContents(element: Element) {
    const range = document.createRange();
    range.selectNodeContents(element);
    document.getSelection()!.removeAllRanges();
    document.getSelection()!.addRange(range);
}
