import { makeLooseText } from './words.js';

/** How `findTextRanges` matches: exactly, or loosely (ignoring case, spacing, curly vs straight
 *  quotes and Markdown markers, as `makeLooseText` does). */
export type TextMatching = 'exact' | 'loose';

/** Options for `findTextRanges`. */
export interface TextSearchOptions {
    matching: TextMatching;
    /** A CSS selector for the elements to search in the root (default: the whole root). They
     *  shouldn't be inside each other. */
    scope?: string;
    /** A CSS selector for elements to leave out of the text, e.g. footnote markers. */
    skip?: string;
}

/** Options for `highlightSelectionMatches`. */
export interface SelectionMatchOptions extends TextSearchOptions {
    /** The name of the highlight in `CSS.highlights`, styled in CSS by `::highlight(name)`. */
    name: string;
    /** The fewest characters a selection needs, besides spaces at its ends (default: 2). */
    minChars?: number;
    /** How long after the selection or the root changes it is searched, at most once in this time,
     *  so that the matches keep up while the root changes steadily, e.g. as an agent writes
     *  (default: 100 ms). */
    delayMs?: number;
}

/** Text gathered from the DOM, and the text nodes it came from. */
interface TextMap {
    text: string;
    /** The text nodes, in order, and the offset in `text` of each. */
    pieces: { node: Text; start: number }[];
}

/** Elements always left out of the text: e.g. a textarea's child text is only its initial value. */
const ALWAYS_SKIPPED = 'textarea, script, style';
/** Tags of the elements whose text `mapText` puts on lines of its own, as browsers do. */
const BLOCK_TAGS = new Set([
    'ADDRESS', 'ARTICLE', 'ASIDE', 'BLOCKQUOTE', 'BR', 'DD', 'DETAILS', 'DIV', 'DL', 'DT', 'FIGCAPTION', 'FIGURE',
    'FOOTER', 'H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'HEADER', 'HR', 'LI', 'MAIN', 'NAV', 'OL', 'P', 'PRE', 'SECTION',
    'SUMMARY', 'TABLE', 'TD', 'TH', 'TR', 'UL',
]);

/** Highlights every occurrence, in the text of `root`, of the text selected anywhere in its
 *  document (see `readSelectedText`), e.g. in a text field, using the CSS Custom Highlight API,
 *  which paints ranges without changing the DOM (so it doesn't disturb the selection). It
 *  searches at once, and again whenever the selection or `root` changes, until the returned
 *  function is called. It does nothing in browsers without the API. */
export function highlightSelectionMatches(root: HTMLElement, options: SelectionMatchOptions): () => void {
    const registry: HighlightRegistry | undefined = typeof CSS === 'undefined' ? undefined : CSS.highlights;
    if (!registry || typeof Highlight === 'undefined') {
        return () => {};
    }
    const doc = root.ownerDocument;
    const minChars = options.minChars ?? 2;
    const delayMs = options.delayMs ?? 100;
    // Roots that use the same name share its highlight, e.g. conversations shown side by side
    const highlight = registry.get(options.name) ?? new Highlight();
    registry.set(options.name, highlight);
    let ranges: Range[] = [];
    let timer: ReturnType<typeof setTimeout> | undefined;
    const observer = new MutationObserver(schedule);
    doc.addEventListener('selectionchange', schedule);
    schedule();
    return () => {
        clearTimeout(timer);
        observer.disconnect();
        doc.removeEventListener('selectionchange', schedule);
        showRanges([]);
    };

    function schedule() {
        timer ??= setTimeout(() => {
            timer = undefined;
            update();
        }, delayMs);
    }

    function update() {
        const selected = readSelectedText(doc, options.skip).trim();
        if (selected.length >= minChars) {
            // To find the text in what `root` draws later, e.g. as the agent writes
            observer.observe(root, { childList: true, subtree: true, characterData: true });
            showRanges(findTextRanges(root, selected, options));
        } else {
            observer.disconnect();
            showRanges([]);
        }
    }

    function showRanges(next: Range[]) {
        for (const range of ranges) {
            highlight.delete(range);
        }
        for (const range of next) {
            highlight.add(range);
        }
        ranges = next;
    }
}

/** Finds the occurrences of `needle` that don't overlap in the text of `root`, which leaves out
 *  the elements matching `options.skip` and puts blocks on lines of their own, as
 *  `readSelectedText` does. */
export function findTextRanges(root: Element, needle: string, options: TextSearchOptions): Range[] {
    const map = mapText(options.scope ? Array.from(root.querySelectorAll(options.scope)) : [root], options.skip);
    return findAll(map.text, needle, options.matching).map(match => {
        const range = root.ownerDocument.createRange();
        const start = locate(map, match.start, false);
        const end = locate(map, match.end, true);
        range.setStart(start.node, start.offset);
        range.setEnd(end.node, end.offset);
        return range;
    });
}

/** Reads the text selected in `doc`: in the focused text field if there is one, else in the page,
 *  leaving out the elements that match the CSS selector `skip`, e.g. footnote markers that aren't
 *  part of the text. Without `skip`, it is the browser's `Selection.toString()`; with it, blocks
 *  (paragraphs, list items...) are separated by newlines. */
export function readSelectedText(doc: Document, skip?: string): string {
    const field = findTextField(doc.activeElement);
    if (field) {
        return field.value.slice(field.selectionStart ?? 0, field.selectionEnd ?? 0);
    }
    const selection = doc.getSelection();
    if (!selection || selection.isCollapsed) {
        return '';
    }
    if (!skip) {
        return selection.toString();
    }
    const fragments: Node[] = [];
    for (let i = 0; i < selection.rangeCount; i++) {
        fragments.push(selection.getRangeAt(i).cloneContents());
    }
    return mapText(fragments, skip).text;
}

function findTextField(element: Element | null): HTMLTextAreaElement | HTMLInputElement | undefined {
    const field = element instanceof HTMLTextAreaElement || element instanceof HTMLInputElement ? element : undefined;
    // Only fields of text have a selection; that of a checkbox, say, is null
    return field?.selectionStart !== null ? field : undefined;
}

/** Gathers the text in `nodes`, without the elements that match `skip`, with blocks on lines of
 *  their own. */
function mapText(nodes: readonly Node[], skip: string | undefined): TextMap {
    const skipped = skip ? `${ALWAYS_SKIPPED}, ${skip}` : ALWAYS_SKIPPED;
    const map: TextMap = { text: '', pieces: [] };
    for (const node of nodes) {
        visit(node);
    }
    return map;

    function visit(node: Node) {
        if (node instanceof Text) {
            map.pieces.push({ node, start: map.text.length });
            map.text += node.data;
            return;
        }
        const element = node instanceof Element ? node : undefined;
        if (element?.matches(skipped)) {
            return;
        }
        const isBlock = element !== undefined && BLOCK_TAGS.has(element.tagName);
        if (isBlock) {
            map.text += '\n';
        }
        for (let child = node.firstChild; child; child = child.nextSibling) {
            visit(child);
        }
        if (isBlock) {
            map.text += '\n';
        }
    }
}

/** Finds the occurrences of `needle` in `text` that don't overlap. */
function findAll(text: string, needle: string, matching: TextMatching): { start: number; end: number }[] {
    const loose = matching === 'loose' ? makeLooseText(text) : undefined;
    const haystack = loose?.text ?? text;
    const wanted = loose ? makeLooseText(needle).text.trim() : needle;
    const found: { start: number; end: number }[] = [];
    let index = wanted ? haystack.indexOf(wanted) : -1;
    while (index >= 0) {
        const end = index + wanted.length;
        found.push(loose ? { start: loose.offsets[index], end: loose.offsets[end - 1] + 1 } : { start: index, end });
        index = haystack.indexOf(wanted, end);
    }
    return found;
}

/** Finds the text node and offset of offset `index` of `map.text`: the start of a character, or
 *  if `isEnd`, the end of the character before it. */
function locate(map: TextMap, index: number, isEnd: boolean): { node: Text; offset: number } {
    let low = 0;
    let high = map.pieces.length - 1;
    // The last piece that starts at or before (or, for an end, before) `index`
    while (low < high) {
        const mid = (low + high + 1) >> 1;
        const start = map.pieces[mid].start;
        if (isEnd ? start < index : start <= index) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    const piece = map.pieces[low];
    return { node: piece.node, offset: Math.min(index - piece.start, piece.node.length) };
}
