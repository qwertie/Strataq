import { describe, expect, it } from 'vitest';

import { findClosestInTranscript, findInText, findInTranscript } from '../core/transcript-search.js';
import { getTurnText } from '../turns.js';
import type { ChatTurn } from '../types.js';
import { makeTextTurn } from './turn-helpers.js';

describe('findInTranscript', () => {
    const turns = [
        turn('u1', 'Please add a dark mode toggle.', 'user'),
        turn('a1', 'I will add a **dark mode** toggle. Then I will add a dark mode toggle test.'),
        turn('a2', 'Done: "I will add a dark mode toggle"'),
    ];

    it('finds every exact match in turns of the given roles, in order, before a point', () => {
        const before = { turnIndex: 2, offset: 0 };
        const matches = findInTranscript(turns, 'add a dark mode toggle', { before });
        expect(matches.map(match => [match.turnId, slice(turns, match)])).toEqual([
            ['u1', 'add a dark mode toggle'],
            ['a1', 'add a dark mode toggle'],
        ]);
        expect(matches.every(match => match.isExact)).toBe(true);

        const assistant = findInTranscript(turns, 'add a dark mode toggle', { before, roles: ['assistant'] });
        expect(assistant.map(match => match.start))
            .toEqual([getTurnText(turns[1]).indexOf('add a dark mode toggle test')]);
    });

    it('ignores case, spacing, quote styles and Markdown markers only when nothing matches exactly', () => {
        const before = { turnIndex: 2, offset: 0 };
        const matches = findInTranscript(turns, 'I Will add a dark  mode toggle.', { before });
        expect(matches.map(match => slice(turns, match))).toEqual(['I will add a **dark mode** toggle.']);
        expect(matches[0].isExact).toBe(false);

        const curly = [turn('a', 'It\'s the `cleanup` hook'), turn('b', 'x')];
        expect(findInTranscript(curly, 'It’s the cleanup hook').map(match => slice(curly, match)))
            .toEqual(['It\'s the `cleanup` hook']);
    });

    it('skips the ranges that isExcluded excludes, and text after the given point', () => {
        const excluded = findInTranscript(turns, 'I will add a dark mode toggle', {
            isExcluded: (item, start) => item.id === 'a2' && start > 0,
        });
        expect(excluded.map(match => [match.turnId, match.isExact])).toEqual([['a1', true]]);

        const before = findInTranscript(turns, 'toggle test', { before: { turnIndex: 1, offset: 40 } });
        expect(before).toEqual([]);
    });
});

describe('findInText', () => {
    it('finds text between two offsets, exactly or else loosely', () => {
        const text = 'One. Two **three** four. Five';
        expect(findInText(text, 'three', 0, text.length)).toEqual({ start: 11, end: 16, isExact: true });
        expect(findInText(text, 'two three', 0, text.length))
            .toEqual({ start: text.indexOf('Two'), end: text.indexOf('three') + 5, isExact: false });
        expect(findInText(text, 'Five', 0, text.indexOf('Five'))).toBeUndefined();
    });
});

describe('findClosestInTranscript', () => {
    it('Regression_2026_12_1 skips excluded candidates when suggesting the closest text', () => {
        const turns = [
            turn('a1', 'I will build tasteful buttons.'),
            turn('a2', '- Done: "I will make tasteful buttons"'),
        ];
        const closest = findClosestInTranscript(turns, 'I will make tasteful buttons', {
            isExcluded: item => item.id === 'a2',
        });
        expect(closest?.turnId).toBe('a1');
    });

    it('finds the stretch of text that shares the most words with what was not found', () => {
        const turns = [
            turn('a1', 'Hello there. I\'ll make tasteful styled buttons for the app. Bye.'),
            turn('a2', 'Something else entirely about buttons.'),
        ];
        const closest = findClosestInTranscript(turns, 'I will make tasteful styled buttons');
        expect(closest && slice(turns, closest)).toBe('I\'ll make tasteful styled buttons');
        expect(findClosestInTranscript(turns, 'completely unrelated words here')).toBeUndefined();
    });
});

function turn(id: string, content: string, role: ChatTurn['role'] = 'assistant'): ChatTurn {
    return makeTextTurn(role, content, id);
}

function slice(turns: readonly ChatTurn[], match: { turnIndex: number; start: number; end: number }): string {
    return getTurnText(turns[match.turnIndex]).slice(match.start, match.end);
}
