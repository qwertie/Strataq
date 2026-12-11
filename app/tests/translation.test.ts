import { afterEach, describe, expect, it } from 'vitest';

import { describePreparing, STARTING_ENGINE, translateLoadStep } from '../src/base/load-steps.ts';
import { chooseLanguage, mergeCatalogs, setTranslations, translate, type Catalog } from '../src/base/translation.ts';
import { checkCatalog, findKeyClashes, findTexts } from '../scripts/i18n/texts.ts';

const CATALOG = mergeCatalogs([
    { 'Send': { de: 'Senden' }, 'monitor.help': { en: 'Long help', de: 'Lange Hilfe' } },
    { 'Send': { fr: 'Envoyer' }, 'Ask {model} something.': { de: 'Frag {model} etwas.' } },
]);

describe('translate', () => {
    it('finds a text by key, then by its English, else gives the English, with its values put in', () => {
        expect(translate(CATALOG, 'de', 'Send')).toBe('Senden');
        expect(translate(CATALOG, 'fr', 'Send')).toBe('Envoyer');   // (from the second file)
        expect(translate(CATALOG, 'de', 'Long help', undefined, 'monitor.help')).toBe('Lange Hilfe');
        expect(translate(CATALOG, 'ja', 'Send')).toBe('Send');
        expect(translate(CATALOG, 'de', 'Ask {model} something.', { model: 'Qwen' })).toBe('Frag Qwen etwas.');
        expect(translate(CATALOG, 'en', '{a} and {b}', { a: 1 })).toBe('1 and {b}');
        expect(translate(CATALOG, 'en', 'Updated help', undefined, 'monitor.help')).toBe('Updated help');
    });

    it("chooses the first of the reader's languages that the page has", () => {
        expect(chooseLanguage(['tlh', 'de-AT', 'fr'])).toBe('de');
        expect(chooseLanguage(['tlh'])).toBe('en');
    });
});

describe('translateLoadStep', () => {
    afterEach(() => setTranslations({}, 'en'));

    it("translates the load steps the server writes, and keeps the pack maker's other lines", () => {
        setTranslations({ [STARTING_ENGINE]: { de: 'Die Engine startet.' },
            'Preparing the model for the engine (first load only).': { de: 'Vorbereiten.' },
            'Preparing the model for the engine (first load only): {done} of {total} GB':
                { de: 'Vorbereiten: {done} von {total} GB' } }, 'de');
        expect(translateLoadStep(STARTING_ENGINE)).toBe('Die Engine startet.');
        expect(translateLoadStep(describePreparing())).toBe('Vorbereiten.');
        expect(translateLoadStep(describePreparing(3e8, 5e8))).toBe('Vorbereiten: 0.3 von 0.5 GB');
        expect(translateLoadStep('experts.bin: 40 layers')).toBe('experts.bin: 40 layers');
    });

    it("translates the engine's STATUS texts, and keeps the ones it does not know", () => {
        setTranslations({ "Reading the model's weights": { de: 'Gewichte lesen' },
            'Setting up the memory pools': { de: 'Speicherpools einrichten' },
            'Loading the experts in the background: {percent}%': { de: 'Experten laden: {percent} %' } }, 'de');
        expect(translateLoadStep("Reading the model's weights")).toBe('Gewichte lesen');
        expect(translateLoadStep('Setting up the memory pools')).toBe('Speicherpools einrichten');
        expect(translateLoadStep('Loading the experts in the background: 42%')).toBe('Experten laden: 42 %');
        expect(translateLoadStep('Loading the experts in the background: many')).toBe(
            'Loading the experts in the background: many');
        expect(translateLoadStep('Warming up')).toBe('Warming up');
    });
});

describe('the i18n script', () => {
    const SOURCE = `const a = t('Send'), b = t('Ask {model} ' + 'something.', { model }), c = t(name);
        const d = t('Long help', 'monitor.help'), e = t('Other help', { n }, 'monitor.help');
        const f = t('Unused key', 'k');`;

    it("finds t() calls' English, joined pieces too, and their keys", () => {
        const { texts, problems } = findTexts(SOURCE, 'x.tsx');
        expect(texts.map(x => [x.english, x.key])).toEqual([['Send', undefined],
            ['Ask {model} something.', undefined], ['Long help', 'monitor.help'], ['Other help', 'monitor.help'],
            ['Unused key', 'k']]);
        expect(problems).toEqual(['x.tsx:1: the English of t() must be written out as text']);
        expect(findKeyClashes(texts)).toEqual(['x.tsx:2: key monitor.help has other English at x.tsx:2']);
    });

    it('lists missing, stale and unused translations', () => {
        const catalog: Catalog = { ...CATALOG, Gone: { de: 'Weg' } };
        const check = checkCatalog(findTexts(SOURCE, 'x.tsx').texts, catalog);
        expect(check.missing.de!.map(x => x.english)).toEqual(['Unused key']);
        expect(check.missing.fr!.map(x => x.english)).toEqual(['Ask {model} something.', 'Long help', 'Other help',
            'Unused key']);
        expect(check.stale.map(x => x.english)).toEqual(['Other help']);
        expect(check.unused).toEqual(['Gone']);
    });

    it('accepts translations found under the English when a key has no translation', () => {
        const check = checkCatalog([{ english: 'Send', key: 'send-button', at: 'x.tsx:1' }], CATALOG);
        expect(check.missing.de).toBeUndefined();
        expect(check.missing.fr).toBeUndefined();
    });
});
