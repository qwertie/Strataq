// Translation comes from @loyc/hydral, so that ARC's phrases and the widgets' own phrases go
// through one set of translators (see Hydral's docs/translation.md).
export {
    chooseLanguage, choosePlural, fillPlaceholders, getLanguage, makeTranslator, mergeTranslationMaps, setLanguage,
    setTranslators, splitLanguageCode, t, widgetTranslations,
} from '@loyc/hydral';
export type { PhraseValues, Translation, TranslationMap, Translator } from '@loyc/hydral';
