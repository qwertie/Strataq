import { observer } from '@legendapp/state/react';
import { type CSSProperties } from 'react';

import { type LiveValues } from '../../base/engine-types.ts';
import { type ConversationSizes, type SizedModel } from '../../base/model-sizes.ts';
import { getBound, getHelp, isIntList, type HelpTable, type SettingInfo } from '../../base/settings.ts';
import { Checkbox, NumberField, Select, TextField } from '../common/fields.tsx';
import { type Holder } from '../common/holders.ts';
import { t } from '../i18n.ts';
import { PathField } from './PathField.tsx';

/** Choices of an on/off setting; leaving it empty means the engine's default. */
const ON_OFF = [['on', t('On')], ['off', t('Off')]] as const;

/** Edits one setting of the catalog, with the widget its kind calls for and its help in an InfoTip.
 *  `value` holds the setting as engine-argument text (`true` for a present `flag`, `undefined` when absent);
 *  `live` supplies current values for help text and ranges that depend on them; `model`, the model whose figures a
 *  help table shows (all models' when it is undefined; no table for a model whose figures are unknown); `sizes`, its
 *  conversation sizes for help that quotes them. An empty field shows `defaultText` (the setting's default as the
 *  engine gives it), or the setting's own placeholder. A setting whose `actual` figure in `live` differs from the
 *  value shown gets an asterisk before its InfoTip, which gives the figure. */
export const SettingField = observer(function SettingField(p: {
    setting: SettingInfo;
    value: Holder<string | true | undefined>;
    live?: LiveValues;
    model?: SizedModel;
    sizes?: ConversationSizes;
    defaultText?: string;
    startFolder?: string;
    style?: CSSProperties;
}) {
    const s = p.setting, raw = p.value.get();
    const table = s.helpTable?.(p.model);
    const defaultText = p.defaultText ?? s.default;
    const actual = s.actual ? p.live?.[s.actual] : undefined;
    const isActualOther = actual != null && raw !== undefined && String(actual) !== String(raw);
    const common = {
        label: isActualOther ? `${s.label} *` : s.label,
        infoWidth: table?.rows.length ? 740 : undefined,
        info: <>
            <span className="setting-help"><code>{s.flag}</code>: {getHelp(s, p.live, p.sizes)}</span>
            {table?.rows.length ? <HelpTableView table={table}/> : undefined}
            {isActualOther && <p>{t('* Actual memory allocation: {n} MiB',
                { n: String(actual).replaceAll(',', ', ') })}</p>}
        </>,
        placeholder: s.placeholder ?? (defaultText ? t('default: {value}', { value: defaultText }) : t('default')),
        style: p.style,
    };
    const text: Holder<string | undefined> = {
        get: () => (typeof raw === 'string' ? raw : undefined),
        set: v => p.value.set(v),
        name: p.value.name,
    };
    switch (s.kind) {
    case 'flag':
        return <Checkbox {...common} value={{ get: () => raw === true, set: v => p.value.set(v || undefined) }}/>;
    case 'switch':
        return <Select {...common} value={text} choices={ON_OFF} emptyLabel={getEmptyLabel(ON_OFF)}/>;
    case 'words':
        return <Select {...common} value={raw === true && s.bare ? { ...text, get: () => s.bare } : text}
            choices={s.words ?? []} emptyLabel={getEmptyLabel(s.words ?? [])}/>;
    case 'file':
    case 'folder':
        return <PathField {...common} kind={s.kind} value={text} startFolder={p.startFolder}/>;
    case 'int-list':
        return <TextField {...common} value={text} error={raw === undefined ? undefined
            : !isIntList(raw) ? t('Give whole numbers, separated by commas.')
            : getListError(String(raw), s.minEach?.(p.live ?? {}), s.maxEach?.(p.live ?? {}))}/>;
    case 'int':
    case 'number':
        // A value such as "auto" is not a number; edit it as text so that it is kept
        if (typeof raw === 'string' && !Number.isFinite(Number(raw)))
            return <TextField {...common} value={text}/>;
        return <NumberField {...common} unit={s.unit} min={getBound(s.min, p.live)} max={getBound(s.max, p.live)}
            value={{
                get: () => (typeof raw === 'string' ? Number(raw) : undefined),
                set: v => p.value.set(v === undefined ? undefined : String(v)),
                name: p.value.name,
            }}/>;
    default:
        return <TextField {...common} value={text}/>;
    }

    /** Gets the label of a drop-down list's empty choice: the default, by its label among `choices`. */
    function getEmptyLabel(choices: readonly (readonly [string, string])[]) {
        const label = choices.find(([value]) => value === defaultText)?.[1] ?? defaultText;
        return label ? t('(default: {value})', { value: label }) : t('(default)');
    }
});

/** Gets the problem with the first number of int-list `value` above its maximum in `most`, if there is one: the
 *  last of `most` serves the numbers beyond it. */
function getListError(value: string, least: readonly number[] | undefined, most: readonly number[] | undefined) {
    const numbers = value.split(',').map(Number);
    const low = numbers.findIndex((n, i) => n < (getBoundAt(least, i) ?? -Infinity));
    const high = numbers.findIndex((n, i) => n > (getBoundAt(most, i) ?? Infinity));
    return low >= 0 ? t('At least {n}', { n: getBoundAt(least, low)! })
        : high >= 0 ? t('At most {n}', { n: getBoundAt(most, high)! }) : undefined;

    function getBoundAt(bounds: readonly number[] | undefined, i: number) {
        return bounds?.length ? bounds[Math.min(i, bounds.length - 1)] : undefined;
    }
}

/** Shows a setting's help table. */
function HelpTableView(p: { table: HelpTable }) {
    return (
        <table className="md-table help-table">
            <thead><tr>{p.table.head.map(h => <th key={h}>{h}</th>)}</tr></thead>
            <tbody>{p.table.rows.map((row, i) => <tr key={i}>{row.map((cell, j) => <td key={j}>{cell}</td>)}</tr>)}
            </tbody>
        </table>);
}
