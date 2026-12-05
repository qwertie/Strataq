import { observer } from '@legendapp/state/react';
import { type CSSProperties } from 'react';

import { getBound, getHelp, type LiveValues, type SettingInfo } from '../../base/settings.ts';
import { Checkbox, NumberField, Select, TextField } from '../common/fields.tsx';
import { type Holder } from '../common/holders.ts';
import { PathField } from './PathField.tsx';

/** Choices of an on/off setting; leaving it empty means the engine's default. */
const ON_OFF = [['on', 'On'], ['off', 'Off']] as const;

/** Edits one setting of the catalog, with the widget its kind calls for and its help in an InfoTip.
 *  `value` holds the setting as engine-argument text (`true` for a present `flag`, `undefined` when absent);
 *  `live` supplies current values for help text and ranges that depend on them. */
export const SettingField = observer(function SettingField(p: {
    setting: SettingInfo;
    value: Holder<string | true | undefined>;
    live?: LiveValues;
    startFolder?: string;
    style?: CSSProperties;
}) {
    const s = p.setting, raw = p.value.get();
    const common = {
        label: <>{s.risky ? '⚠ ' : ''}{s.label}</>, info: <><code>{s.flag}</code>: {getHelp(s, p.live)}</>,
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
        return <Select {...common} value={text} choices={ON_OFF} emptyLabel="(default)"/>;
    case 'words':
        return <Select {...common} value={text} choices={s.words ?? []} emptyLabel="(default)"/>;
    case 'file':
    case 'folder':
        return <PathField {...common} kind={s.kind} value={text} startFolder={p.startFolder}/>;
    case 'int':
    case 'number':
        // A value such as "auto" is not a number; edit it as text so that it is kept
        if (typeof raw === 'string' && !Number.isFinite(Number(raw)))
            return <TextField {...common} value={text}/>;
        return <NumberField {...common} unit={s.unit} placeholder="default"
            min={getBound(s.min, p.live)} max={getBound(s.max, p.live)}
            value={{
                get: () => (typeof raw === 'string' ? Number(raw) : undefined),
                set: v => p.value.set(v === undefined ? undefined : String(v)),
                name: p.value.name,
            }}/>;
    default:
        return <TextField {...common} value={text}/>;
    }
});
