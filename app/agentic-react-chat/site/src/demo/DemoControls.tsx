import { e, type LabelPlacement } from '@loyc/hydral/react';
import { reactive } from 'agentic-react-chat';
import { Fragment } from 'react';

import { HYDRAL_URL } from '../links.js';
import {
    FEATURES, MODES, PLATFORMS, THEMES, VIEWS, WIDGET_SETS, type DemoSettings, type FeatureId,
} from './demo-settings.js';

/** The controls under the demo's window, which choose how ARC is assembled and styled. */
export const DemoControls = reactive(function DemoControls(p: {
    settings: DemoSettings;
    onChange(change: Partial<DemoSettings>): void;
}) {
    return (
        <div className="demo-controls">
            <div className="demo-controls-heading">
                <h2>Same&nbsp;chat, any&nbsp;platform, any&nbsp;layout</h2>
                <p>Multiplatform powered by <a href={HYDRAL_URL}>Hydral</a></p>
            </div>
            <div className="demo-controls-widgets">
                <div className="demo-controls-row demo-platforms" role="group" aria-label="Widget set">
                    {PLATFORMS.map(({ id, label }) => (
                        <Fragment key={id}>
                            {choice(label, WIDGET_SETS.filter(set => set.platform === id), 'widgets', 'top')}
                        </Fragment>
                    ))}
                </div>
                {choice('View', VIEWS, 'view')}
                <div className="demo-controls-row">
                    {choice('Color mode', MODES, 'mode')}
                    <span className="demo-controls-dot" aria-hidden="true">•</span>
                    {choice('Theme', THEMES, 'theme')}
                </div>
                <e.ToggleButtons
                    className="demo-segments demo-features"
                    label="Features"
                    labelPlacement="none"
                    list={FEATURES.map(feature => feature.id)}
                    getLabel={id => FEATURES.find(feature => feature.id === id)?.label}
                    value={{ get: getFeatures, set: setFeatures }}
                />
            </div>
        </div>
    );

    function choice<K extends 'view' | 'widgets' | 'mode' | 'theme'>(
        label: string, options: readonly { id: DemoSettings[K]; label: string }[], key: K,
        labelPlacement: LabelPlacement = 'none',
    ) {
        return (
            <e.SegmentedControl
                className="demo-segments"
                label={label}
                labelPlacement={labelPlacement}
                list={options.map(option => option.id)}
                getLabel={id => options.find(option => option.id === id)?.label}
                value={{ get: () => p.settings[key], set: value => p.onChange({ [key]: value }) }}
            />
        );
    }

    function getFeatures(): FeatureId[] {
        return FEATURES.filter(feature => p.settings[feature.id]).map(feature => feature.id);
    }

    function setFeatures(ids: readonly FeatureId[]) {
        const changed = FEATURES.filter(feature => p.settings[feature.id] !== ids.includes(feature.id));
        p.onChange(Object.fromEntries(changed.map(feature => [feature.id, ids.includes(feature.id)])));
    }
});
