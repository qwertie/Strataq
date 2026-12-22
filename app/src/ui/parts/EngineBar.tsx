import { observer } from '@legendapp/state/react';

import { Button } from '../common/fields.tsx';
import { Icon } from '../common/Icon.tsx';
import { ProgressBar } from '../common/ProgressBar.tsx';
import { describeActivity } from '../data/engine-activity.ts';
import { cancelLoad, stopRequests, switchModel } from '../data/model-actions.ts';
import { server$ } from '../data/server.ts';
import { sumSpeeds } from '../data/speed-figures.ts';
import { t } from '../i18n.ts';

/** The bar above every page: which model is loaded, with a list to switch it, and what it does now, with its progress
 *  and speed and a button that stops it. */
export const EngineBar = observer(function EngineBar() {
    const status = server$.status.get(), connected = server$.connected.get();
    const activity = describeActivity(status, connected, sumSpeeds(server$.history.get()));
    const names = server$.configs.get().map(c => c.name);
    const current = status?.loading ?? status?.model?.config ?? '';
    const active = status?.active ?? [];
    return (
        <header className="engine-bar" data-state={activity.state}>
            <span className="engine-dot" aria-hidden/>
            <select className="engine-model" aria-label={t('Model')} value={current}
                disabled={!connected || !!status?.loading || !names.length && !current}
                onChange={e => void switchModel(e.target.value || undefined)}>
                <option value="">{current ? t('Unload the model') : t('Load a model…')}</option>
                {[...new Set([...names, ...current ? [current] : []])].map(name =>
                    <option key={name} value={name}>{name}</option>)}
            </select>
            <div className="engine-activity" title={activity.detail}>
                <div className="engine-text" role="status">
                    <b>{activity.text}</b>
                    {activity.detail && <span className="muted"> {activity.detail}</span>}
                </div>
                {activity.state === 'busy' && <ProgressBar fraction={activity.fraction} label={activity.text}/>}
            </div>
            {activity.speed && <span className="engine-speed">{activity.speed}</span>}
            {status?.loading
                ? <Button disabled={status.isCancelling} onClick={() => void cancelLoad()}>{t('Cancel')}</Button>
                : active.length > 0 && <Button onClick={() => void stopRequests(active.map(r => r.id))}>
                    <Icon name="stop" size={14}/>{active.length > 1 ? t('Stop all') : t('Stop')}</Button>}
        </header>);
});
