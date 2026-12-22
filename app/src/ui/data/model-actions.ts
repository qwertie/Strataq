import { askToConfirm } from '../common/Dialog.tsx';
import { t } from '../i18n.ts';
import { callApi, refreshModelConfigs, server$ } from './server.ts';

/** Loads the model of configuration `name` in place of the loaded one, or with `undefined` only unloads that one.
 *  Asks first when that would end requests. A load that fails is told by the server's status (modelError). */
export async function switchModel(name: string | undefined) {
    const active = server$.status.peek()?.active.length ?? 0;
    if (active && !await askToConfirm({ title: t('The model is working'), danger: true,
        confirmLabel: name ? t('Stop it and switch') : t('Stop it and unload'),
        message: t('{n} requests have not finished. They end if you go on.', { n: active }, 'model.busy') }))
        return;
    await callApi('POST', name ? `/api/model-configs/${encodeURIComponent(name)}/load` : '/api/unload')
        .catch(() => {});
    await refreshModelConfigs().catch(() => {});
}

/** Cancels the load under way. */
export const cancelLoad = () => callApi('POST', '/api/unload').catch(() => {});

/** Cancels the requests with `ids`; their clients get what was written so far. */
export async function stopRequests(ids: readonly string[]) {
    await Promise.all(ids.map(id => callApi('POST', `/api/requests/${encodeURIComponent(id)}/cancel`)
        .catch(() => {})));
}
