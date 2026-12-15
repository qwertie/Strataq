import { observable } from '@legendapp/state';
import { useEffect, useState } from 'react';

import { type MemoryReport } from '../../base/engine-types.ts';
import { callApi, server$, usePolling } from './server.ts';

/** The live settings changed since they were last saved as the defaults of model configuration `config`. Kept
 *  outside the tabs, so that leaving one does not forget them. */
const unsaved$ = observable({ config: '', names: [] as string[] });
// (a load, of the same configuration too, starts the engine with the saved settings)
server$.status.loading.onChange(({ value }) => value && unsaved$.names.set([]));

/** Polls the loaded engine's memory report (its memories, conversations and live settings) every 3 seconds, and
 *  forgets it when another model loads. Used by the Monitor and Settings tabs. `changeSettings` changes live
 *  settings and keeps the engine's report afterwards; with `save`, they and the settings changed earlier (`unsaved`)
 *  become the model configuration's defaults. It throws the engine's refusal. */
export function useMemoryReport() {
    const status = server$.status.get();
    const loaded = !!status?.model;
    const config = status?.model?.config ?? '';
    const unsaved = unsaved$.config.get() === config ? unsaved$.names.get() : [];
    const [memory, setMemory] = useState<MemoryReport>();
    const [error, setError] = useState('');
    useEffect(() => {
        setMemory(undefined);
        setError('');
    }, [status?.model?.config, status?.loading]);
    usePolling(async () => {
        if (loaded)
            await refresh();
    }, 3000, [loaded]);
    return { memory, error, setError, unsaved, changeSettings };

    async function refresh() {
        try {
            setMemory(await callApi<MemoryReport>('GET', '/api/memory'));
            setError('');
        } catch (e) {
            setError((e as Error).message);
        }
    }

    async function changeSettings(set: Record<string, number | string>, save = false) {
        const report = await callApi<MemoryReport>('POST', '/api/memory', { set, save, saveAlso: unsaved });
        setMemory(report);
        unsaved$.set({ config, names: save ? [] : [...new Set([...unsaved, ...Object.keys(set)])] });
        return report;
    }
}
