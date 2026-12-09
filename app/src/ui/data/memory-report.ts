import { useEffect, useState } from 'react';

import { type MemoryReport } from '../../base/engine-types.ts';
import { callApi, server$, usePolling } from './server.ts';

/** Polls the loaded engine's memory report (its memories, conversations and live settings) every 3 seconds, and
 *  forgets it when another model loads. Used by the Monitor and Settings tabs. `changeSettings` changes live
 *  settings and keeps the engine's report afterwards; with `save`, they also become the model configuration's
 *  defaults, including the current values of `saveAlso`. It throws the engine's refusal. */
export function useMemoryReport() {
    const status = server$.status.get();
    const loaded = !!status?.model;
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
    return { memory, error, setError, changeSettings };

    async function refresh() {
        try {
            setMemory(await callApi<MemoryReport>('GET', '/api/memory'));
            setError('');
        } catch (e) {
            setError((e as Error).message);
        }
    }

    async function changeSettings(set: Record<string, number | string>, save = false, saveAlso: string[] = []) {
        const report = await callApi<MemoryReport>('POST', '/api/memory', { set, save, saveAlso });
        setMemory(report);
        return report;
    }
}
