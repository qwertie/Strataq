import { describe, expect, it } from 'vitest';

import { parseMemoryReport } from '../src/engine/memory-report.ts';

describe('parseMemoryReport', () => {
    it('reads memories, blocks, settings, details and conversations', () => {
        const report = parseMemoryReport([
            'MEMORY gpu0 total=1000 shared=500 free=200 setting=600 smallest=100 largest=900 setting_weights=50 '
            + 'kept_free=10 in_share=400 share_free=20 borrowed=30 name=AMD Radeon 8060S',
            'MEMORY_BLOCK gpu0 300 experts Expert%20pool Layer%201',
            'MEMORY_BLOCK gpu0 100 weights ~ Dense',
            'MEMORY_BLOCK gpu0 50 experts Expert%20pool Layer%202 expert%2F2 7,8',
            'MEMORY ram pool_pages=10 weights=70',
            'SETTINGS concurrent=2 drafter=auto gpu-mib=600,500 ram-mib=900 context_capacity=8192',
            'MEMORY_DETAIL drafter_label Use%20MTP%20drafter',
            'CONVERSATION conversation0 vram holding 21 255000 1024 512 last_tokens_at=1796461795',
            'PAUSE_DIRECTORY C:\Strata data\pause',
            'EXPERT_FILL loaded=0 pending=42',
        ]);
        const [gpu, ram] = report.memories;
        expect(gpu).toMatchObject({ id: 'gpu0', name: 'AMD Radeon 8060S', total: 1000, shared: 500, free: 200,
            setting: 600, settingWeights: 50, uses: { experts: 350, weights: 100 },
            extra: { kept_free: 10, in_share: 400, share_free: 20, borrowed: 30 } });
        expect(gpu.blocks[0]).toEqual({ category: 'experts', pool: 'Expert pool', label: 'Layer 1', bytes: 300 });
        // (the experts a block holds, by their group and numbers)
        expect(gpu.blocks[2]).toMatchObject({ group: 'expert/2', ids: [7, 8] });
        // An older engine's category totals on the MEMORY line are its uses
        expect(ram.uses).toEqual({ weights: 70 });
        expect(report.settings).toEqual({ concurrent: 2, drafter: 'auto', 'gpu-mib': '600,500', 'ram-mib': 900,
            context_capacity: 8192 });
        expect(report.details).toEqual({ drafter_label: 'Use MTP drafter' });
        expect(report.conversations[0]).toMatchObject({ id: 'conversation0', place: 'vram', count: 21,
            lastTokensAt: 1796461795 });
        expect(report.pauseDirectory).toBe('C:\Strata data\pause');
        expect(report.expertFill).toEqual({ loaded: false, pending: 42 });
    });
});
