import { type HeldConversation, type MemoryInfo, type MemoryReport } from '../base/engine-types.ts';

/** Parses the lines of a `GET_MEMORY_USE` or `CHANGE_SETTINGS` reply (without their `C <id>` prefix and the
 *  final `END_MEMORY`), as engine/include/strata/common/serve/memory_report.hpp writes them. */
export function parseMemoryReport(lines: readonly string[]): MemoryReport {
    const report: MemoryReport = { memories: [], settings: {}, details: {}, conversations: [] };
    for (const line of lines) {
        const f = line.split(' ');
        switch (f[0]) {
        case 'MEMORY':
            report.memories.push(parseMemoryLine(f));
            break;
        case 'MEMORY_BLOCK': {
            // MEMORY_BLOCK <memory> <bytes> <category> <pool> <label> [<identity group> <ids>]
            const memory = report.memories.find(m => m.id === f[1]);
            if (!memory)
                break;
            const [category, pool, label] = f.slice(3, 6).map(decodeField);
            const bytes = Number(f[2]);
            // An engine that sends blocks puts other figures on its MEMORY line: those are not uses
            if (!memory.blocks.length) {
                Object.assign(memory.extra, memory.uses);
                memory.uses = {};
            }
            memory.uses[category] = (memory.uses[category] ?? 0) + bytes;
            memory.blocks.push({ category, pool, label, bytes,
                ...f[7] ? { group: decodeField(f[6]), ids: f[7].split(',').map(Number) } : {} });
            break;
        }
        case 'SETTINGS':
            // (a number where it is one: a word choice or gpu-mib's list stays text)
            report.settings = Object.fromEntries(splitPairs(f.slice(1))
                .map(([k, v]) => [k, /^-?\d+(\.\d+)?$/.test(v) ? Number(v) : v]));
            break;
        case 'MEMORY_DETAIL':
            report.details[f[1]] = decodeField(f[2] ?? '');
            break;
        case 'CONVERSATION':
            report.conversations.push(parseConversationLine(line));
            break;
        case 'EXPERT_FILL': {
            const fill = parsePairs(f.slice(1));
            report.expertFill = { loaded: fill.loaded === 1, pending: fill.pending };
            break;
        }
        case 'SHORTFALL':
            report.shortfall = f.slice(1).join(' ');
            break;
        case 'PAUSE_DIRECTORY':
            report.pauseDirectory = f.slice(1).join(' ');
            break;
        }
    }
    return report;
}

/** Parses `CONVERSATION <id> <place> <state> <tokens> <capacity> <bytes> <used> [last_tokens_at=s] [preview]`. */
export function parseConversationLine(line: string): HeldConversation {
    const f = line.split(' ');
    const at = f.find(x => x.startsWith('last_tokens_at='));
    return {
        id: f[1], place: f[2], state: f[3], count: Number(f[4]), capacity: Number(f[5]), bytes: Number(f[6]),
        used: Number(f[7]), lastTokensAt: at ? Number(at.slice('last_tokens_at='.length)) : undefined,
    };
}

/** Parses `MEMORY <id> [key=value ...] [name=<text to the end>]`. */
function parseMemoryLine(f: string[]): MemoryInfo {
    const nameAt = f.findIndex(x => x.startsWith('name='));
    const values = parsePairs(f.slice(2, nameAt < 0 ? undefined : nameAt));
    const take = (key: string) => {
        const v = values[key];
        delete values[key];
        return v;
    };
    return {
        id: f[1], name: nameAt < 0 ? undefined : f.slice(nameAt).join(' ').slice('name='.length),
        total: take('total'), shared: take('shared'), free: take('free'), unified: !!take('unified'),
        setting: take('setting'), settingWeights: take('setting_weights'), smallest: take('smallest'),
        largest: take('largest'),
        poolOffset: take('pool_offset'),
        pausedCount: take('paused_count'), pausedBudget: take('paused_budget'),
        extra: Object.fromEntries(EXTRA_KEYS.filter(k => k in values).map(k => [k, take(k)!])),
        // Older engines send category totals as numeric fields instead of MEMORY_BLOCK lines
        uses: values, blocks: [],
    };
}

/** Numbers on a MEMORY line that describe the memory rather than a use of it. */
const EXTRA_KEYS = ['mapped', 'pool_shared', 'dedicated_full', 'kept_free', 'dedicated_room', 'commit_room',
    'pool_pages', 'allocated_pages', 'fragmented_pages', 'in_share', 'share_free', 'borrowed'];

function parsePairs(words: string[]): Record<string, number> {
    return Object.fromEntries(splitPairs(words).map(([k, v]) => [k, Number(v)]));
}

/** Gets the `key=value` words of `words` as pairs. */
function splitPairs(words: string[]): [string, string][] {
    return words.filter(w => w.includes('=')).map(w => w.split('=', 2) as [string, string]);
}

/** Decodes a percent-encoded report field; `~` is the empty string. */
function decodeField(text: string) {
    return text === '~' ? '' : decodeURIComponent(text);
}
