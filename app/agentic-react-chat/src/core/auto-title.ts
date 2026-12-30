import { getTurnText } from '../turns.js';
import type { ConversationHooks, LocalEngine } from './LocalEngine.js';
import { getRunSettings } from './run-settings.js';

const AUTO_TITLE_SYSTEM_PROMPT =
    'Generate a concise 3-6 word title for this conversation. Output only the title without quotes.';

/** Hooks that name a conversation after its first prompt, using the first harness that can
 *  generate text, while `LocalEngine.autoTitleEnabled`. */
export function makeAutoTitleHooks(): ConversationHooks {
    return {
        onUserTurns(engine, threadId, added, earlier) {
            const first = added[0];
            const isFirstPrompt = !earlier.some(turn => turn.role === 'user') && !first.sender;
            const prompt = getTurnText(first);
            if (isFirstPrompt && engine.autoTitleEnabled && prompt.trim().length > 0) {
                void generateTitle(engine, threadId, prompt);
            }
        },
    };
}

async function generateTitle({ catalog, models }: LocalEngine, threadId: string, prompt: string): Promise<void> {
    try {
        const meta = catalog.getMeta(threadId);
        if (meta?.titleManual) {
            return;
        }
        const chosen = models.findHarness(getRunSettings(meta, models).harness);
        const harness = [chosen, ...models.harnesses].find(item => item?.generateText);
        const raw = await harness?.generateText?.({ system: AUTO_TITLE_SYSTEM_PROMPT, prompt, maxTokens: 32 });
        const title = cleanGeneratedTitle(raw ?? '');
        if (title) {
            await catalog.update(threadId, meta => (meta.titleManual ? undefined : { title }));
        }
    } catch {
        // Title failures are non-fatal and must never disrupt the conversation
    }
}

function cleanGeneratedTitle(raw: string): string {
    const firstLine = raw
        .split(/\r?\n/)
        .map(line => line.trim())
        .find(line => line.length > 0);
    if (!firstLine) {
        return '';
    }
    const unquoted = firstLine.replace(/^["'`]+|["'`]+$/g, '').trim();
    return unquoted.length > 80 ? `${unquoted.slice(0, 80).trim()}…` : unquoted;
}
