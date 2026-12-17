import type { ArcViewModel, ConversationHooks } from './ArcViewModel.js';

const AUTO_TITLE_SYSTEM_PROMPT =
    'Generate a concise 3-6 word title for this conversation. Output only the title without quotes.';

/** Hooks that name a conversation after its first prompt, using the first harness that can
 *  generate text, while `ArcViewModel.autoTitleEnabled`. */
export function makeAutoTitleHooks(): ConversationHooks {
    return {
        onUserTurns(vm, threadId, added, earlier) {
            const first = added[0];
            const isFirstPrompt = !earlier.some(turn => turn.role === 'user') && !first.sender;
            if (isFirstPrompt && vm.autoTitleEnabled && first.content.trim().length > 0) {
                void generateTitle(vm, threadId, first.content);
            }
        },
    };
}

async function generateTitle(vm: ArcViewModel, threadId: string, prompt: string): Promise<void> {
    try {
        if (vm.catalog.getMeta(threadId)?.titleManual) {
            return;
        }
        const thread = vm.findThread(threadId);
        const harness = [thread?.harness, ...vm.models.harnesses].find(item => item?.generateText);
        const raw = await harness?.generateText?.({ system: AUTO_TITLE_SYSTEM_PROMPT, prompt, maxTokens: 32 });
        const title = cleanGeneratedTitle(raw ?? '');
        if (title) {
            await vm.catalog.update(threadId, meta => (meta.titleManual ? undefined : { title }));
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
