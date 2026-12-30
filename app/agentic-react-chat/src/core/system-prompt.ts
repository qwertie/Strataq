import type { SystemPromptConfig, SystemPromptContext, ToolPlugin } from '../types.js';

/** Default formatting guidance merged into the native system prompt. */
export const DEFAULT_CALLOUT_GUIDANCE = [
    'Formatting guidance:',
    '- Use GitHub-flavored alert callouts (`> [!TIP]`, `> [!WARNING]`, `> [!NOTE]`) to highlight key'
        + ' tips, caveats, or important takeaways.',
    '- Wrap lengthy or optional technical details in collapsible `<details><summary>...</summary>'
        + '...</details>` blocks so the main answer stays easy to scan.',
    '- Put asides and sources in footnotes, which readers see on hover: `Claim.[^1]` with a'
        + ' `[^1]: The note.` line later on (e.g. at the end), or inline as `Claim.^[The note.]`.',
].join('\n');

/**
 * Assembles the two-part system prompt from native tool guidance and optional user instructions.
 */
export function buildSystemPrompt(
    config: SystemPromptConfig | undefined,
    plugins: readonly ToolPlugin[],
    context: SystemPromptContext = {},
): string {
    const fragments: string[] = [DEFAULT_CALLOUT_GUIDANCE];
    for (const plugin of plugins) {
        if (!plugin.systemPromptFragment) {
            continue;
        }
        const resolved = typeof plugin.systemPromptFragment === 'function'
            ? plugin.systemPromptFragment(context)
            : plugin.systemPromptFragment;
        const trimmed = resolved.trim();
        if (trimmed.length > 0) {
            fragments.push(trimmed);
        }
    }

    const nativePart = resolveNativePrompt(config?.native, fragments);
    const userPart = (config?.user ?? '').trim();

    if (nativePart && userPart) {
        return `${nativePart}\n\n${userPart}`;
    }
    return nativePart || userPart;
}

function resolveNativePrompt(
    native: SystemPromptConfig['native'],
    fragments: readonly string[],
): string {
    if (typeof native === 'string') {
        return native.trim();
    }
    if (typeof native === 'function') {
        return native(fragments).trim();
    }
    return fragments.join('\n\n').trim();
}
