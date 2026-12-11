import { describeUnsupportedTypes } from '../../base/engine-tensor-types.ts';
import { getProblem, type Problem } from '../../base/problems.ts';
import { t } from '../i18n.ts';

/** Shows an error: what went wrong first, in red, then the engine's log behind it, if any, folded and in the page's
 *  normal colour. A model that its engine cannot run is said so in the page's language. `error` is text, an Error
 *  (a ProblemError keeps its details) or a Problem as the server sends it; nothing is shown for none. `inline` makes
 *  an error without a log a span, for a line of other things. */
export function ErrorBox({ error, inline }: { error: string | Error | Problem | undefined; inline?: boolean }) {
    if (!error)
        return null;
    const { log, unsupportedTypes, ...problem } = getProblem(error);
    // (in the page's language, unlike the server's English)
    const message = unsupportedTypes ? describeUnsupportedTypes(unsupportedTypes) : problem.message;
    if (!log)
        return inline ? <span className="error-box">{message}</span> : <div className="error-box">{message}</div>;
    return (
        <div>
            <div className="error-box">{message}</div>
            <details className="error-details">
                <summary>{t('Show the engine\'s log')}</summary>
                <pre>{log.join('\n')}</pre>
            </details>
        </div>);
}
