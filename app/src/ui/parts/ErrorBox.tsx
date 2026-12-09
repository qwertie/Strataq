import { getProblem, type Problem } from '../../base/problems.ts';
import { t } from '../i18n.ts';

/** Shows an error: what went wrong first, in red, then the engine's log behind it, if any, folded and in the page's
 *  normal colour. `error` is text, an Error (a ProblemError keeps its log) or a Problem as the server sends it;
 *  nothing is shown for none. `inline` makes an error without a log a span, for a line of other things. */
export function ErrorBox({ error, inline }: { error: string | Error | Problem | undefined; inline?: boolean }) {
    if (!error)
        return null;
    const { message, log } = getProblem(error);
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
