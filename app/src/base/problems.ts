/** A failure as the page shows it: what went wrong, in a sentence, and the details behind it. The server sends one
 *  as the `error` of a failed request (with the API's `type` beside it) and as ServerStatus.modelError. */
export interface Problem {
    /** What went wrong, in English. */
    message: string;
    /** The end of the engine's log, when the engine stopped: shown below the message, folded. */
    log?: string[];
    /** The types of a model's weights that its engine cannot run, when that is what went wrong: the page words the
     *  message itself, in its language (describeUnsupportedTypes). */
    unsupportedTypes?: string[];
}

/** An error that carries a Problem's details besides its message. */
export class ProblemError extends Error {
    readonly log?: string[];
    readonly unsupportedTypes?: string[];

    constructor(problem: Problem) {
        super(problem.message);
        this.log = problem.log;
        this.unsupportedTypes = problem.unsupportedTypes;
    }
}

/** Gets the Problem `error` describes: an Error's message, with its details if it is a ProblemError; a Problem
 *  itself (as the server sends one); or anything else as text. */
export function getProblem(error: unknown): Problem {
    if (typeof error !== 'object' || error === null || typeof (error as Problem).message !== 'string')
        return { message: String(error) };
    const { message, log, unsupportedTypes } = error as Problem;
    return { message, ...log?.length && { log }, ...unsupportedTypes?.length && { unsupportedTypes } };
}
