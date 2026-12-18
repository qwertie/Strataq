/** The options with which Node.js runs Strataq's TypeScript: put them before the `.ts` file, as in
 *  `spawn(process.execPath, [...TYPESCRIPT_NODE_FLAGS, file])`. Strataq's code may use enums and constructor parameter
 *  properties, which Node runs only with `--experimental-transform-types`; the other option hides the warning that
 *  this feature is experimental. `npm run ts -- file.ts` in `app/` runs a file with them, and the launchers, the
 *  desktop window and the installer pass them too (`tools/source-rules/typescript-flags.test.ts` checks that). */
export const TYPESCRIPT_NODE_FLAGS = ['--experimental-transform-types', '--disable-warning=ExperimentalWarning'];
