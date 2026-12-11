/** Whether other computers on the network may use Strataq. `auto` lets them only when Strataq was started for the
 *  browser (the server's `--auto-expose`, which the "Strataq in browser" launchers pass), so that the desktop window
 *  keeps Strataq to this computer. */
export type NetworkExposure = 'auto' | 'yes' | 'no';

export const NETWORK_EXPOSURES: readonly NetworkExposure[] = ['auto', 'yes', 'no'];

/** What the Models tab's Connect section shows about use from other computers (`GET /api/network`). */
export interface NetworkInfo {
    /** The reader's saved choice. */
    exposure: NetworkExposure;
    /** The command-line option that decides instead of `exposure` (such as `--host 0.0.0.0`); absent if none does. */
    fixedBy?: string;
    /** True if the server was started for the browser, which makes `auto` mean yes. */
    autoExpose: boolean;
    /** True if other computers can reach the server now. */
    exposed: boolean;
    /** The page's addresses for other computers (`http://192.168.1.20:8080`); empty unless `exposed`. */
    addresses: string[];
    /** True if other computers must send the API key. */
    requireApiKey: boolean;
    /** True if the server's command line (`--api-key`) or `STRATAQ_API_KEY` sets the key, which is then always
     *  required. */
    keyFromCommandLine: boolean;
    /** The key that other computers send; told only to pages on this computer. */
    apiKey?: string;
    /** True if the reader may change these settings: their page is on this computer. */
    canChange: boolean;
}

/** The changes to the use from other computers that the Connect section can ask for (`PUT /api/network`). */
export interface NetworkChange {
    exposure?: NetworkExposure;
    requireApiKey?: boolean;
}

/** Tells whether `value` is one of NETWORK_EXPOSURES, as the command line and the page must send. */
export function isNetworkExposure(value: unknown): value is NetworkExposure {
    return NETWORK_EXPOSURES.some(e => e === value);
}
