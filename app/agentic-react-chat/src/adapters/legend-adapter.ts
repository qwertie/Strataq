import { batch } from '@legendapp/state';
import { observer } from '@legendapp/state/react';
import type React from 'react';

import type { ReactivityAdapter } from '../reactivity.js';

/** A `ReactivityAdapter` backed by `@legendapp/state`. Install once at app startup:
 *
 *      import { setReactivityAdapter } from 'agentic-react-chat';
 *      import { legendReactivityAdapter } from 'agentic-react-chat/legend';
 *      setReactivityAdapter(legendReactivityAdapter);
 */
export const legendReactivityAdapter: ReactivityAdapter = {
    observer: <P extends object>(component: React.FC<P>) => observer(component),
    runInAction: fn => batch(fn),
    computed: fn => ({ get: fn }),
};
