import { batch, observable } from '@legendapp/state';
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
    box: <T>(value: T) => {
        // Legend tracks a version number, so that values are compared by identity, not deeply
        let current = value;
        const version = observable(0);
        return {
            get: () => {
                version.get();
                return current;
            },
            set: (next: T) => {
                if (!Object.is(next, current)) {
                    current = next;
                    version.set(version.peek() + 1);
                }
            },
        };
    },
};
