import { computed, observable, runInAction } from 'mobx';
import { observer } from 'mobx-react';
import type React from 'react';

import type { ReactivityAdapter } from '../reactivity.js';

/** A `ReactivityAdapter` backed by MobX. Install once at app startup:
 *
 *      import { setReactivityAdapter } from 'agentic-react-chat';
 *      import { mobxReactivityAdapter } from 'agentic-react-chat/mobx';
 *      setReactivityAdapter(mobxReactivityAdapter);
 */
export const mobxReactivityAdapter: ReactivityAdapter = {
    observer: <P extends object>(component: React.FC<P>) => observer(component),
    runInAction: fn => runInAction(fn),
    computed: fn => computed(fn),
    box: <T>(value: T) => {
        const cell = observable.box(value, { deep: false });
        return { get: () => cell.get(), set: (next: T) => runInAction(() => cell.set(next)) };
    },
};
