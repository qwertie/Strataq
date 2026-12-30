import { batch, observable } from '@legendapp/state';
import { observer } from '@legendapp/state/react';
import type { ReactivityAdapter } from '@loyc/hydral';
import type { AnyComponent } from '@loyc/hydral/impl';

/** A `ReactivityAdapter` backed by `@legendapp/state`. Install once at app startup:
 *
 *      import { setReactivityAdapter } from 'agentic-react-chat';
 *      import { legendReactivityAdapter } from 'agentic-react-chat/legend';
 *      setReactivityAdapter(legendReactivityAdapter);
 */
export const legendReactivityAdapter: ReactivityAdapter = {
    observer: observeComponent,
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

function observeComponent<F extends (props: never) => unknown>(component: F): F;
function observeComponent(component: AnyComponent): AnyComponent {
    return observer((props: object) => component(props as never));
}
