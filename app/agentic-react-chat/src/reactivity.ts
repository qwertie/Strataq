// Reactivity comes from @loyc/hydral, so that ARC's components and the widgets they render
// share one adapter: state lives in `box`es (usually through `makeReactiveState`), and components
// wrapped with `reactive()` re-render when a box they read changes, with plain React, MobX
// (`agentic-react-chat/mobx`) or Legend-State (`agentic-react-chat/legend`).
import { dummyReactivityAdapter, getReactivityAdapter, setReactivityAdapter } from '@loyc/hydral';
import { simpleReactivityAdapter } from '@loyc/hydral/react';

export { box, getReactivityAdapter, makeReactiveState, runInAction, setReactivityAdapter } from '@loyc/hydral';
export type { ReactivityAdapter } from '@loyc/hydral';
export { Observer, reactive, simpleReactivityAdapter, useComputed } from '@loyc/hydral/react';

// ARC's components need an adapter that tracks boxes, which Hydral's default does not, so that apps that
// don't choose one get the simple one. Adapters that the app installs before or after this win.
if (getReactivityAdapter() === dummyReactivityAdapter) {
    setReactivityAdapter(simpleReactivityAdapter);
}
