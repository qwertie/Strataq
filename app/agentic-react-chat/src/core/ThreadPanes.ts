import { makeReactiveState } from '../reactivity.js';
import type { Pane, PanePlacement } from '../types.js';

/** The panes shown beside one conversation, each in a placement (e.g. `'right'`) where they are
 *  tabs of one group, of which one is active. A placement can be open or hidden without closing
 *  its panes. What a pane shows is up to its `kind`; this class only keeps them in order. */
export class ThreadPanes {
    protected readonly state = makeReactiveState({
        panes: [] as readonly Pane[],
        active: {} as Readonly<Record<PanePlacement, string | undefined>>,
        open: {} as Readonly<Record<PanePlacement, boolean>>,
    });

    protected readonly onClose: ((pane: Pane) => void) | undefined;

    /** `onClose` is called for each pane that `close` or `closeAll` closes, e.g. to end its
     *  terminal. */
    constructor(onClose?: (pane: Pane) => void) {
        this.onClose = onClose;
    }

    /** All panes, in the order they were opened. */
    get panes(): readonly Pane[] {
        return this.state.panes;
    }

    /** Gets the panes in `placement`. */
    getPanes(placement: PanePlacement): readonly Pane[] {
        return this.state.panes.filter(pane => getPlacement(pane) === placement);
    }

    /** Gets the active pane of `placement` (the latest if none was chosen). */
    getActive(placement: PanePlacement): Pane | undefined {
        const panes = this.getPanes(placement);
        return panes.find(pane => pane.id === this.state.active[placement]) ?? panes[panes.length - 1];
    }

    find(id: string): Pane | undefined {
        return this.state.panes.find(pane => pane.id === id);
    }

    /** Whether `placement` is shown. */
    isOpen(placement: PanePlacement): boolean {
        return !!this.state.open[placement];
    }

    /** Shows or hides `placement` without closing its panes. */
    setOpen(placement: PanePlacement, open: boolean): void {
        this.state.open = { ...this.state.open, [placement]: open };
    }

    /** Opens `pane`, or updates the open pane with its id, and makes it the active pane of its
     *  placement, which opens. */
    open(pane: Pane): void {
        const panes = this.state.panes;
        const existing = panes.find(item => item.id === pane.id);
        const placed = { ...pane, placement: pane.placement ?? (existing && getPlacement(existing)) ?? 'right' };
        this.state.panes = existing ? panes.map(item => (item === existing ? placed : item)) : [...panes, placed];
        this.select(placed.id);
    }

    /** Makes pane `id` the active pane of its placement, which opens. */
    select(id: string): void {
        const pane = this.find(id);
        if (pane) {
            const placement = getPlacement(pane);
            this.state.active = { ...this.state.active, [placement]: id };
            this.setOpen(placement, true);
        }
    }

    /** Moves pane `id` to `placement`, making it the active pane there. */
    move(id: string, placement: PanePlacement): void {
        const pane = this.find(id);
        if (pane) {
            this.open({ ...pane, placement });
        }
    }

    /** Closes pane `id`; its placement hides when its last pane closes. */
    close(id: string): void {
        const pane = this.find(id);
        if (!pane) {
            return;
        }
        const placement = getPlacement(pane);
        this.state.panes = this.state.panes.filter(item => item !== pane);
        if (this.state.active[placement] === id) {
            this.state.active = { ...this.state.active, [placement]: undefined };
        }
        if (this.getPanes(placement).length === 0) {
            this.setOpen(placement, false);
        }
        this.onClose?.(pane);
    }

    /** Closes all panes, e.g. when the conversation is deleted. */
    closeAll(): void {
        for (const pane of this.state.panes) {
            this.close(pane.id);
        }
    }
}

/** Gets where `pane` goes (default `'right'`). */
export function getPlacement(pane: Pane): PanePlacement {
    return pane.placement ?? 'right';
}
