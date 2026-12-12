import { batch } from '@legendapp/state';
import { observer } from '@legendapp/state/react';
import {
    DataTable, plainReactivityAdapter, setReactivityAdapter, type DataTableProps, type ReactivityAdapter
} from 'datatable-tree';
import 'datatable-tree/datatable.css';
import { type FC, type ReactNode } from 'react';

// The tables re-render when observables they read change, like the rest of the UI
setReactivityAdapter({ ...plainReactivityAdapter, observer: observeComponent, runInAction: batch });

/** A sortable, resizable table (datatable-tree's `DataTable`) in a bordered box. `K` is the type of the keys
 *  in `selection` (see `getSelKey`). `empty` is shown in place of the rows when there are none. */
export function Table<T, K = T>(p: DataTableProps<T, K> & {
    maxHeight?: number | string;
    empty?: ReactNode;
}) {
    const { maxHeight, empty, ...rest } = p;
    return (
        <div className="data-table-wrap">
            {/* The height limit goes on the table's own scrolling box, the one its sticky headings stick to */}
            <DataTable<T, K> {...rest} style={{ maxHeight, ...rest.style }} placeholder={empty &&
                <tr><td colSpan={p.columns.length} className="muted" style={{ padding: 10 }}>{empty}</td></tr>}/>
        </div>);
}

/** Legend-State's `observer` in the form datatable-tree's adapter takes. The adapter is typed for any component
 *  type, while `observer` takes only function components (which are all datatable-tree passes it), hence the
 *  casts. */
function observeComponent<C extends Parameters<ReactivityAdapter['observer']>[0]>(component: C): C {
    return observer(component as FC<object>) as unknown as C;
}
