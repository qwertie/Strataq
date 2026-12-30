// Puts the terminal head's widgets in the Hydral registries (`e`, `c`, `m`), which ARC's components
// render through.
import { initUi } from '@loyc/hydral/react';
import { tuiHead } from '@loyc/hydral-tui';

initUi({ heads: tuiHead });
