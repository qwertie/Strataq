// Puts the HTML head's widgets in the Hydral registries (`e`, `c`, `m`), which ARC's components
// render through.
import { initUi } from '@loyc/hydral/react';
import { htmlHead } from '@loyc/hydral-html';

initUi({ heads: htmlHead });
