// Puts the HTML head's widgets in the Hydral registries, which ARC's components render through
// (as main.tsx does for the page).
import { initUi } from '@loyc/hydral/react';
import { htmlHead } from '@loyc/hydral-html';

initUi({ heads: htmlHead });
