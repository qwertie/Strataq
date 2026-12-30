import { htmlHead } from '@loyc/hydral-html';
import { nativeHead } from '@loyc/hydral-native';

import { installChatStyles } from './chat-styles.js';

// The "Native" widget set: Hydral's React Native head, which runs in a page through react-native-web
// (see the aliases in vite.config.ts). It is loaded on demand (widget-sets.tsx).

/** Uses the browser clipboard while the native widgets render through react-native-web. */
export const head = { ...nativeHead, useClipboard: htmlHead.useClipboard };

installChatStyles(nativeHead);
