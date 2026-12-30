// Vite settings with which the demo's "Native" widget set runs in a page, through react-native-web

export const reactNativeWebAliases = [
    { find: /^react-native$/, replacement: 'react-native-web' },
    { find: /^react-native-svg$/, replacement: 'react-native-svg/lib/module/elements.web.js' },
];

/** react-native-svg's web components import resolveAssetUri without a platform suffix. */
export const webFirstExtensions = ['.web.js', '.mjs', '.js', '.mts', '.ts', '.jsx', '.tsx', '.json'];
