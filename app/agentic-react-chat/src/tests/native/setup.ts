// Puts the React Native head's widgets in the Hydral registries (`e`, `c`, `m`), which ARC's
// components render through. These tests run with react-native-web in jsdom (see
// vitest.config.ts), as @loyc/hydral-native's own tests do.
import { initUi } from '@loyc/hydral/react';
import { nativeHead } from '@loyc/hydral-native';

initUi({ heads: nativeHead });
