/**
 *  rocm-wheels.json, beside this file: the version of AMD's ROCm that the release's AMD engines are built against,
 *  and its wheels (zip files) on AMD's index, with their sizes and SHA-256. get-rocm-sdk.ts downloads them to build
 *  the engines; gpu-library-manifests.ts reads the engines' libraries from the same wheels when a build has that
 *  version.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';

/** The contents of rocm-wheels.json. */
export interface RocmWheels {
    version: string;
    /** The wheel index, whose `rocm-sdk-<package>/` folders hold the wheels. */
    index: string;
    /** The wheels' sizes and hashes by package (core, devel, libraries, device-<chip>) and platform tag. */
    wheels: Record<string, Record<string, { size: number; sha256: string }>>;
}

/** A wheel that rocm-wheels.json pins. */
export interface PinnedWheel {
    url: string;
    size: number;
    sha256: string;
}

/** The ROCm wheels of rocm-wheels.json. */
export const ROCM_WHEELS: RocmWheels = JSON.parse(
    readFileSync(path.join(import.meta.dirname, 'rocm-wheels.json'), 'utf8'));

/** Gets the wheel of `pins` of the package `name` (core, devel, libraries, device-<chip>) for the platform `platform`
 *  (a wheel's platform tag: win_amd64, linux_x86_64). Throws if `pins` has none. */
export function getPinnedWheel(pins: RocmWheels, name: string, platform: string): PinnedWheel {
    const wheel = pins.wheels[name]?.[platform];
    if (!wheel)
        throw new Error(`ci/installer-packaging/rocm-wheels.json has no ${platform} wheel of ROCm ${pins.version}'s `
            + `${name}.`);
    const file = `rocm_sdk_${name.replaceAll('-', '_')}-${pins.version}-py3-none-${platform}.whl`;
    return { url: `${pins.index}rocm-sdk-${name}/${file}`, size: wheel.size, sha256: wheel.sha256 };
}
