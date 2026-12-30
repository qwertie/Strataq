import type {} from '@loyc/hydral-html';
import { c, m } from '@loyc/hydral/react';
import React, { useEffect, useState } from 'react';

import { getMirrorSetting, type DeviceInfo, type MachineInfo, type PairingCode } from '../core/backend-protocol.js';
import type { RemoteEngine } from '../core/RemoteEngine.js';
import { reactive } from '../reactivity.js';
import { t } from '../translation.js';
import { SettingRow, SettingTextField, SettingToggle } from './SettingControls.js';

/** Props for `MachineSettings`. */
export interface MachineSettingsProps {
    engine: RemoteEngine;
}

/** The settings of a backend's connections: the devices that may use it, and the other machines whose
 *  folders and conversations it can use. */
export const MachineSettings = reactive(function MachineSettings({ engine }: MachineSettingsProps) {
    const [devices, setDevices] = useState<readonly DeviceInfo[]>([]);
    const [machines, setMachines] = useState<readonly MachineInfo[]>([]);
    const [pairing, setPairing] = useState<PairingCode>();
    const [added, setAdded] = useState(NEW_MACHINE);
    const [error, setError] = useState('');
    useEffect(() => void refresh(), [engine]);

    return (
        <>
            <c.Div className="arc-settings-subtitle">{t('Devices that can use this machine')}</c.Div>
            {devices.map(device => (
                <SettingRow key={device.id} label={device.name}
                    description={t('Paired on {date}', { date: new Date(device.pairedAt).toLocaleDateString() })}>
                    {renderButton(t('Remove'), () => engine.callBackend('removeDevice', device.id))}
                </SettingRow>
            ))}
            <SettingRow label={t('Pair a device')} hint={pairing && t('Until {time}, type this on the device: {code}', {
                time: new Date(pairing.expiresAt).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' }),
                code: pairing.code.replace(/(....)(....)/, '$1 $2'),
            })} description={t('A paired device can do anything on this machine that you can do here.')}>
                {renderButton(t('Show a code'), async () => setPairing(await engine.callBackend('makePairingCode')))}
            </SettingRow>

            <c.Div className="arc-settings-subtitle">{t('Other machines')}</c.Div>
            {machines.map(({ name, url }) => (
                <React.Fragment key={name}>
                    <SettingRow label={name} description={url}>
                        {renderButton(t('Remove'), () => engine.callBackend('removeMachine', name))}
                    </SettingRow>
                    <SettingToggle label={t('Copy conversations to {machine}', { machine: name })}
                        info={t('Keeps copies there, which can be continued on either machine.')}
                        checked={engine.settings.get(getMirrorSetting(name), false)}
                        onChange={on => engine.settings.set(getMirrorSetting(name), on)} />
                </React.Fragment>
            ))}
            <SettingTextField label={t('Address')} value={added.url} type="url"
                placeholder="ws://desktop:8787/api/engine"
                onCommit={url => setAdded(old => ({ ...old, url }))} />
            <SettingTextField label={t('Pairing code')} value={added.code}
                description={t('Shown there under "Pair a device".')}
                onCommit={code => setAdded(old => ({ ...old, code }))} />
            <SettingRow hint={error}>
                {renderButton(t('Add machine'), async () => {
                    await engine.callBackend('addMachine', added.url, added.code);
                    setAdded(NEW_MACHINE);
                })}
            </SettingRow>
        </>
    );

    /** Renders a button that does `action` and then shows the new state, or what went wrong. */
    function renderButton(label: string, action: () => Promise<unknown>) {
        return (
            <m.Button className="arc-btn" onClick={() => {
                setError('');
                void action().then(refresh).catch(cause => {
                    setError(cause instanceof Error ? cause.message : String(cause));
                });
            }}>
                {label}
            </m.Button>
        );
    }

    async function refresh(): Promise<void> {
        const [nextDevices, nextMachines] = await Promise.all([
            engine.callBackend('listDevices'), engine.callBackend('listMachines'),
        ]);
        setDevices(nextDevices);
        setMachines(nextMachines);
    }
});

const NEW_MACHINE = { url: '', code: '' };
